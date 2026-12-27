"""
Make the seeing profile, comparison star light curves, image copy and notes for
a TESS report and list the report's files.

The notebook ``tess-report-files.ipynb`` uses this. The parts of it that need
widgets are in `stellarphot.gui.tess_report`.
"""

import re
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import QTable, Row
from astropy.time import Time
from astropy.utils.data import get_readable_fileobj
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales
from matplotlib.figure import Figure
from pydantic import ValidationError

from stellarphot import PhotometryData, SourceListData
from stellarphot.io.tess import TOI, TessSubmission, tess_report_folder
from stellarphot.photometry import CenterAndProfile
from stellarphot.plotting import plot_comparison_lightcurves, seeing_plot
from stellarphot.plotting.transit_plots import _scaled_flux
from stellarphot.settings import PhotometryApertures

__all__ = [
    "ReportProblem",
    "TessReport",
    "minutes_late",
    "observation_notes",
    "short_bjd",
]

# The star in the photometry nearest the TIC position must be closer than
# this to count as the target.
TARGET_LIMIT = 3 * u.arcsec
# The seeing profile must be centered within this fraction of the aperture
# radius of where the photometry measured the target. Both are centroids of the
# same star, so they normally agree to well under a pixel.
CENTER_LIMIT = 0.5
# How many comparison stars are chosen to start with for the plot of their
# light curves.
N_DEFAULT_COMPARISONS = 5


class ReportProblem(Exception):
    """A problem with the chosen files, explained in plain words."""


@dataclass
class TessReport:
    """
    The TESS report of one night, in the passband of one image.

    Parameters
    ----------
    image_path : `pathlib.Path`
        Path of an image of the night.

    data : `numpy.ndarray`
        The pixel values of the image.

    header : `astropy.io.fits.Header`
        The header of the image.

    toi : `stellarphot.io.tess.TOI`
        The TESS information about the target.

    photometry : `stellarphot.PhotometryData`
        The photometry of the night, with relative flux.

    target_row : `astropy.table.Row`
        The row of the photometry for the target in the image.

    folder : `pathlib.Path`
        The folder the report files go in.

    names : `stellarphot.io.tess.TessSubmission`
        The names of the report files.

    Notes
    -----
    Use `TessReport.from_files` to make one from the files a student chooses.
    """

    image_path: Path
    data: np.ndarray
    header: fits.Header
    toi: TOI
    photometry: PhotometryData
    target_row: Row
    folder: Path
    names: TessSubmission

    @classmethod
    def from_files(cls, image_path, tic_info_path, photometry_path):
        """
        Read the chosen files and check that they go together.

        Parameters
        ----------
        image_path : str or `pathlib.Path`
            A plate-solved FITS image of the night.

        tic_info_path : str or `pathlib.Path`
            The TIC info file of the target, a `stellarphot.io.tess.TOI` saved
            as JSON.

        photometry_path : str or `pathlib.Path`
            The relative flux file.

        Returns
        -------
        `TessReport`
            The report.

        Raises
        ------
        ReportProblem
            If a file cannot be used. The message says what to do.

        Notes
        -----
        The image has to be one of the images in the photometry. That gives the
        passband of the report and the aperture to draw.
        """
        image_path, tic_info_path = Path(image_path), Path(tic_info_path)
        photometry_path = Path(photometry_path)

        try:
            data, header = fits.getdata(image_path, header=True)
        except OSError as err:
            raise ReportProblem(
                f"{image_path.name} could not be read as a FITS image ({err})."
            ) from err
        if not WCS(header).has_celestial:
            raise ReportProblem(
                f"The image {image_path.name} is not plate solved (it has no WCS). "
                "Choose a plate-solved image of this night."
            )

        try:
            toi = TOI.model_validate_json(tic_info_path.read_bytes())
        except ValidationError as err:
            raise ReportProblem(
                f"{tic_info_path.name} is not a TIC info file. The TIC info file "
                "is made when the TESS target is set up, and is named like "
                "TIC-123456789-info.json."
            ) from err

        photometry = _read_photometry(photometry_path)

        coords = SkyCoord(photometry["ra"], photometry["dec"])
        nearest, distance, _ = toi.coord.match_to_catalog_sky(coords)
        if distance > TARGET_LIMIT:
            raise ReportProblem(
                f"None of the stars in {photometry_path.name} is at the position "
                f"of TIC {toi.tic_id}. Check that {tic_info_path.name} and the "
                "relative flux file are for the same target."
            )

        rows = photometry[photometry["star_id"] == photometry["star_id"][nearest]]
        if "DATE-OBS" in header:
            time_difference = rows["date-obs"] - Time(header["DATE-OBS"])
            rows = rows[abs(time_difference) < 1 * u.second]
        else:
            rows = []
        if len(rows) == 0:
            raise ReportProblem(
                f"{image_path.name} is not one of the images in which the target "
                f"was measured in {photometry_path.name}. Choose an image from the "
                "same night as the photometry."
            )

        return cls(
            image_path=image_path,
            data=data,
            header=header,
            toi=toi,
            photometry=photometry,
            target_row=rows[0],
            folder=tess_report_folder(photometry_path),
            names=TessSubmission.from_photometry(
                photometry, toi.tic_id, passband=str(rows["passband"][0])
            ),
        )

    @property
    def comparison_stars(self):
        """The ``star_id`` of each comparison star the relative flux used, sorted."""
        used = self.photometry["used_as_comparison"]
        return sorted({int(star) for star in self.photometry["star_id"][used]})

    @property
    def n_comparisons(self):
        """The number of comparison stars the relative flux used."""
        return len(self.comparison_stars)

    def copy_image(self):
        """
        Copy the image into the report folder, under its report name.

        Returns
        -------
        `pathlib.Path`
            The file written.

        Notes
        -----
        The copy is the file as it is: the pixels are not turned north up as
        they are in the field pictures. An image compressed with gzip or bzip2
        is written uncompressed, because the report name ends in ``.fits``.
        Nothing is done if the image is already that copy.
        """
        path = self.folder / self.names.plate_solved_image
        if path.exists() and path.samefile(self.image_path):
            return path
        self.folder.mkdir(exist_ok=True)
        with (
            get_readable_fileobj(str(self.image_path), encoding="binary") as source,
            open(path, "wb") as copy,
        ):
            shutil.copyfileobj(source, copy)
        return path

    def _night(self):
        """The rows of the photometry in the report's passband."""
        return self.photometry[self.photometry["passband"] == self.names.filter]

    def _night_of_target(self):
        """The rows of the photometry for the target, in the report's passband."""
        night = self._night()
        return night[night["star_id"] == self.target_row["star_id"]]

    def _median_on_sky(self, column):
        """Median over the night of a length measured on the target, in arcsec."""
        sky = WCS(self.header).celestial
        pixel_scale = proj_plane_pixel_scales(sky).mean() * u.degree
        pixels = np.nanmedian(self._night_of_target()[column].value)
        return (pixels * pixel_scale).to(u.arcsec)

    @property
    def typical_aperture(self):
        """
        The median over the night of the radius of the target's aperture, as
        an angle on the sky.
        """
        return self._median_on_sky("aperture")

    @property
    def typical_fwhm(self):
        """
        The median over the night of the width (FWHM) of the target, as an
        angle on the sky.
        """
        return self._median_on_sky("width")

    def predicted_transit(self):
        """
        The predicted time of the middle of the transit that was observed.

        Returns
        -------
        predicted : `astropy.time.Time`
            The predicted mid-transit time, BJD TDB.

        error : `astropy.units.Quantity`
            The uncertainty of that time.

        Notes
        -----
        The transit is the one nearest the first image of the target, by its
        barycentric time of mid-exposure, as in the light curve plot. The
        uncertainty is that of the epoch and, for each period between the
        epoch and this transit, that of the period, added in quadrature.
        """
        toi = self.toi
        first_image = self._night_of_target().bjd.min()
        predicted = toi.transit_time_for_observation(first_image.reshape(1))
        periods = round(
            ((predicted - toi.epoch) / toi.period).to_value(u.dimensionless_unscaled)
        )
        return predicted, np.hypot(toi.epoch_error, periods * toi.period_error)

    def email_subject(self, toi_number):
        """
        The subject line of the email that reports the observation.

        Parameters
        ----------
        toi_number : str
            The number of the TOI, e.g. "5338" or "TOI-5338.01". The planet
            number of the report is added if it has none.

        Returns
        -------
        str
            The subject line. If ``toi_number`` is empty, a marker in square
            brackets is in its place.
        """
        names = self.names
        date = names.utc_start
        planet = f".{names.planet_number:02d}"
        toi = _filled(re.sub(r"(?i)^\s*(TOI)?[-\s]*", "", toi_number), "TOI number")
        return (
            f"TIC {names.tic_id}{planet} "
            f"(TOI-{toi if '.' in toi else toi + planet}) "
            f"on UT{date[:4]}.{date[4:6]}.{date[6:]} "
            f"from {names.telescope_code} in {names.filter}"
        )

    def source_list(self):
        """
        The stars of the source list given to Calculate relative flux.

        Returns
        -------
        `stellarphot.SourceListData`
            The ``star_id``, position and ``marker name`` of each star.

        Notes
        -----
        A star that is not in the photometry is not in this list.
        """
        listed = self.photometry[self.photometry["marker name"] != ""]
        _, first_rows = np.unique(listed["star_id"], return_index=True)
        columns = ["star_id", "ra", "dec", "xcenter", "ycenter", "marker name"]
        return SourceListData(input_data=QTable(listed[columns][first_rows]))

    def make_seeing_profile(self):
        """
        Draw the seeing profile of the target and save it.

        Returns
        -------
        `pathlib.Path`
            The file written.

        Raises
        ------
        ReportProblem
            If no star can be centered at the position of the target, or if the
            centering ends up on another star.
        """
        radius, inner, outer, x, y = (
            self.target_row[name].value
            for name in (
                "aperture",
                "annulus_inner",
                "annulus_outer",
                "xcenter",
                "ycenter",
            )
        )
        try:
            profile = CenterAndProfile(
                self.data.astype(float),
                (x, y),
                profile_radius=60,
                centering_cutout_size=20,
            )
        except RuntimeError as err:
            raise ReportProblem(
                f"No star could be centered at the position of TIC {self.toi.tic_id} "
                f"on this image ({err}). Try another image of the night."
            ) from err
        distance = np.hypot(profile.center[0] - x, profile.center[1] - y)
        if distance > CENTER_LIMIT * radius:
            raise ReportProblem(
                f"The seeing profile was not made, because it came out centered "
                f"{distance:.1f} pixels from where your photometry measured TIC "
                f"{self.toi.tic_id}. There is probably a brighter star next to the "
                "target. Try another image of the night, one with sharper stars if "
                "you can."
            )

        r_exact, counts = profile.pixel_values_in_profile
        fig = seeing_plot(
            r_exact,
            counts / profile.radial_profile.profile.max(),
            profile.radial_profile.radius,
            profile.normalized_profile,
            profile.HWHM,
            f"TIC {self.toi.tic_id}   {self.header['DATE-OBS']}   "
            f"{self.image_path.name}",
            photometry_settings=PhotometryApertures(
                radius=radius,
                gap=inner - radius,
                annulus_width=outer - inner,
                fwhm_estimate=profile.FWHM,
            ),
            figure=Figure(figsize=(10, 5)),
        )
        path = self.folder / self.names.seeing_profile
        self.folder.mkdir(exist_ok=True)
        fig.savefig(path, facecolor="w")
        return path

    def default_comparison_stars(self):
        """
        The comparison stars to plot unless others are chosen.

        Returns
        -------
        list of int
            The ``star_id`` of the five comparison stars closest in brightness
            to the target, sorted, or of all of them if fewer were used.

        Notes
        -----
        The brightness is the median of the net counts over the night, in the
        passband of the report, and stars are compared by their difference in
        magnitude from the target. Only stars that the relative flux used are
        chosen.
        """
        night = self._night()

        def brightness(star_id):
            counts = night["aperture_net_cnts"][night["star_id"] == star_id]
            return -2.5 * np.log10(np.nanmedian(counts.value))

        target = brightness(self.target_row["star_id"])
        closest = sorted(
            self.comparison_stars, key=lambda star: abs(brightness(star) - target)
        )
        return sorted(closest[:N_DEFAULT_COMPARISONS])

    def comparison_offset(self, star_ids):
        """
        A distance between light curves that keeps those of the stars apart.

        Parameters
        ----------
        star_ids : iterable of int
            The ``star_id`` of each star.

        Returns
        -------
        float
            Four times the largest scatter of the scaled light curves of the
            stars, rounded up to a multiple of 0.01.
        """
        night = self._night()
        scatter = max(np.std(_scaled_flux(night, star)) for star in star_ids)
        return float(np.ceil(400 * scatter) / 100)

    def plot_comparison_lightcurves(self, star_ids, offset, save_as=None):
        """
        Plot the light curves of comparison stars in the report's passband.

        Parameters
        ----------
        star_ids : iterable of int
            The ``star_id`` of each star to plot.

        offset : float
            The vertical distance between the light curves of adjacent stars.

        save_as : str or `pathlib.Path`, optional
            The path of the file to save the plot to. By default the plot is
            not saved.

        Returns
        -------
        `matplotlib.figure.Figure`
            The figure with the plot.
        """
        return plot_comparison_lightcurves(
            self._night(), star_ids, self.toi, offset=offset, save_as=save_as
        )

    def make_comparison_lightcurves(self, star_ids, offset):
        """
        Plot the light curves of comparison stars and save the plot.

        Parameters
        ----------
        star_ids : iterable of int
            The ``star_id`` of each star to plot.

        offset : float
            The vertical distance between the light curves of adjacent stars.

        Returns
        -------
        `pathlib.Path`
            The file written.
        """
        path = self.folder / self.names.compstar_lightcurves
        self.plot_comparison_lightcurves(star_ids, offset, save_as=path)
        return path

    def files(self):
        """
        The nine files of the report, whether or not they have been made.

        Returns
        -------
        list of tuple
            The path, a short description and the notebook that makes it, for
            each file.
        """
        names = self.names
        relative_flux = "Calculate relative flux, with the TIC info file chosen"
        light_curve = "Second exoplanet model fit"
        files = [
            (names.measurements, "Measurements table", relative_flux),
            (names.aperture_locations, "Aperture locations", relative_flux),
            (names.lightcurve, "Transit light curve plot", light_curve),
            (
                names.compstar_lightcurves,
                "Comparison star light curves",
                "This notebook, step 6",
            ),
            (names.seeing_profile, "Seeing profile", "This notebook, step 4"),
            (names.field_image, "Field image", "This notebook, step 5"),
            (names.field_image_zoom, "Zoomed-in field image", "This notebook, step 5"),
            (names.plate_solved_image, "Plate-solved image", "This notebook, step 3"),
            (names.notes, "Notes (text of the email)", "This notebook, step 7"),
        ]
        return [(self.folder / name, *rest) for name, *rest in files]


def _read_photometry(path):
    """Read a relative flux file and check that it has what the report needs."""
    try:
        photometry = PhotometryData.read(path)
    except ValueError as err:
        raise ReportProblem(
            f"{path.name} could not be read as a photometry file ({err})."
        ) from err
    if "relative_flux" not in photometry.colnames:
        raise ReportProblem(
            f"{path.name} has no relative flux in it. Choose the file made by the "
            "notebook Calculate relative flux, whose name ends in "
            "-relative-flux.ecsv."
        )
    if "marker name" not in photometry.colnames:
        raise ReportProblem(
            f"{path.name} was made by an older version of Calculate relative flux "
            "and does not say which stars were in your source list. Run Calculate "
            "relative flux again, then choose the new file."
        )
    # An empty string in an ECSV file is read as a masked value.
    photometry["marker name"] = np.ma.filled(photometry["marker name"], "")
    return photometry


def _filled(text, name):
    """The text or, if it is empty, the name of what goes there in brackets."""
    return str(text).strip() or f"[{name}]"


def short_bjd(time):
    """
    A Julian date as it is written in a TESS report.

    Parameters
    ----------
    time : float or str
        The Julian date.

    Returns
    -------
    str
        The last four digits before the decimal point and four digits after
        it, e.g. "9910.8577" for 2459910.8577. If ``time`` is not a number it
        is returned as it is.
    """
    try:
        return f"{round(float(time), 4) % 10000:09.4f}"
    except ValueError:
        return time


def minutes_late(measured_tc, predicted_tc):
    """
    How long after the predicted mid-transit time the measured one is.

    Parameters
    ----------
    measured_tc : str
        The measured mid-transit time, a Julian date.

    predicted_tc : str
        The predicted mid-transit time, a Julian date.

    Returns
    -------
    float or None
        The difference in minutes, negative if the transit was early, or None
        if either time is not a number.

    Notes
    -----
    Only the last four digits before the decimal point of each time are used,
    because the times in a report are written that way. A time given as
    2458353.76, 58353.76 or 8353.76 is therefore the same time, and the two
    times are taken to be less than 5000 days apart.
    """
    try:
        measured, predicted = float(measured_tc), float(predicted_tc)
    except ValueError:
        return None
    days = (measured - predicted + 5000) % 10000 - 5000
    return (days * u.day).to_value(u.min)


def _article(text):
    """The "a" or "an" before a word or a number in digits ("8", "11", "18")."""
    return "an" if re.match(r"[aeiou]|8|(11|18)(\.|$)", text) else "a"


def observation_notes(
    *,
    observers,
    coverage,
    date,
    passband,
    direction,
    minutes,
    tc_error,
    depth,
    event,
    neighbor,
    aperture,
    fwhm,
    predicted_tc,
    measured_tc,
    neb_check,
    gapped=False,
    nominal=False,
    remarks="",
):
    """
    Write the notes of a TESS report: the text of the email about the observation.

    Parameters
    ----------
    observers : str
        The observers and the observatory, e.g. "Ann Lee and Sam Roe/Feder".

    coverage : str
        How much of the transit was observed: "full", "ingress" or "egress".

    date : str
        The UT date of the first image, as YYYYMMDD.

    passband : str
        The filter.

    direction : str
        Whether the event was "early", "late" or "on-time".

    minutes : str
        How many minutes early or late the event was. Not used if the event
        was on time.

    tc_error : str
        The uncertainty of the predicted mid-transit time, in minutes.

    depth : str
        The depth of the event, in parts per thousand.

    event : str
        What was detected, e.g. "event" or "egress".

    neighbor : str
        The star that is also in the target aperture, e.g.
        ``dT=3.1 neighbor 1" SW``. Empty if the aperture is uncontaminated.

    aperture : str
        The radius of the target aperture, in arcsec.

    fwhm : str
        The typical width (FWHM) of the stars, in arcsec.

    predicted_tc : str
        The predicted mid-transit time.

    measured_tc : str
        The measured mid-transit time, or why there is none.

    neb_check : str
        What was done to check for nearby eclipsing binaries.

    gapped : bool, optional
        Whether there is a break in the data.

    nominal : bool, optional
        Whether a different part of the transit was seen than was predicted.

    remarks : str, optional
        Anything else, added as a last paragraph.

    Returns
    -------
    str
        A sentence that sums up the observation, then five numbered items.

    Notes
    -----
    The layout is the one TFOP SG1 asks for in the email about an observation.
    The text is meant to be read over and edited before it is sent. Anything
    given as an empty string is replaced by its name in square brackets, so
    that what is missing is easy to find. The exception is ``neighbor``: when
    it is empty the aperture is called uncontaminated. The number of sigma is
    the minutes early or late divided by ``tc_error``; it is left to fill in
    if either is not a number or ``tc_error`` is zero.
    """
    coverage = "gapped " * gapped + "nominal " * nominal + _filled(coverage, "coverage")
    if direction == "on-time":
        timing = "an on-time"
    else:
        minutes = _filled(minutes, "minutes")
        try:
            # Two significant digits, never with an exponent.
            sigma = np.format_float_positional(
                float(minutes) / float(tc_error),
                precision=2,
                fractional=False,
                trim="-",
            )
        except (ValueError, ZeroDivisionError):
            sigma = "[sigma]"
        timing = f"{_article(minutes)} {minutes} min ({sigma}σ) {direction}"
    aperture = _filled(aperture, "aperture radius")
    neighbor = neighbor.strip()
    if neighbor:
        target_aperture = (
            f'{_article(aperture)} {aperture}" target aperture that is '
            f"contaminated with a {neighbor}"
        )
    else:
        target_aperture = f'an uncontaminated {aperture}" target aperture'
    lines = [
        f"{_filled(observers, 'observers/observatory')} observed "
        f"{_article(coverage)} {coverage} on {date} in {passband} and detected "
        f"{timing} {_filled(depth, 'depth')} ppt {_filled(event, 'event')} using "
        f"{target_aperture}.",
        "",
        f'1. Aperture radius = {aperture}"',
        f"2. Typical FWHM = {_filled(fwhm, 'FWHM')}\"",
        f"3. Predicted Tc = {_filled(predicted_tc, 'predicted Tc')}",
        f"4. Measured Tc = {_filled(measured_tc, 'measured Tc')}",
        f"5. {_filled(neb_check, 'NEB check')}",
    ]
    if remarks.strip():
        lines += ["", remarks.strip()]
    return "\n".join(lines) + "\n"
