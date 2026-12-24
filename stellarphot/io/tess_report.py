"""
Make the seeing profile for a TESS report and list the report's files.

The notebook ``tess-report-files.ipynb`` uses this. The parts of it that need
widgets are in `stellarphot.gui.tess_report`.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import QTable, Row
from astropy.time import Time
from astropy.wcs import WCS
from matplotlib.figure import Figure
from pydantic import ValidationError

from stellarphot import PhotometryData, SourceListData
from stellarphot.io.tess import TOI, TessSubmission, tess_report_folder
from stellarphot.photometry import CenterAndProfile
from stellarphot.plotting import seeing_plot
from stellarphot.settings import PhotometryApertures

__all__ = ["ReportProblem", "TessReport"]

# The star in the photometry nearest the TIC position must be closer than
# this to count as the target.
TARGET_LIMIT = 3 * u.arcsec
# The seeing profile must be centered within this fraction of the aperture
# radius of where the photometry measured the target. Both are centroids of the
# same star, so they normally agree to well under a pixel.
CENTER_LIMIT = 0.5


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
    def n_comparisons(self):
        """The number of comparison stars the relative flux used."""
        used = self.photometry["used_as_comparison"]
        return len(set(self.photometry["star_id"][used]))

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

    def files(self):
        """
        The six files of the report, whether or not they have been made.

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
            (names.seeing_profile, "Seeing profile", "This notebook, step 4"),
            (names.field_image, "Field image", "This notebook, step 5"),
            (names.field_image_zoom, "Zoomed-in field image", "This notebook, step 5"),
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
