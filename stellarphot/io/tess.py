import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Annotated

import requests
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.table import Table
from astropy.time import Time
from pydantic import BaseModel, ConfigDict

from stellarphot.core import SourceListData
from stellarphot.settings.astropy_pydantic import (
    AstropyValidator,
    QuantityType,
    WithPhysicalType,
)
from stellarphot.transit_fitting.io import get_tic_info

__all__ = [
    "tess_photometry_setup",
    "tess_report_folder",
    "TessSubmission",
    "TOI",
    "TessTargetFile",
    "TESS_REPORT_FOLDER",
    "DEFAULT_TELESCOPE_CODE",
]

# Name of the folder the TESS report files of one night go in
TESS_REPORT_FOLDER = "TESS-report-files"
# Used in file names when the observatory has no TESS telescope code
DEFAULT_TELESCOPE_CODE = "Paul-P-Feder-0.4m"

# Makes me want to vomit, but....
DEFAULT_TABLE_LOCATION = "who.the.heck.knows"
EXOFOP_TARGET_URL = "https://exofop.ipac.caltech.edu/tess/target.php"
GAIA_APERTURE_SERVER = "https://www.astro.louisville.edu/"
TIC_regex = re.compile(r"[tT][iI][cC][^\d]?(?P<star>\d+)(?P<planet>\.\d\d)?")

MODEL_DEFAULT_CONFIGURATION = ConfigDict(
    # Make sure default values are valid
    validate_default=True,
    # Make sure changes to values made after initialization are valid
    validate_assignment=True,
    # Make sure there are no extra fields
    extra="forbid",
)


def _exofop_float(value, description):
    """
    Convert a value from ExoFOP JSON, which serves numbers as strings and
    missing values as empty strings, to a float.
    """
    try:
        return float(value)
    except (TypeError, ValueError) as err:
        raise RuntimeError(
            f"ExoFOP did not provide a usable value for {description}: {value!r}"
        ) from err


def tess_report_folder(photometry_file):
    """
    The folder for the TESS report files that go with a photometry file.

    Parameters
    ----------
    photometry_file : str or `pathlib.Path`
        Path of the photometry file of one night.

    Returns
    -------
    `pathlib.Path`
        Path of the folder, beside the photometry file.

    Notes
    -----
    The folder is not created.
    """
    return Path(photometry_file).parent / TESS_REPORT_FOLDER


@dataclass
class TessSubmission:
    """
    A data class to represent TESS submissions.

    Parameters
    ----------

    telescope_code : str
        The telescope code, e.g. "SRO" or "TJO"

    filter : str
        The filter used for the observations, e.g. "Ic" or "Rc"

    utc_start : str
        The UTC date of the first observation, in YYYYMMDD format

    tic_id : int
        The TIC ID of the target

    planet_number : int
        The planet number, if applicable

    Attributes
    ----------

    aperture_locations : str

    apertures : str

    base_name : str

    field_image : str

    field_image_zoom : str

    filter: str
        The filter used for the observations, e.g. "Ic" or "Rc"

    lightcurve : str

    measurements : str

    notes : str

    planet_number : int
        The planet number, if applicable

    plate_solved_image : str

    seeing_profile : str

    tic_coord : `astropy.coordinates.SkyCoord`

    tic_id : int
        The TIC ID of the target

    telescope_code : str
        The telescope code, e.g. "SRO" or "TJO"

    utc_start : str
        The UTC date of the first observation, in YYYYMMDD format

    """

    telescope_code: str
    filter: str
    utc_start: str
    tic_id: int
    planet_number: int

    def __post_init__(self, *args, **kwargs):
        self._tic_info = None

    @classmethod
    def from_header(cls, header, telescope_code="", planet=0):
        """
        Create a TessSubmission from a FITS header

        Parameters
        ----------
        header : `astropy.io.fits.Header`
            The FITS header to parse

        telescope_code : str
            The telescope code, e.g. "SRO" or "TJO"

        planet : int
            The planet number, if applicable
        """

        tic_id = 0
        filter = ""
        fails = {}
        try:
            dateobs = header["date-obs"]
        except KeyError:
            fails["utc_start"] = "UTC date of first image"
        else:
            dateobs = dateobs.split("T")[0].replace("-", "")

        try:
            filter = header["filter"]
        except KeyError:
            fails["filter"] = "filter/passband"

        try:
            obj = header["object"]
        except KeyError:
            fails["tic_id"] = "TIC ID number"
        else:
            result = TIC_regex.match(obj)
            if result:
                tic_id = int(result.group("star"))
                # Explicit argument overrules the header
                if result.group("planet") and not planet:
                    # Drop the leading period from the match
                    planet = int(result.group("planet")[1:])
            else:
                # No star from the object after all
                fails["tic_id"] = "TIC ID number"

        fail = []
        for k, v in fails.items():
            fail.append(f"Unable to determine {k}, {v}, from header.")

        fail = "\n".join(fail)

        if fail:
            raise ValueError(fail)

        return cls(
            utc_start=dateobs,
            filter=filter,
            telescope_code=telescope_code,
            tic_id=tic_id,
            planet_number=planet,
        )

    @classmethod
    def from_photometry(
        cls, photometry, tic_id, passband=None, telescope_code=None, planet=1
    ):
        """
        Create a TessSubmission from photometry

        Parameters
        ----------
        photometry : `stellarphot.PhotometryData`
            The photometry the report is about.

        tic_id : int
            The TIC ID of the target.

        passband : str, optional
            The passband of the images the report is for. Required if the
            photometry has more than one passband.

        telescope_code : str, optional
            The telescope code, e.g. "SRO" or "TJO". Defaults to the TESS
            telescope code of the photometry's observatory or, if there is
            none, `DEFAULT_TELESCOPE_CODE`. Spaces inside it become dashes.
            A blank code (empty or only spaces) also gives
            `DEFAULT_TELESCOPE_CODE`.

        planet : int, optional
            The planet number, e.g. 1 for ".01".

        Returns
        -------
        `TessSubmission`
            The submission for the images in that passband.

        Raises
        ------
        ValueError
            If ``passband`` is not given and the photometry does not have
            exactly one passband, or if no image is in ``passband``.

        Notes
        -----
        Spaces in a ``telescope_code`` argument are replaced with dashes
        because the code becomes part of file names.
        """
        passbands = sorted({str(pb) for pb in photometry["passband"]})
        found = ", ".join(passbands)
        if passband is None:
            if len(passbands) != 1:
                raise ValueError(
                    "A passband must be given because the photometry does not "
                    f"have exactly one. Passbands found: {found}"
                )
            passband = passbands[0]
        elif passband not in passbands:
            raise ValueError(
                f"No photometry in passband {passband!r}. Passbands found: {found}"
            )

        in_passband = photometry["passband"] == passband
        first_date = Time(photometry["date-obs"][in_passband]).utc.min()

        if telescope_code is None:
            observatory = photometry.observatory
            telescope_code = (observatory and observatory.TESS_telescope_code) or ""
        telescope_code = (
            telescope_code.strip().replace(" ", "-") or DEFAULT_TELESCOPE_CODE
        )

        return cls(
            telescope_code=telescope_code,
            filter=passband,
            utc_start=first_date.strftime("%Y%m%d"),
            tic_id=int(tic_id),
            planet_number=planet,
        )

    def _valid_tele_code(self):
        return len(self.telescope_code) > 0

    def _valid_planet(self):
        return self.planet_number > 0

    def _valid_tic_num(self):
        return self.tic_id < 10_000_000_000

    def _valid(self):
        """
        Check whether the information so far is valid, meaning:
         + Telescope code is not the empty string
         + Planet number is not zero
         + TIC ID is not more than 10 digits
        """
        valid = (
            self._valid_tele_code() and self._valid_planet() and self._valid_tic_num()
        )
        return valid

    @property
    def base_name(self):
        """
        The base name of the submission, e.g. "TIC123456789-01_20200101_SRO_Ic"
        """
        if self._valid():
            pieces = [
                f"TIC{self.tic_id}-{self.planet_number:02d}",
                self.utc_start,
                self.telescope_code,
                self.filter,
            ]
            return "_".join(pieces)

    @property
    def seeing_profile(self):
        """
        The name of the seeing profile file,
        e.g. "TIC123456789-01_20200101_SRO_Ic_seeing-profile.png"
        """
        return self.base_name + "_seeing-profile.png"

    @property
    def field_image(self):
        """
        The name of the field image file,
        e.g. "TIC123456789-01_20200101_SRO_Ic_field.png"
        """
        return self.base_name + "_field.png"

    @property
    def field_image_zoom(self):
        """
        The name of the zoomed-in field image file,
        e.g. "TIC123456789-01_20200101_SRO_Ic_field-zoom.png"
        """
        return self.base_name + "_field-zoom.png"

    @property
    def apertures(self):
        """
        The name of the apertures file,
        e.g. "TIC123456789-01_20200101_SRO_Ic_measurements.apertures"
        """
        return self.base_name + "_measurements.apertures"

    @property
    def measurements(self):
        """
        The name of the measurements file,
        e.g. "TIC123456789-01_20200101_SRO_Ic_measurements.csv"
        """
        return self.base_name + "_measurements.csv"

    @property
    def aperture_locations(self):
        """
        The name of the file of aperture locations,
        e.g. "TIC123456789-01_20200101_SRO_Ic_measurement_apertures.csv"
        """
        return self.base_name + "_measurement_apertures.csv"

    @property
    def lightcurve(self):
        """
        The name of the light curve file,
        e.g. "TIC123456789-01_20200101_SRO_Ic_lightcurve.png"
        """
        return self.base_name + "_lightcurve.png"

    @property
    def plate_solved_image(self):
        """
        The name of the plate-solved FITS image,
        e.g. "TIC123456789-01_20200101_SRO_Ic_WCS.fits"
        """
        return self.base_name + "_WCS.fits"

    @property
    def notes(self):
        """
        The name of the notes file, which holds the text of the report email,
        e.g. "TIC123456789-01_20200101_SRO_Ic_notes.txt"
        """
        return self.base_name + "_notes.txt"

    @property
    def tic_coord(self):
        """
        The SkyCoord of the target, from the TIC catalog.
        """
        if not self._tic_info:
            self._tic_info = get_tic_info(self.tic_id)
        return SkyCoord(
            ra=self._tic_info["ra"][0], dec=self._tic_info["dec"][0], unit="degree"
        )

    def invalid_parts(self):
        """
        Prints a string identifying parts of the submission that are invalid.
        If submission valid, returns nothing.
        """
        if self._valid():
            return

        if not self._valid_tele_code():
            print(f"Telescope code {self.telescope_code} is not valid")

        if not self._valid_planet():
            print(f"Planet number {self.planet_number} is not valid")

        if not self._valid_tic_num():
            print(f"TIC ID {self.tic_id} is not valid.")


class TOI(BaseModel):
    """
    Represent a TOI from the ExoFOP database.

    Parameters
    ----------

    tic_id : int
        The TIC ID of the target.

    planet_number : int, optional
        The planet number, e.g. 1 for ".01". Defaults to 1, so information
        files written before this field existed still load.

    coord : `astropy.coordinates.SkyCoord`
        The coordinates of the target.

    depth_ppt : float
        The depth of the transit in parts per thousand.

    depth_error_ppt : float
        The error in the depth of the transit in parts per thousand.

    duration : `astropy.units.Quantity`
        The duration of the transit; must have units of time.

    duration_error : `astropy.units.Quantity`
        The error in the duration of the transit; must have units of time.

    epoch : `astropy.time.Time`
        The epoch of the transit.

    epoch_error : `astropy.units.Quantity`
        The error in the epoch of the transit; must have units of time.

    period : `astropy.units.Quantity`
        The period of the transit; must have units of time.

    period_error : `astropy.units.Quantity`
        The error in the period of the transit; must have units of time.

    tess_mag : float
        The TESS magnitude of the target.

    tess_mag_error : float
        The error in the TESS magnitude of the target.

    toi_number : str, optional
        The number of the TOI with its planet, e.g. "5868.01".
    """

    model_config = MODEL_DEFAULT_CONFIGURATION

    tic_id: int
    planet_number: int = 1
    coord: Annotated[SkyCoord, AstropyValidator]
    depth_ppt: float
    depth_error_ppt: float
    duration: Annotated[QuantityType, WithPhysicalType("time")]
    duration_error: Annotated[QuantityType, WithPhysicalType("time")]
    epoch: Annotated[Time, AstropyValidator]
    epoch_error: Annotated[QuantityType, WithPhysicalType("time")]
    period: Annotated[QuantityType, WithPhysicalType("time")]
    period_error: Annotated[QuantityType, WithPhysicalType("time")]
    tess_mag: float
    tess_mag_error: float
    toi_number: str = ""

    @classmethod
    def from_tic_id(cls, tic_id):
        """
        Create a TOI object from a numerical TIC ID number. The information,
        including the coordinates, is obtained from the single-target JSON
        endpoint at ExoFOP-TESS.
        """
        # Use the single-target endpoint (a few tens of kB) instead of the full
        # TOI table (several MB that takes the server most of a minute to
        # generate), which frequently timed out. See #623. The trailing bare
        # "json" (no "=value") is the form the ExoFOP server expects.
        response = requests.get(f"{EXOFOP_TARGET_URL}?id={tic_id}&json", timeout=30)
        response.raise_for_status()
        try:
            target_info = response.json()
        except ValueError as err:
            # ExoFOP responds with HTTP 200 and a plain-text body, e.g.
            # 'No TIC object found for "12345"', when the TIC ID is unknown.
            raise RuntimeError(
                f"ExoFOP returned an unusable response for TIC {tic_id}: "
                f"{response.text[:200]!r}"
            ) from err

        missing_keys = [
            key
            for key in ("planet_parameters", "magnitudes", "coordinates")
            if key not in target_info
        ]
        if missing_keys:
            raise RuntimeError(
                f"ExoFOP response for TIC {tic_id} is missing expected "
                f"data: {', '.join(missing_keys)}"
            )

        # planet_parameters is a flat list in which entries containing a "prov"
        # key are provenance headers; the data entries that follow a header
        # (which have no "prov" key) belong to that provenance until the next
        # header. We only want the parameters the TESS project assigned to the
        # TOI, not e.g. user-supplied CTOI parameters.
        current_provenance = None
        toi_entries = []
        for entry in target_info["planet_parameters"]:
            if "prov" in entry:
                current_provenance = entry["prov"]
            elif current_provenance == "toi":
                toi_entries.append(entry)

        if len(toi_entries) != 1:
            raise RuntimeError(
                f"Found {len(toi_entries)} TOI entries for TIC {tic_id} "
                "on ExoFOP, expected one."
            )
        planet = toi_entries[0]

        # ExoFOP names the planet e.g. "TIC 236158940.01"; keep the planet
        # number instead of assuming every TOI is ".01" (see #818). Fall
        # back to 1 if the name is missing or has no such suffix.
        name_match = re.search(r"\.(\d+)$", str(planet.get("name", "")))
        planet_number = int(name_match.group(1)) if name_match else 1

        for magnitude in target_info["magnitudes"]:
            if magnitude["band"] == "TESS":
                tess_mag = _exofop_float(magnitude["value"], "TESS magnitude")
                tess_mag_error = _exofop_float(
                    magnitude["value_e"], "TESS magnitude error"
                )
                break
        else:
            raise RuntimeError(f"No TESS magnitude found for TIC {tic_id} on ExoFOP.")

        coordinates = target_info["coordinates"]

        return cls(
            tic_id=tic_id,
            planet_number=planet_number,
            coord=SkyCoord(
                ra=_exofop_float(coordinates["ra"], "right ascension"),
                dec=_exofop_float(coordinates["dec"], "declination"),
                unit="degree",
            ),
            depth_ppt=_exofop_float(planet["dep_p"], "transit depth") / 1000,
            depth_error_ppt=_exofop_float(planet["dep_p_e"], "transit depth error")
            / 1000,
            duration=_exofop_float(planet["dur"], "transit duration") * u.hour,
            duration_error=_exofop_float(planet["dur_e"], "transit duration error")
            * u.hour,
            epoch=Time(
                _exofop_float(planet["epoch"], "epoch"), scale="tdb", format="jd"
            ),
            epoch_error=_exofop_float(planet["epoch_e"], "epoch error") * u.day,
            period=_exofop_float(planet["per"], "period") * u.day,
            period_error=_exofop_float(planet["per_e"], "period error") * u.day,
            tess_mag=tess_mag,
            tess_mag_error=tess_mag_error,
            # ExoFOP gives the name as, e.g., "TOI 5868.01".
            toi_number=(planet.get("toi") or "").removeprefix("TOI").strip(),
        )

    def transit_time_for_observation(self, obs_times):
        """
        Calculate the transit time for a set of observation times.

        Parameters
        ----------

        obs_times : `astropy.time.Time`
            The times of the observations.

        Returns
        -------

        `astropy.time.Time`
            The transit times for the observations.
        """
        first_obs = obs_times[0]
        # Find the transit nearest the first observation time. Rounding the
        # phase to the nearest integer gives the cycle number of that transit
        # regardless of whether the observation is before or after the epoch.
        # Note that int() instead of round() would truncate toward zero, which
        # gives the wrong cycle for observations before the epoch (see #594).
        phase = ((first_obs - self.epoch) / self.period).to_value(
            u.dimensionless_unscaled
        )
        cycle_number = round(phase)
        that_transit = cycle_number * self.period + self.epoch

        # Check -- are we way, way, way off from a transit?
        if abs(first_obs - that_transit) > 3 * self.duration:
            warnings.warn("Observation times are far from a transit.", stacklevel=2)

        return that_transit


def tess_photometry_setup(tic_id=None, TOI_object=None, overwrite=False):
    """
    Set up the photometry for a TESS target.

    Parameters
    ----------

    TIC_ID : int, optional
        The TIC ID of the target. Must provide either this or TOI_object.

    TOI_object : `stellarphot.io.TOI`, optional
        The TOI object for the target. Must provide either this or TIC_ID.

    Returns
    -------

    Nothing. Writes files with the TESS target information.
    """
    if tic_id:
        toi = TOI.from_tic_id(tic_id)
    elif TOI_object:
        toi = TOI_object
    else:
        raise ValueError("Must provide either TIC ID or TOI object.")

    ttf = TessTargetFile(toi.coord, toi.tess_mag, toi.depth_ppt)
    new_table = Table(
        {
            "star_id": list(range(len(ttf.table))),
            "ra": ttf.table["coords"].ra,
            "dec": ttf.table["coords"].dec,
            "marker name": ["TESS Targets"] * len(ttf.table),
            "coords": ttf.table["coords"],
        }
    )
    sld = SourceListData(input_data=new_table)
    sl_name = f"TIC-{toi.tic_id}-source-list-input.ecsv"
    try:
        sld.write(sl_name, overwrite=overwrite)
    except OSError as e:
        raise FileExistsError(
            f"Source list {sl_name} already exists: Use overwrite=True to replace"
        ) from e

    info_path = Path(f"TIC-{toi.tic_id}-info.json")
    if info_path.exists() and not overwrite:
        raise FileExistsError(
            f"{info_path} already exists. Use overwrite=True to replace."
        )
    with open(info_path, "w") as f:
        f.write(toi.model_dump_json(indent=2))


@dataclass
class TessTargetFile:
    """
    A class to hold information about a TESS target file.  It will retrieve all
    GAIA EDR3 sources within 2.5 arcminutes of the target using the online service at:
    https://www.astro.louisville.edu/gaia_to_aij/index.html

    Parameters
    ----------

    coord : `astropy.coordinates.SkyCoord`
        The coordinates of the target.

    magnitude : float
        The magnitude of the target.

    depth : float
        The depth of the transit.

    file : str, optional
        The path to a file that will be written containing the GAIA sources
        within 2.5 arcminutes the TESS target. If not provided, a temporary
        file will be created.

    Attributes
    ----------

    aperture_server : str
        The URL of the aperture server.

    coord : `astropy.coordinates.SkyCoord`
        The coordinates of the target.

    depth : float
        The depth of the transit.

    file : str
        The path to the file to create with the downloaded GAIA
        data. If not provided, a temporary file will be created.

    magnitude : float
        The magnitude of the target.

    table : `astropy.table.Table`
        A table of targets read in from target_file.

    target_file : str
        The path to the target file.

    target_table : `astropy.table.Table`
        The target table.

    """

    coord: SkyCoord
    magnitude: float
    depth: float
    file: str = ""

    def __post_init__(self):
        self.aperture_server = GAIA_APERTURE_SERVER
        if not self.file:
            # Be sure not to delete the file -- otherwise, on windows,
            # the file is deleted immediately as far as I can tell.
            self.file = NamedTemporaryFile(delete=False)
        self._path = Path(self.file.name)
        self.target_file = self._retrieve_target_file()
        self.target_table = self._build_table()

    def _retrieve_target_file(self):
        params = dict(
            ra=self.coord.ra.to_string(unit="hour", decimal=False, sep=":"),
            dec=self.coord.dec.to_string(unit="degree", decimal=False, sep=":"),
            mag=self.magnitude,
            depth=self.depth,
        )
        result = requests.get(
            self.aperture_server + "cgi-bin/gaia_to_aij/upload_request.cgi",
            params=params,
            timeout=15,  # If no response in 15 seconds we won't ever get one...
        )
        if result.status_code != 200:
            raise requests.ConnectionError(
                f"Failed to retrieve target file: {result.text}"
            )

        links = re.search(
            'href="(.+)"',
            result.text.replace("\n", ""),
        )
        if links is None:
            # The server responded (status 200) but the body contains no
            # download link, which happens when the service is up but
            # misbehaving. Raise a clear, catchable error rather than letting
            # the subsequent subscript fail with an opaque TypeError.
            raise ValueError(
                "GAIA target-file service returned no download link; the "
                f"server may be misbehaving. Response was: {result.text!r}"
            )
        download_link = self.aperture_server + links[1]
        target_file_contents = requests.get(download_link)
        # Write GAIA data to local file
        with open(self._path, "w") as f:
            f.write(target_file_contents.text)

    def _build_table(self):
        from stellarphot.utils.comparison_utils import read_file

        self.table = read_file(self._path)
