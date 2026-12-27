import json
import re
import warnings
from pathlib import Path

import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.time import Time
from astropy.utils.data import get_pkg_data_filename
from requests import HTTPError, JSONDecodeError

from stellarphot import PhotometryData
from stellarphot.conftest import SERVER_DOWN_ERRORS
from stellarphot.io.tess import (
    DEFAULT_TELESCOPE_CODE,
    TESS_REPORT_FOLDER,
    TOI,
    TessSubmission,
    TessTargetFile,
    tess_photometry_setup,
    tess_report_folder,
)
from stellarphot.settings import Camera, Observatory
from stellarphot.settings.constants import TEST_CAMERA_VALUES, TEST_OBSERVATORY_SETTINGS
from stellarphot.tests.test_core import testphot_clean

GOOD_HEADER = {
    "date-obs": "2022-06-04T05:44:28.010",
    "filter": "ip",
    "object": "TIC-237205154",
}

GOOD_HEADER_WITH_PLANET = {
    "date-obs": "2022-06-04T05:44:28.010",
    "filter": "ip",
    "object": "TIC-237205154.01",
}

BAD_HEADER = {}


def test_good_header_sucess():
    tsub = TessSubmission.from_header(GOOD_HEADER)
    assert tsub.utc_start == "20220604"
    assert tsub.tic_id == 237205154
    assert tsub.planet_number == 0
    assert tsub.telescope_code == ""


def test_good_header_planet_sucess():
    tsub = TessSubmission.from_header(GOOD_HEADER_WITH_PLANET)
    assert tsub.utc_start == "20220604"
    assert tsub.tic_id == 237205154
    assert tsub.planet_number == 1
    assert tsub.telescope_code == ""


def test_bad_header_fails():
    with pytest.raises(ValueError) as e:
        TessSubmission.from_header(BAD_HEADER)
    match_str = ".*UTC date of first image.*filter/passband.*TIC ID number.*"
    assert re.search(match_str, str(e))


def _submission():
    return TessSubmission.from_header(GOOD_HEADER_WITH_PLANET, telescope_code="ABS")


def _photometry(
    dates=("2022-06-05T01:00:00", "2022-06-04T23:59:00"),
    passbands=("SI", "SI"),
    tess_code=None,
):
    """
    PhotometryData with one row for each date and passband.
    """
    table = testphot_clean[[0] * len(dates)]
    table["passband"] = list(passbands)
    table["date-obs"] = Time(list(dates), format="isot", scale="utc")
    observatory = TEST_OBSERVATORY_SETTINGS | {"TESS_telescope_code": tess_code}
    return PhotometryData(
        input_data=table,
        observatory=Observatory(**observatory),
        camera=Camera(**TEST_CAMERA_VALUES),
    )


def test_base_name():
    tsub = _submission()
    assert tsub.base_name == "TIC237205154-01_20220604_ABS_ip"


def test_seeing_profile():
    tsub = _submission()
    assert tsub.seeing_profile == "TIC237205154-01_20220604_ABS_ip_seeing-profile.png"


@pytest.mark.parametrize(
    "name,ending",
    [
        ("measurements", "_measurements.csv"),
        ("aperture_locations", "_measurement_apertures.csv"),
        ("lightcurve", "_lightcurve.png"),
        ("plate_solved_image", "_WCS.fits"),
        ("notes", "_notes.txt"),
    ],
)
def test_report_file_names(name, ending):
    # Each report file name is the base name plus that file's ending.
    assert getattr(_submission(), name) == "TIC237205154-01_20220604_ABS_ip" + ending


def test_from_photometry():
    # The TIC ID may be text, the date is that of the earliest image (the second
    # row), the planet is 1, and an observatory with no telescope code gives the
    # default one.
    tsub = TessSubmission.from_photometry(_photometry(), "237205154")
    assert tsub == TessSubmission(
        telescope_code=DEFAULT_TELESCOPE_CODE,
        filter="SI",
        utc_start="20220604",
        tic_id=237205154,
        planet_number=1,
    )


@pytest.mark.parametrize(
    "tess_code,argument,expected",
    [
        # No code in the observatory gives the default
        (None, None, DEFAULT_TELESCOPE_CODE),
        # An empty code, or one of only spaces, gives the default
        ("", None, DEFAULT_TELESCOPE_CODE),
        (" ", None, DEFAULT_TELESCOPE_CODE),
        # The observatory's code is used
        ("SRO", None, "SRO"),
        # A space becomes a dash because the code is part of file names
        ("tess test", None, "tess-test"),
        # An argument wins over the observatory's code and is trimmed
        ("SRO", " My scope 1 ", "My-scope-1"),
        # A blank argument gives the default
        ("SRO", " ", DEFAULT_TELESCOPE_CODE),
    ],
)
def test_from_photometry_telescope_code(tess_code, argument, expected):
    # Where the telescope code comes from.
    tsub = TessSubmission.from_photometry(
        _photometry(tess_code=tess_code), 237205154, telescope_code=argument
    )
    assert tsub.telescope_code == expected


def test_from_photometry_without_observatory():
    # Photometry with no observatory still gets the default telescope code.
    photometry = _photometry()
    photometry.observatory = None
    tsub = TessSubmission.from_photometry(photometry, 237205154)
    assert tsub.telescope_code == DEFAULT_TELESCOPE_CODE


def test_from_photometry_planet_number():
    # The planet number given goes into the file names.
    tsub = TessSubmission.from_photometry(_photometry(), 237205154, planet=2)
    assert tsub.base_name.startswith("TIC237205154-02_")


def test_from_photometry_passband_picks_the_date():
    # With two passbands, the date comes from the images in the passband asked
    # for, not from the whole night.
    photometry = _photometry(passbands=("SR", "SI"))
    tsub = TessSubmission.from_photometry(photometry, 237205154, passband="SR")
    assert tsub.filter == "SR"
    assert tsub.utc_start == "20220605"


def test_from_photometry_two_passbands_needs_passband():
    # Two passbands and no passband given is an error that lists the passbands.
    photometry = _photometry(passbands=("SR", "SI"))
    with pytest.raises(ValueError, match="SI, SR"):
        TessSubmission.from_photometry(photometry, 237205154)


def test_from_photometry_unknown_passband():
    # Asking for a missing passband is an error that lists the ones there are.
    with pytest.raises(ValueError, match="'B'.*SI"):
        TessSubmission.from_photometry(_photometry(), 237205154, passband="B")


def test_from_photometry_read_from_file(tmp_path):
    # Photometry read from a file gives the same names, including the
    # observatory's telescope code.
    path = tmp_path / "photometry.ecsv"
    _photometry(tess_code="SRO").write(path)
    tsub = TessSubmission.from_photometry(PhotometryData.read(path), 237205154)
    assert tsub.base_name == "TIC237205154-01_20220604_SRO_SI"


def test_tess_report_folder(tmp_path):
    # The folder is beside the photometry file, whose path may be text, and is
    # not created.
    folder = tess_report_folder(str(tmp_path / "photometry.ecsv"))
    assert folder == tmp_path / TESS_REPORT_FOLDER
    assert not folder.exists()


def test_valid_method():
    tsub = TessSubmission.from_header(GOOD_HEADER)

    # Missing telescope code, amopng other things...
    assert not tsub._valid()

    # Fix the code, should still not be valid because of planet number
    tsub.telescope_code = "ABC"
    assert not tsub._valid()

    # Set planet number and should be valid
    tsub.planet_number = 1
    assert tsub._valid()

    # Set invalid TIC number
    tsub.tic_id = 10_000_000_000
    assert not tsub._valid()


@pytest.mark.remote_data
def test_target_file():
    # Getting the target information failed on windows, so the
    # first point of this test is to simply succeed in creating the
    # object

    tic_742648307 = SkyCoord(ra=104.733225, dec=49.968739, unit="degree")
    server_down = False

    try:
        tess_target = TessTargetFile(tic_742648307, magnitude=12, depth=10)
    except SERVER_DOWN_ERRORS:
        server_down = True
        tess_target = None  # Assure tess_target is defined so that we can delete it
    else:
        # Check that the first thing in the list is the TIC object
        check_coords = SkyCoord(
            ra=tess_target.table["RA"][0],
            dec=tess_target.table["Dec"][0],
            unit=("hour", "degree"),
        )
        assert tic_742648307.separation(check_coords).arcsecond < 1
    finally:
        # Make sure that regardless of whether the server is down we delete
        # the temporary file that gets created.

        # On windows the temporary file cannot be deleted because if it is
        # then the file immediately vanished. That means we get a warning
        # about having an open file handle. We can ignore that warning
        # because we don't care about it here.

        # The warning doesn't get generated until the last reference to
        # the object is deleted, so we need to do that here instead of
        # letting it happen at the end of the test.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="unclosed file", category=ResourceWarning
            )
            try:
                del tess_target
            except UnboundLocalError:
                pass

        if server_down:
            # The server at University of Louisville is down sometimes, so
            # xfail this test when that happens
            pytest.xfail("TESS/gaia Server down")


def test_target_file_no_download_link_raises(monkeypatch, tmp_path):
    # When the GAIA aperture service returns HTTP 200 but a body with no
    # download link (i.e. the server is "back but producing garbage"), we
    # should raise a clear, catchable ValueError instead of an opaque
    # ``TypeError: 'NoneType' object is not subscriptable``.
    class FakeResponse:
        status_code = 200
        text = "<html>The server is having a bad day -- no link here.</html>"

    def fake_get(*args, **kwargs):  # noqa: ARG001
        return FakeResponse()

    monkeypatch.setattr("stellarphot.io.tess.requests.get", fake_get)

    coord = SkyCoord(ra=104.733225, dec=49.968739, unit="degree")
    # Provide a file we manage ourselves so TessTargetFile does not create a
    # NamedTemporaryFile that would be left open when construction fails. A
    # leaked open handle raises an unclosed-file ResourceWarning, which is
    # promoted to an error on Windows CI.
    with open(tmp_path / "gaia_targets.dat", "w") as target_file:
        with pytest.raises(ValueError, match="no download link"):
            TessTargetFile(coord, magnitude=12, depth=10, file=target_file)


class FakeExoFOPResponse:
    def __init__(self, payload, status_code=200):
        self._payload = payload
        self.status_code = status_code
        # requests exposes the raw body as .text; from_tic_id includes it in
        # the error it raises when the body is not JSON.
        self.text = payload if isinstance(payload, str) else ""

    def json(self):
        if isinstance(self._payload, str):
            # A string payload represents a plain-text (non-JSON) body, which
            # is what ExoFOP serves for an unknown TIC ID. requests raises
            # JSONDecodeError in that case.
            raise JSONDecodeError("Expecting value", self._payload, 0)
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise HTTPError(f"HTTP status {self.status_code}")


# Minimal planet entry with only the keys from_tic_id consumes; values are
# strings (some with leading-dot decimals) exactly as ExoFOP serves them.
TOI_PLANET_ENTRY = {
    "name": "TIC 236158940.01",
    "toi": "TOI 5868.01",
    "epoch": "2459817.28767",
    "epoch_e": ".0018336",
    "per": "2.677573",
    "per_e": ".000018",
    "dur": "2.885",
    "dur_e": ".286",
    "dep_p": "3310",
    "dep_p_e": "131.317",
}

TESS_MAGNITUDE_ENTRY = {"band": "TESS", "value": "11.3283", "value_e": "0.0145"}

TOI_COORDINATES_ENTRY = {"ra": "313.41952362637397", "dec": "+34.351622812290799"}


def make_exofop_payload(planet_parameters, magnitudes=None):
    if magnitudes is None:
        magnitudes = [TESS_MAGNITUDE_ENTRY]
    return {
        "coordinates": TOI_COORDINATES_ENTRY,
        "planet_parameters": planet_parameters,
        "magnitudes": magnitudes,
    }


class TestTOIFromTicIdOffline:
    """
    Test TOI.from_tic_id parsing of the ExoFOP single-target JSON endpoint
    without any network access. See #623.
    """

    @pytest.fixture
    def exofop_payload(self):
        # Payload captured from
        # https://exofop.ipac.caltech.edu/tess/target.php?id=236158940&json
        with open(get_pkg_data_filename("data/tic-236158940-exofop.json")) as f:
            return json.load(f)

    def patch_network(self, mocker, payload):
        """
        Fake every network access from_tic_id makes and return the mock that
        replaces requests.get so tests can inspect the requested URL. The
        full-TOI-table download and the MAST query must not happen at all.
        """
        fake_get = mocker.patch(
            "stellarphot.io.tess.requests.get",
            return_value=FakeExoFOPResponse(payload),
        )
        mocker.patch(
            "stellarphot.io.tess.get_tic_info",
            side_effect=AssertionError("from_tic_id must not query MAST (#623)"),
        )
        fail_download = mocker.Mock(
            side_effect=AssertionError(
                "from_tic_id must not download the full TOI table (#623)"
            )
        )
        # Guard against the full-table download regressing via either import
        # style. create=True because download_file is no longer imported in
        # stellarphot.io.tess after #623; if a module-level import came back,
        # this patch would rebind it and the guard would fire again.
        mocker.patch("stellarphot.io.tess.download_file", fail_download, create=True)
        # A function-level import inside from_tic_id would resolve the name at
        # call time, bypassing the patch above; patching the source module
        # closes that path.
        mocker.patch("astropy.utils.data.download_file", fail_download)
        return fake_get

    def test_from_tic_id_parses_exofop_json(
        self, mocker, tess_tic_expected_values, exofop_payload
    ):
        tic_id = tess_tic_expected_values["tic_id"]
        fake_get = self.patch_network(mocker, exofop_payload)

        toi = TOI.from_tic_id(tic_id)

        # The single-target endpoint was hit for this TIC ID
        requested_url = fake_get.call_args.args[0]
        assert "target.php" in requested_url
        assert str(tic_id) in requested_url
        assert "json" in requested_url

        assert toi.tic_id == tic_id
        expected_coord = tess_tic_expected_values["expected_coords"]
        assert toi.coord.separation(expected_coord).arcsecond < 1
        # Values below are from the captured payload for TIC 236158940
        assert toi.depth_ppt == pytest.approx(3.310)
        assert toi.depth_error_ppt == pytest.approx(0.131317)
        assert toi.duration == 2.885 * u.hour
        assert toi.duration_error == 0.286 * u.hour
        assert toi.epoch.scale == "tdb"
        assert toi.epoch.jd == pytest.approx(2459817.28767)
        assert toi.epoch_error == 0.0018336 * u.day
        assert toi.period == 2.677573 * u.day
        assert toi.period_error == 1.8e-05 * u.day
        assert toi.tess_mag == pytest.approx(11.3283)
        assert toi.tess_mag_error == pytest.approx(0.0145)
        # Kept without the "TOI" that ExoFOP puts in front of it.
        assert toi.toi_number == "5868.01"

        # Offline version of the round-trip regression test for #427
        new_toi = TOI.model_validate_json(toi.model_dump_json())
        assert toi.coord.separation(new_toi.coord).arcsecond < 0.01

    def test_from_tic_id_keeps_planet_number(self, mocker, tess_tic_expected_values):
        # The planet number comes from the ExoFOP name, not an assumed
        # ".01" (#818), and an information file written before the field
        # existed still loads, with planet_number 1.
        entry = TOI_PLANET_ENTRY | {"name": "TIC 236158940.02", "toi": "TOI 5868.02"}
        payload = make_exofop_payload([{"prov": "toi", "prov_num": "1"}, entry])
        self.patch_network(mocker, payload)

        toi = TOI.from_tic_id(tess_tic_expected_values["tic_id"])
        assert toi.planet_number == 2

        old_style = toi.model_dump(mode="json")
        del old_style["planet_number"]
        assert TOI.model_validate(old_style).planet_number == 1

    def test_from_tic_id_only_uses_toi_provenance(
        self, mocker, tess_tic_expected_values
    ):
        # ExoFOP's "planet_parameters" is a flat list in which entries
        # containing a "prov" key act as section headers; the entries that
        # follow belong to that provenance (TESS-project TOI, user-submitted
        # CTOI, ...) until the next header. This test builds a payload
        # containing both a TOI section and a user section whose entry has a
        # deliberately different period (99.9 d), then checks that from_tic_id
        # returns the TESS-project value (2.677573 d) -- i.e. that user/CTOI
        # parameters are never picked up.
        user_entry = TOI_PLANET_ENTRY | {"per": "99.9"}
        payload = make_exofop_payload(
            [
                {"prov": "toi", "prov_title": "TOIs (TESS Project)", "prov_num": "1"},
                TOI_PLANET_ENTRY,
                {"prov": "user", "prov_title": "User", "prov_num": "2"},
                user_entry,
            ]
        )
        self.patch_network(mocker, payload)
        toi = TOI.from_tic_id(tess_tic_expected_values["tic_id"])
        assert toi.period == 2.677573 * u.day

    @pytest.mark.parametrize(
        "planet_parameters,num_found",
        [
            # Only a user provenance -> no TOI entries
            ([{"prov": "user", "prov_num": "1"}, TOI_PLANET_ENTRY], 0),
            # Two planets in the TOI section
            (
                [{"prov": "toi", "prov_num": "1"}, TOI_PLANET_ENTRY, TOI_PLANET_ENTRY],
                2,
            ),
        ],
    )
    def test_from_tic_id_wrong_number_of_tois_raises(
        self, mocker, tess_tic_expected_values, planet_parameters, num_found
    ):
        # The TOI section of the payload must contain exactly one planet;
        # zero entries (e.g. only a user-submitted CTOI section) or two
        # entries (multi-planet system) should raise a RuntimeError reporting
        # the count, mirroring the old full-table code's "expected one row"
        # check.
        payload = make_exofop_payload(planet_parameters)
        self.patch_network(mocker, payload)
        with pytest.raises(RuntimeError, match=f"Found {num_found}.*expected one"):
            TOI.from_tic_id(tess_tic_expected_values["tic_id"])

    def test_from_tic_id_missing_tess_mag_raises(
        self, mocker, tess_tic_expected_values
    ):
        # A payload whose magnitudes list has no "band": "TESS" entry should
        # raise a RuntimeError naming the TIC ID rather than silently using a
        # different band.
        payload = make_exofop_payload(
            [{"prov": "toi", "prov_num": "1"}, TOI_PLANET_ENTRY],
            magnitudes=[{"band": "V", "value": "11.701", "value_e": "0.057"}],
        )
        self.patch_network(mocker, payload)
        with pytest.raises(RuntimeError, match="TESS magnitude"):
            TOI.from_tic_id(tess_tic_expected_values["tic_id"])

    def test_from_tic_id_empty_value_raises(self, mocker, tess_tic_expected_values):
        # ExoFOP serves missing numbers as empty strings; conversion must fail
        # with a RuntimeError that names the specific field (here "transit
        # duration error") instead of a bare ValueError from float("").
        payload = make_exofop_payload(
            [{"prov": "toi", "prov_num": "1"}, TOI_PLANET_ENTRY | {"dur_e": ""}]
        )
        self.patch_network(mocker, payload)
        with pytest.raises(RuntimeError, match="transit duration error"):
            TOI.from_tic_id(tess_tic_expected_values["tic_id"])

    def test_from_tic_id_non_json_response_raises(
        self, mocker, tess_tic_expected_values
    ):
        # ExoFOP returns HTTP 200 with a plain-text (non-JSON) body when the
        # TIC ID does not exist, e.g. 'No TIC object found for "99..."'. That
        # should surface as a RuntimeError naming the TIC ID and including the
        # response body, not as a bare JSONDecodeError.
        tic_id = tess_tic_expected_values["tic_id"]
        self.patch_network(mocker, f'No TIC object found for "{tic_id}"')
        with pytest.raises(RuntimeError, match=f"TIC {tic_id}.*No TIC object found"):
            TOI.from_tic_id(tic_id)

    @pytest.mark.parametrize(
        "dropped_key", ["planet_parameters", "magnitudes", "coordinates"]
    )
    def test_from_tic_id_incomplete_payload_raises(
        self, mocker, tess_tic_expected_values, dropped_key
    ):
        # A valid-JSON payload missing one of the sections from_tic_id needs
        # should raise a RuntimeError naming the TIC ID and the missing
        # section, not a KeyError.
        tic_id = tess_tic_expected_values["tic_id"]
        payload = make_exofop_payload(
            [{"prov": "toi", "prov_num": "1"}, TOI_PLANET_ENTRY]
        )
        del payload[dropped_key]
        self.patch_network(mocker, payload)
        with pytest.raises(RuntimeError, match=f"TIC {tic_id}.*{dropped_key}"):
            TOI.from_tic_id(tic_id)


class TestTOI:
    @pytest.fixture
    def sample_toi(self):
        toi_dict = {
            "tic_id": 236158940,
            "coord": {
                "ra": "313d25m10.33459171s",
                "dec": "34d21m05.92981069s",
                "representation_type": "spherical",
                "frame": "icrs",
            },
            "depth_ppt": 3.31,
            "depth_error_ppt": 0.13131700000000002,
            "duration": "2.885 h",
            "duration_error": "0.286 h",
            "epoch": {
                "jd1": 2459817.0,
                "jd2": 0.28766999999061227,
                "format": "jd",
                "scale": "tdb",
                "precision": 3,
                "in_subfmt": "*",
                "out_subfmt": "*",
            },
            "epoch_error": "0.0018336 d",
            "period": "2.677573 d",
            "period_error": "1.8e-05 d",
            "tess_mag": 11.3283,
            "tess_mag_error": 0.015,
        }
        return TOI.model_validate(toi_dict)

    @pytest.mark.remote_data
    def test_from_tic_id(self, tess_tic_expected_values):
        # Nothing special about the TIC ID chosen here. It is one we happened
        # to be looking at when writing this test.
        tic_id = tess_tic_expected_values["tic_id"]
        try:
            toi_info = TOI.from_tic_id(tic_id)
        except SERVER_DOWN_ERRORS as e:
            pytest.xfail(f"ExoFOP server down or misbehaving: {e}")
        assert toi_info.tic_id == tic_id

        # Test the coordinate, but not other properties because those may change
        # over time as the planet candidate is better refined. The coordinate
        # should always be the same.
        expected_coord = tess_tic_expected_values["expected_coords"]
        assert toi_info.coord.separation(expected_coord).arcsecond < 1

        # Try round-tripping through json
        # This is a regression test for #427
        json_str = toi_info.model_dump_json()
        new_toi = TOI.model_validate_json(json_str)

        assert toi_info.coord.separation(new_toi.coord).arcsecond < 0.01

    @pytest.mark.parametrize("start_before_midpoint", [True, False])
    def test_transit_time_for_observation(self, sample_toi, start_before_midpoint):
        # For this test we are checking that the correct transit time is identified
        # for a given observation time.
        # For the sake of the test, we are going to use the 124th transit of the TOI
        # as the reference transit.
        reference_midpoint = sample_toi.epoch + 124 * sample_toi.period
        if start_before_midpoint:
            # Start the observation before the midpoint (and before the transit)
            test_time_start = Time(reference_midpoint - 0.8 * sample_toi.duration)
        else:
            # Start the observation after the midpoint
            test_time_start = Time(reference_midpoint + 0.1 * sample_toi.duration)
        obs_times = test_time_start + np.linspace(0, 2) * sample_toi.duration

        assert sample_toi.transit_time_for_observation(obs_times).jd == pytest.approx(
            reference_midpoint.jd
        )

    @pytest.mark.parametrize(
        "phase",
        [-2.6, -2.1, -1.9, -0.9, -0.1, 0.1, 0.9, 123.6],
    )
    def test_transit_time_for_observation_nearest_transit(self, sample_toi, phase):
        # Regression test for #594: the returned transit time should be the
        # transit nearest the first observation time even when the observation
        # is before the tabulated epoch (negative phase).
        expected_midpoint = sample_toi.epoch + round(phase) * sample_toi.period
        test_time_start = sample_toi.epoch + phase * sample_toi.period
        obs_times = test_time_start + np.linspace(0, 2) * sample_toi.duration

        # Observations starting far from a transit generate a warning; the
        # warning must be present in that case and absent otherwise.
        far_from_transit = (
            abs(phase - round(phase)) * sample_toi.period > 3 * sample_toi.duration
        )
        with warnings.catch_warnings(record=True) as recorded:
            warnings.simplefilter("always")
            transit_time = sample_toi.transit_time_for_observation(obs_times)

        far_warnings = [w for w in recorded if "far from a transit" in str(w.message)]
        assert bool(far_warnings) == far_from_transit

        # The identified transit should be the one nearest the start of the
        # observations, so it can be no more than half a period away.
        half_period = 0.5 * sample_toi.period
        assert abs((transit_time - test_time_start).to("day")) <= half_period
        assert transit_time.jd == pytest.approx(expected_midpoint.jd)


# Every test in this class runs in a temporary directory.
@pytest.mark.usefixtures("change_to_tmp_dir")
class TestTessPhotometrySetup:
    def test_creation_invalid_input_raises_error(self):
        with pytest.raises(
            ValueError, match="Must provide either TIC ID or TOI object"
        ):
            tess_photometry_setup()

    @pytest.mark.remote_data
    @pytest.mark.parametrize("creation_method", ["tic_id", "toi_object"])
    def test_creation(self, tess_tic_expected_values, creation_method):
        # Check that we can create the necessary files for TESS photometry
        # from a TIC ID.
        tic_id = tess_tic_expected_values["tic_id"]
        try:
            if creation_method == "tic_id":
                tess_photometry_setup(tic_id=tic_id)
            else:
                toi_info = TOI.from_tic_id(tic_id)
                tess_photometry_setup(TOI_object=toi_info)
        except SERVER_DOWN_ERRORS as e:
            pytest.xfail(f"TESS/GAIA server down or misbehaving: {e}")

        p_info = Path(f"TIC-{tic_id}-info.json")
        assert p_info.exists()

        p_source_list = Path(f"TIC-{tic_id}-source-list-input.ecsv")
        assert p_source_list.exists()

    @pytest.mark.remote_data
    def test_creation_with_overwrite(self, tess_tic_expected_values):
        # Check to see that an error is raised if the files already exist
        # and the overwrite flag is not set.
        tic_id = tess_tic_expected_values["tic_id"]
        try:
            tess_photometry_setup(tic_id=tic_id)
        except SERVER_DOWN_ERRORS as e:
            pytest.xfail(f"TESS/GAIA server down or misbehaving: {e}")

        # The first call succeeded, so the server is up and the remaining
        # calls below should reach the FileExistsError checks.
        # Try re-running with both files present, where we hit the error from
        # the source list file first
        with pytest.raises(FileExistsError):
            tess_photometry_setup(tic_id=tic_id)

        # Remove the source list table and try again, this time hitting the
        # error from the info file
        Path(f"TIC-{tic_id}-source-list-input.ecsv").unlink()
        with pytest.raises(FileExistsError):
            tess_photometry_setup(tic_id=tic_id)
