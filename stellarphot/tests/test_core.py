import warnings
from pathlib import Path

import numpy as np
import pytest
import requests
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import ascii, fits
from astropy.nddata import CCDData
from astropy.table import Column, MaskedColumn, Table, vstack
from astropy.time import Time, TimeDelta
from astropy.utils.data import get_pkg_data_filename, get_pkg_data_path
from astropy.utils.exceptions import AstropyUserWarning
from astropy.utils.masked import Masked
from astropy.wcs import WCS
from astropy.wcs.wcs import FITSFixedWarning

from stellarphot.core import (
    BaseEnhancedTable,
    CatalogData,
    PhotometryData,
    SourceListData,
    coords_in_frame,
)
from stellarphot.settings import Camera, Observatory, PassbandMap
from stellarphot.settings.models import (
    PHOTOMETRY_SETTINGS_FORMAT_VERSION,
    PhotometrySettingsWarning,
)

# Create several test descriptions for use in base_enhanced_table tests.
test_descript = {
    "id": None,
    "ra": u.deg,
    "dec": u.deg,
    "sky_per_pix_avg": u.adu,
    "sky_per_pix_med": u.adu,
    "sky_per_pix_std": u.adu,
    "fwhm_x": u.pix,
    "fwhm_y": u.pix,
    "width": u.pix,
}

# Define a realistic table of astronomical data containing one row
data = np.array(
    [
        [
            1,
            78.17278712191920,
            22.505771480719400,
            31.798216414544900,
            31.658750534057600,
            9.294325523269860,
            13.02511260943810,
            13.02511260943810,
            13.02511260943810,
        ]
    ]
)
colnames = [
    "id",
    "ra",
    "dec",
    "sky_per_pix_avg",
    "sky_per_pix_med",
    "sky_per_pix_std",
    "fwhm_x",
    "fwhm_y",
    "width",
]
coltypes = [
    "int",
    "float",
    "float",
    "float",
    "float",
    "float",
    "float",
    "float",
    "float",
]
colunits = [None, u.deg, u.deg, u.adu, u.adu, u.adu, u.pix, u.pix, u.pix]
testdata = Table(data, names=colnames, dtype=coltypes, units=colunits)


# Define some configuration information assuming Feder telescope
@pytest.fixture
def feder_cg_16m():
    return Camera(
        data_unit=u.adu,
        gain=1.5 * u.electron / u.adu,
        name="Andor Aspen CG16M",
        read_noise=10.0 * u.electron,
        dark_current=0.01 * u.electron / u.second,
        pixel_scale=0.563 * u.arcsec / u.pix,
        max_data_value=50000 * u.adu,
    )


@pytest.fixture
def feder_passbands():
    return PassbandMap(
        name="Feder Passbands",
        your_filter_names_to_aavso={
            "up": "SU",
            "gp": "SG",
            "rp": "SR",
            "zp": "SZ",
            "ip": "SI",
        },
    )


@pytest.fixture
def feder_obs():
    return Observatory(
        name="Feder Observatory",
        latitude=46.86678,
        longitude=-96.45328,
        elevation="311 m",
    )


def test_base_enhanced_table_blank():
    # This should just return a blank BaseEnhancedTable
    test_base = BaseEnhancedTable()
    assert isinstance(test_base, BaseEnhancedTable)
    assert len(test_base) == 0


def test_base_enhanced_table_from_existing_table():
    # Should create a populated dataset properly and display the astropy data
    test_base2 = BaseEnhancedTable(table_description=test_descript, input_data=testdata)
    assert len(test_base2["ra"]) == 1
    assert len(test_base2["dec"]) == 1


def test_base_enhanced_table_clean():
    # Check that the clean method exists
    test_base = BaseEnhancedTable(table_description=test_descript, input_data=testdata)
    # Add a row so that we can clean something
    test_base_two = test_base.copy()
    test_base_two.add_row(test_base[0])
    test_base_two["ra"][1] = -test_base_two["ra"][1]
    test_cleaned = test_base_two.clean(ra=">0.0")
    assert len(test_cleaned) == 1
    assert test_cleaned == test_base


def a_table(masked=False):
    test_table = Table([(1, 2, 3), (1, -1, -2)], names=("a", "b"), masked=masked)
    test_table = BaseEnhancedTable(
        table_description={"a": None, "b": None}, input_data=test_table
    )
    return test_table


def test_bet_clean_criteria_none_removed():
    """
    If all rows satisfy the criteria, none should be removed.
    """
    inp = a_table()
    criteria = {"a": ">0"}
    out = inp.clean(**criteria)
    assert len(out) == len(inp)
    assert (out == inp).all()


@pytest.mark.parametrize(
    "condition,input_row", [(">0", 0), ("=1", 0), (">=1", 0), ("<-1", 2), ("=-1", 1)]
)
def test_bet_clean_criteria_some_removed(condition, input_row):
    """
    Try a few filters which leave only one row and make sure that row is
    returned.
    """
    inp = a_table()
    criteria = {"b": condition}
    out = inp.clean(**criteria)
    assert len(out) == 1
    assert (out[0] == inp[input_row]).all()


@pytest.mark.parametrize(
    "criteria,error_msg",
    [({"a": "5"}, "not understood"), ({"a": "<foo"}, "could not convert string")],
)
def test_clean_bad_criteria(criteria, error_msg):
    """
    Make sure the appropriate error is raised when bad criteria are used.
    """
    inp = a_table(masked=False)

    with pytest.raises(ValueError, match=error_msg):
        inp.clean(**criteria)


@pytest.mark.parametrize("clean_masked", [False, True])
def test_clean_masked_handled_correctly(clean_masked):
    inp = a_table(masked=True)
    # Mask negative values
    inp["b"].mask = inp["b"] < 0
    out = inp.clean(remove_rows_with_mask=clean_masked)
    if clean_masked:
        assert len(out) == 1
        assert (np.array(out[0]) == np.array(inp[0])).all()
    else:
        assert len(out) == len(inp)
        assert (out == inp).all()


def test_clean_masked_and_criteria():
    """
    Check whether removing masked rows and using a criteria work
    together.
    """
    inp = a_table(masked=True)
    # Mask the first row.
    inp["b"].mask = inp["b"] > 0

    inp_copy = inp.copy()
    # This should remove the third row.
    criteria = {"a": "<=2"}

    out = inp.clean(remove_rows_with_mask=True, **criteria)

    # Is only one row left?
    assert len(out) == 1

    # Is the row that is left the same as the second row of the input?
    assert (np.array(out[0]) == np.array(inp[1])).all()

    # Is the input table unchanged?
    assert (inp == inp_copy).all()


def test_clean_criteria_none_removed():
    """
    If all rows satisfy the criteria, none should be removed.
    """
    inp = a_table()
    criteria = {"a": ">0"}
    out = inp.clean(**criteria)
    assert len(out) == len(inp)
    assert (out == inp).all()


def test_base_enhanced_table_missing_column():
    # Should raise exception because the RA data is missing from input data
    testdata_nora = testdata.copy()
    testdata_nora.remove_column("ra")
    with pytest.raises(ValueError):
        _ = BaseEnhancedTable(table_description=test_descript, input_data=testdata_nora)


def test_base_enhanced_table_missing_badunits():
    # This will fail due to RA being in units of hours
    bad_ra_descript = test_descript.copy()
    bad_ra_descript[1, 2] = u.hr

    with pytest.raises(ValueError):
        _ = BaseEnhancedTable(table_description=bad_ra_descript, input_data=testdata)


def test_base_enhanced_table_recursive():
    # Should create a populated dataset properly and display the astropy data
    test_base2 = BaseEnhancedTable(table_description=test_descript, input_data=testdata)
    assert len(test_base2["ra"]) == 1
    assert len(test_base2["dec"]) == 1

    # Attempt recursive call
    with pytest.raises(TypeError):
        _ = BaseEnhancedTable(table_description=test_descript, input_data=test_base2)


def test_base_enhanced_table_no_desription():
    # A missing description should raise a TypeError
    with pytest.raises(TypeError, match="You must provide a dict as table_description"):
        BaseEnhancedTable(input_data=testdata)


def test_base_enhanced_table_no_data():
    # A missing description should raise a TypeError
    with pytest.raises(TypeError, match="You must provide an astropy Table"):
        BaseEnhancedTable(table_description=test_descript)


# Define a realistic table of photometry data (a bit corrupted)
photdata = np.array(
    [
        [
            1,
            2049.145245206124,
            2054.0849947477964,
            109070.60831212997,
            154443.9371254444,  # has wrong units
            78.17278712191924,
            22.505771480719375,
            31.798216414544864,  # has wrong units
            31.658750534057617,  # has wrong units
            9.294325523269857,  # has wrong units
            13.02511260943813,  # has wrong units
            13.02511260943813,  # has wrong units
            13.02511260943813,  # has wrong units
            29.0,
            2642.079421669016,
            44.0,
            59.0,
            4853.760649796231,
            120.0,
            "2022-11-27T06:26:29.620",  # created as a string, not a Time object
            59909,
            25057.195077483062,
            2459910.7754060575,
            -6.239606167785804,
            1.115,
            "ip",
            "TIC_467615239.01-S001-R001-C001-ip.fit",
            1,
            0.02320185643388203,
            803.1970935659333,
            535.4647290439556,  # has wrong units
            46.795229859903905,  # has wrong units -- maybe??
        ]
    ]
)
photcolnames = [
    "id",
    "xcenter",
    "ycenter",
    "aperture_sum",
    "annulus_sum",
    "ra",
    "dec",
    "sky_per_pix_avg",
    "sky_per_pix_med",
    "sky_per_pix_std",
    "fwhm_x",
    "fwhm_y",
    "width",
    "aperture",
    "aperture_area",
    "annulus_inner",
    "annulus_outer",
    "annulus_area",
    "exposure",
    "date-obs",
    "night",
    "aperture_net_cnts",
    "bjd",
    "mag_inst",
    "airmass",
    "passband",
    "file",
    "star_id",
    "mag_error",
    "noise_electrons",
    "noise_cnts",
    "snr",
]
photcoltypes = [
    "int",
    "float",
    "float",
    "float",
    "float",
    "float",
    "float",
    "float",
    "float",
    "float",
    "float",
    "float",
    "float",
    "float",
    "float",
    "float",
    "float",
    "float",
    "float",
    "str",
    "int",
    "float",
    "float",
    "float",
    "float",
    "str",
    "str",
    "int",
    "float",
    "float",
    "float",
    "float",
]
photcolunits = [
    None,
    u.pix,
    u.pix,
    u.adu,
    None,
    u.deg,
    u.deg,
    u.adu,
    u.adu,
    u.adu,
    None,
    None,
    None,
    u.pix,
    u.pix,
    u.pix,
    u.pix,
    u.pix,
    u.s,
    None,
    None,
    u.adu,
    None,
    None,
    None,
    None,
    None,
    None,
    None,
    u.electron,
    None,
    u.adu,
]

# Define initial bad table
testphot_data = Table(
    photdata, names=photcolnames, dtype=photcoltypes, units=photcolunits
)

# Convert times to correct time format but leave bad units
testphot_goodTime = testphot_data.copy()
# The way this was originally written used Column(Time, ...) which
# led to a column of generic objects rather that Time objects. This
# prevented Table from being able to write the table to a file because it
# couldn't figure out how to write the column.
testphot_goodTime["date-obs"] = Time(
    testphot_goodTime["date-obs"], format="isot", scale="utc"
)

# Fix all the units for PhotometryData
phot_descript = {
    "star_id": None,
    "ra": u.deg,
    "dec": u.deg,
    "xcenter": u.pix,
    "ycenter": u.pix,
    "fwhm_x": u.pix,
    "fwhm_y": u.pix,
    "width": u.pix,
    "aperture": u.pix,
    "annulus_inner": u.pix,
    "annulus_outer": u.pix,
    "aperture_sum": None,
    "annulus_sum": None,
    "sky_per_pix_avg": None,
    "sky_per_pix_med": None,
    "sky_per_pix_std": None,
    "aperture_net_cnts": None,
    "noise_cnts": None,
    "noise_electrons": u.electron,
    "exposure": u.second,
    "date-obs": None,
    "airmass": None,
    "passband": None,
    "file": None,
}
testphot_goodUnits = testphot_goodTime.copy()
for this_col, this_unit in phot_descript.items():
    testphot_goodUnits[this_col].unit = this_unit

# Fix the units for the counts-related columns
counts_columns = ["aperture_sum", "annulus_sum", "aperture_net_cnts", "noise_cnts"]
counts_per_pixel_sqr_columns = ["sky_per_pix_avg", "sky_per_pix_med", "sky_per_pix_std"]
for this_col in counts_columns:
    testphot_goodUnits[this_col].unit = u.adu
for this_col in counts_per_pixel_sqr_columns:
    testphot_goodUnits[this_col].unit = u.adu * u.pixel**-1

# Remove calculated columns from the test data to produce clean data
computed_columns = ["bjd", "night"]
testphot_clean = testphot_goodUnits.copy()
for this_col in computed_columns:
    del testphot_clean[this_col]


def test_photometry_blank():
    # This should just return a blank PhotometryData
    test_base = PhotometryData()
    assert isinstance(test_base, PhotometryData)
    assert len(test_base) == 0
    assert test_base.camera is None
    assert test_base.observatory is None


def test_photometry_with_colname_map(feder_cg_16m, feder_passbands, feder_obs):
    # Rename one of the columns in the test data to something else
    # and provide a colname_map that should fix it.
    # Regression test for #469
    this_phot_data = testphot_clean.copy()
    this_phot_data.rename_column("aperture_net_cnts", "bad_column")
    colname_map = {"bad_column": "aperture_net_cnts"}
    pd = PhotometryData(
        input_data=this_phot_data,
        colname_map=colname_map,
        observatory=feder_obs,
        camera=feder_cg_16m,
        passband_map=feder_passbands,
    )
    assert "bad_column" not in pd.columns


@pytest.mark.parametrize("bjd_coordinates", [None, "custom"])
def test_photometry_data(feder_cg_16m, feder_passbands, feder_obs, bjd_coordinates):
    # Create photometry data instance
    custom_coord = SkyCoord(30.0, "22:30:20.77733059", unit="degree")

    phot_data = PhotometryData(
        observatory=feder_obs,
        camera=feder_cg_16m,
        passband_map=feder_passbands,
        input_data=testphot_clean,
    )

    # Check some aspects of that data are sound
    assert phot_data.camera.gain == 1.5 * u.electron / u.adu
    assert phot_data.camera.read_noise == 10.0 * u.electron
    assert phot_data.camera.dark_current == 0.01 * u.electron / u.second
    assert phot_data.camera.pixel_scale == 0.563 * u.arcsec / u.pix
    np.testing.assert_almost_equal(
        phot_data.observatory.earth_location.lat.value, 46.86678
    )
    assert phot_data.observatory.earth_location.lat.unit == u.deg
    np.testing.assert_almost_equal(
        phot_data.observatory.earth_location.lon.value, -96.45328
    )
    assert phot_data.observatory.earth_location.lon.unit == u.deg
    assert round(phot_data.observatory.earth_location.height.value) == 311
    assert phot_data.observatory.earth_location.height.unit == u.m
    assert phot_data["night"][0] == 59909

    if bjd_coordinates is None:
        # BJD calculation is done based on the locations of individual stars
        phot_data.add_bjd_col()
        # Checking the BJD computation against Ohio State online calculator for
        # UTC 2022 11 27 06 27 29.620
        # Latitude 46.86678
        # Longitude -96.45328
        # Elevation 311
        # RA 78.17278712191924
        # Dec 22 30 20.77733059
        # which returned 2459910.775405664 (Uses custom IDL, astropy is SOFA checked).
        # Demand a difference of less than 1/20 of a second.
        assert abs(phot_data["bjd"][0].value - 2459910.775405664) * 86400 < 0.05
    else:
        # Do the BJD calculation based on the provided coordinates, same for
        # all strs in the image.
        phot_data.add_bjd_col(bjd_coordinates=custom_coord)
        # Checking the BJD computation against Ohio State online calculator for
        # UTC 2022 11 27 06 27 29.620
        # Latitude 46.86678
        # Longitude -96.45328
        # Elevation 311
        # RA 30
        # Dec 22 30 20.77733059
        # which returned 2459910.774772048 (Uses custom IDL, astropy is SOFA checked).
        # Demand a difference of less than 1/20 of a second.
        assert abs(phot_data["bjd"][0].value - 2459910.774772048) * 86400 < 0.05


def test_add_bjd_col_with_missing_coordinates(feder_cg_16m, feder_passbands, feder_obs):
    # Regression test for #600. A single row with missing RA/Dec should not
    # wipe out the BJD for every row in the table -- only the row that is
    # missing coordinates should end up without a BJD.
    data = vstack([testphot_clean, testphot_clean, testphot_clean])
    data["ra"][1] = np.nan
    data["dec"][1] = np.nan

    phot_data = PhotometryData(
        observatory=feder_obs,
        camera=feder_cg_16m,
        passband_map=feder_passbands,
        input_data=data,
    )

    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        phot_data.add_bjd_col()

    bjd = phot_data["bjd"]

    # The row with missing coordinates should have no BJD. An astropy Time
    # cannot hold a NaN, so the missing entry is masked instead.
    assert bjd.mask[1]

    # ...while the rows with valid coordinates should have the correct BJD.
    # The reference value is the same one used in test_photometry_data above.
    for row in (0, 2):
        assert not bjd.mask[row]
        assert abs(bjd[row].value - 2459910.775405664) * 86400 < 0.05

    # Exactly one warning about the skipped row should have been issued.
    bjd_warnings = [
        warning
        for warning in recorded
        if issubclass(warning.category, AstropyUserWarning)
        and "BJD could not be computed" in str(warning.message)
    ]
    assert len(bjd_warnings) == 1, "Expected a warning about rows with missing RA/Dec"


def test_photometry_data_short_filter_name(feder_cg_16m, feder_obs):
    # Regression test for #279.
    # If the final passband name in the passband_map is longer than the
    # longest passband name in the input data, the updated passband was
    # truncated. That should not happen.

    data = testphot_clean.copy()
    # Delete the original passband column, just in case it is longer than
    # the new passband name.
    del data["passband"]

    # Make a new 1-character column for passband
    data["passband"] = "i"

    phot_data = PhotometryData(
        observatory=feder_obs,
        camera=feder_cg_16m,
        passband_map=PassbandMap(
            name="Test map", your_filter_names_to_aavso={"i": "SI"}
        ),
        input_data=data,
    )

    # Make sure the passband name is not truncated.
    assert phot_data["passband"][0] == "SI"


def test_photometry_data_filter_name_map_preserves_original_names(
    feder_cg_16m, feder_obs
):
    # If a passband is not in the passband map it should be preserved.

    data = testphot_clean.copy()
    # Delete the original passband column
    del data["passband"]

    # Make a new 1-character column for passband
    data["passband"] = "i"

    # Add a second (identical) row
    data.add_row(data[0])

    # Change the first entry to a value not in the passband map
    data["passband"][0] = "Q"

    phot_data = PhotometryData(
        observatory=feder_obs,
        camera=feder_cg_16m,
        passband_map=PassbandMap(
            name="Test map", your_filter_names_to_aavso={"i": "SI"}
        ),
        input_data=data,
    )

    # Make sure the passband names are correct
    assert phot_data["passband"][0] == "Q"
    assert phot_data["passband"][1] == "SI"


def test_photometry_roundtrip_ecsv(tmp_path, feder_cg_16m, feder_passbands, feder_obs):
    # Check that we can save the test data to ECSV and restore it
    file_path = tmp_path / "test_photometry.ecsv"
    phot_data = PhotometryData(
        observatory=feder_obs,
        camera=feder_cg_16m,
        passband_map=feder_passbands,
        input_data=testphot_clean,
    )
    phot_data.write(file_path)
    phot_data2 = PhotometryData.read(file_path)
    # Check a couple of the columns that are not standard types
    assert phot_data["date-obs"] == phot_data2["date-obs"]
    assert phot_data["ra"] == phot_data2["ra"]


def test_photometry_read_with_too_new_settings_in_meta(
    tmp_path, feder_cg_16m, feder_passbands, feder_obs
):
    # A photometry file whose metadata embeds settings written by a newer
    # stellarphot must still open; the too-new settings are left in the
    # metadata as a plain dictionary rather than failing the whole read.
    file_path = tmp_path / "test_photometry.ecsv"
    phot_data = PhotometryData(
        observatory=feder_obs,
        camera=feder_cg_16m,
        passband_map=feder_passbands,
        input_data=testphot_clean,
    )
    too_new = {
        "_model_name": "PhotometrySettings",
        "settings_version": PHOTOMETRY_SETTINGS_FORMAT_VERSION + 1,
    }
    phot_data.meta["photometry_settings"] = dict(too_new)
    phot_data.write(file_path)

    with pytest.warns(PhotometrySettingsWarning, match="newer version"):
        phot_data2 = PhotometryData.read(file_path)
    assert phot_data2.meta["photometry_settings"] == too_new
    assert phot_data2["ra"] == phot_data["ra"]


# Different in each row, so that a mix-up of the rows changes the BJDs.
BJD_EXPOSURES = 90 + 10 * np.arange(16)


@pytest.fixture
def bjd_photometry():
    """Photometry with a different exposure in each row, and the BJDs it should have."""
    phot_data = PhotometryData.read(
        get_pkg_data_filename("data/test_photometry_data.ecsv")
    )
    # The exposures in the file are all 90 s.
    phot_data.add_bjd_col()
    expected = phot_data["bjd"].jd + (BJD_EXPOSURES - 90) / 2 / 86400
    del phot_data["bjd"]
    phot_data["exposure"] = BJD_EXPOSURES * u.second
    return phot_data, expected


@pytest.mark.parametrize(
    "exposure",
    [
        BJD_EXPOSURES * u.s,
        BJD_EXPOSURES / 60 * u.min,
        TimeDelta(BJD_EXPOSURES * u.s),
        Column(BJD_EXPOSURES),
        Column(BJD_EXPOSURES.astype(float)),
        MaskedColumn(BJD_EXPOSURES),
        MaskedColumn(BJD_EXPOSURES / 60, unit=u.min),
        Masked(BJD_EXPOSURES * u.s),
    ],
    ids=[
        "seconds",
        "minutes",
        "time difference",
        "no unit, integer",
        "no unit",
        "no unit, masked column",
        "minutes, masked column",
        "seconds, masked quantity",
    ],
)
def test_add_bjd_col_exposure_units(bjd_photometry, exposure):
    # An exposure without a unit is in seconds. It used to be taken as days.
    phot_data, expected = bjd_photometry
    phot_data["exposure"] = exposure
    before = phot_data["exposure"].copy()

    phot_data.add_bjd_col()

    np.testing.assert_allclose(phot_data["bjd"].jd, expected, rtol=0, atol=1e-9)
    after = phot_data["exposure"]
    assert np.all(after == before)
    assert getattr(after, "unit", None) == getattr(before, "unit", None)


def test_add_bjd_col_from_csv(tmp_path, bjd_photometry):
    # A CSV file has no units.
    phot_data, expected = bjd_photometry
    phot_data.write(tmp_path / "photometry.csv")
    from_csv = PhotometryData.read(tmp_path / "photometry.csv")

    from_csv.add_bjd_col(observatory=phot_data.observatory)

    np.testing.assert_allclose(from_csv["bjd"].jd, expected, rtol=0, atol=1e-9)


def _check_only_bjd_missing(phot_data, expected, missing, **kwargs):
    with pytest.warns(AstropyUserWarning, match="for 1 of 16 rows") as warned:
        phot_data.add_bjd_col(**kwargs)

    assert len(warned) == 1
    bjd = phot_data["bjd"]
    np.testing.assert_array_equal(bjd.mask, missing)
    np.testing.assert_allclose(
        bjd[~missing].unmasked.jd, expected[~missing], rtol=0, atol=1e-9
    )


@pytest.mark.parametrize("has_unit", [True, False])
@pytest.mark.parametrize("how", ["masked", "nan"])
@pytest.mark.parametrize("name", ["exposure", "ra", "dec"])
def test_add_bjd_col_one_missing_value(bjd_photometry, name, how, has_unit):
    # One missing value must not change the BJD of any other row. Astropy takes a
    # whole column of seconds as days if one of its values is masked.
    phot_data, expected = bjd_photometry
    missing = np.arange(len(phot_data)) == 3
    values = phot_data[name].value.copy()
    values[missing] = np.nan if how == "nan" else 0
    column = MaskedColumn(values, mask=missing) if how == "masked" else Column(values)
    if has_unit:
        column.unit = phot_data[name].unit
    phot_data[name] = column

    _check_only_bjd_missing(phot_data, expected, missing)

    # The input is unchanged, even the value under the mask.
    after = getattr(phot_data[name], "unmasked", phot_data[name])
    np.testing.assert_array_equal(np.asarray(after), values)


def test_add_bjd_col_one_coordinate_with_missing_values(bjd_photometry):
    # The RA and Dec of the rows are not used, so only the exposure matters.
    phot_data, _ = bjd_photometry
    target = phot_data.coord[0]
    phot_data.add_bjd_col(bjd_coordinates=target)
    expected = phot_data["bjd"].jd
    missing = np.arange(len(phot_data)) == 3
    phot_data["exposure"][3] = np.nan
    phot_data["ra"][0] = np.nan

    _check_only_bjd_missing(phot_data, expected, missing, bjd_coordinates=target)


@pytest.mark.parametrize("how", ["masked", "nan"])
def test_add_bjd_col_one_missing_coordinate(bjd_photometry, how):
    # Without the one coordinate for the whole table, no row can have a BJD.
    phot_data, _ = bjd_photometry
    ra = Masked(10 * u.deg, mask=True) if how == "masked" else np.nan * u.deg

    with pytest.warns(AstropyUserWarning, match="for 16 of 16 rows"):
        phot_data.add_bjd_col(bjd_coordinates=SkyCoord(ra, 20 * u.deg))

    assert phot_data["bjd"].mask.all()


@pytest.mark.parametrize("frame", ["icrs", "fk5"])
@pytest.mark.parametrize("name", ["exposure", "masked ra", "nan dec"])
def test_add_bjd_col_coordinate_for_each_row(bjd_photometry, name, frame):
    phot_data, expected = bjd_photometry
    missing = np.arange(len(phot_data)) == 3
    ra, dec = phot_data["ra"].copy(), phot_data["dec"].copy()
    if name == "exposure":
        phot_data["exposure"][missing] = np.nan
    elif name == "masked ra":
        ra = Masked(ra, mask=missing)
    else:
        dec[missing] = np.nan
    coordinates = SkyCoord(ra, dec).transform_to(frame)

    _check_only_bjd_missing(phot_data, expected, missing, bjd_coordinates=coordinates)


def test_photometry_slicing(feder_cg_16m, feder_passbands, feder_obs):
    # Create photometry data instance
    phot_data = PhotometryData(
        observatory=feder_obs,
        camera=feder_cg_16m,
        passband_map=feder_passbands,
        input_data=testphot_clean,
    )

    # Test slicing works as expected, leaving attributes intact
    two_cols = phot_data[["ra", "dec"]]
    assert two_cols.camera.gain == 1.5 * u.electron / u.adu
    assert two_cols.camera.read_noise == 10.0 * u.electron
    assert two_cols.camera.dark_current == 0.01 * u.electron / u.second
    assert two_cols.camera.pixel_scale == 0.563 * u.arcsec / u.pix
    np.testing.assert_almost_equal(
        two_cols.observatory.earth_location.lat.value, 46.86678
    )
    assert two_cols.observatory.earth_location.lat.unit == u.deg
    np.testing.assert_almost_equal(
        two_cols.observatory.earth_location.lon.value, -96.45328
    )
    assert two_cols.observatory.earth_location.lon.unit == u.deg
    assert round(two_cols.observatory.earth_location.height.value) == 311
    assert two_cols.observatory.earth_location.height.unit == u.m


def test_photometry_recursive(feder_cg_16m, feder_passbands, feder_obs):
    # Create photometry data instance
    phot_data = PhotometryData(
        observatory=feder_obs,
        camera=feder_cg_16m,
        passband_map=feder_passbands,
        input_data=testphot_clean,
    )

    # Attempt recursive call
    with pytest.raises(TypeError):
        phot_data = PhotometryData(
            observatory=feder_obs,
            camera=feder_cg_16m,
            passband_map=feder_passbands,
            input_data=phot_data,
        )


def test_photometry_badtime(feder_cg_16m, feder_passbands, feder_obs):
    with pytest.raises(ValueError):
        _ = PhotometryData(
            observatory=feder_obs,
            camera=feder_cg_16m,
            passband_map=feder_passbands,
            input_data=testphot_data,
        )


def test_photometry_inconsistent_count_units(feder_cg_16m, feder_passbands, feder_obs):
    with pytest.raises(ValueError):
        _ = PhotometryData(
            observatory=feder_obs,
            camera=feder_cg_16m,
            passband_map=feder_passbands,
            input_data=testphot_goodTime,
        )


def test_photometry_inconsistent_computed_col_exists(
    feder_cg_16m, feder_passbands, feder_obs
):
    with pytest.raises(ValueError):
        phot_data = PhotometryData(
            observatory=feder_obs,
            camera=feder_cg_16m,
            passband_map=feder_passbands,
            input_data=testphot_goodUnits,
        )

    phot_data = PhotometryData(
        observatory=feder_obs,
        camera=feder_cg_16m,
        passband_map=feder_passbands,
        input_data=testphot_goodUnits,
        retain_user_computed=True,
    )
    # This keeps a bad user column for 'snr' which has bogus units, so check the units
    # cause a crash in the math.
    with pytest.raises(u.core.UnitConversionError):
        assert np.abs(phot_data["snr"][0] - 46.795229859903905) < 1e-6
    assert np.abs(phot_data["snr"][0].value - 46.795229859903905) < 1e-6


def test_photometry_data_properties(feder_cg_16m, feder_obs):
    pd = PhotometryData(
        testphot_goodUnits.copy(), observatory=feder_obs, camera=feder_cg_16m
    )
    # Check everything except the coordinates and instrumental mag error
    for prop in ["bjd", "mag_inst", "passband"]:
        assert getattr(pd, prop) == pd[prop]

    # Check the coordinates
    assert pd.coord.ra == pd["ra"]
    assert pd.coord.dec == pd["dec"]

    # Check the instrumental mag error
    assert pd.mag_inst_error == pd["mag_error"]

    # The bjd property should be generated if there is not a "bjd" column.
    old_bjd = pd["bjd"].copy()
    del pd["bjd"]
    assert pd.bjd.value == pytest.approx(old_bjd)


# Load test catalog
test_cat = ascii.read(
    get_pkg_data_filename("data/test_vsx_table.ecsv"), format="ecsv", fast_reader=False
)


def test_catalog_missing_col():
    # Fails with ValueError due to not having 'ra' column
    with pytest.raises(ValueError):
        _ = CatalogData(
            input_data=test_cat, catalog_name="VSX", catalog_source="Vizier"
        )


def test_catalog_colname_map():
    # Map column names
    vsx_colname_map = {
        "Name": "id",
        "RAJ2000": "ra",
        "DEJ2000": "dec",
        "max": "mag",
        "n_max": "passband",
    }
    catalog_dat = CatalogData(
        input_data=test_cat,
        catalog_name="VSX",
        catalog_source="Vizier",
        colname_map=vsx_colname_map,
        no_catalog_error=True,
    )

    assert catalog_dat["id"][0] == "ASASSN-V J000052.03+002216.6"
    assert np.abs(catalog_dat["mag"][0].value - 12.660) < 2e-7
    assert catalog_dat["passband"][0] == "g"
    assert catalog_dat.catalog_name == "VSX"
    assert catalog_dat.catalog_source == "Vizier"
    catalog_dat.add_row(catalog_dat[0])
    catalog_dat.add_row(catalog_dat[0])
    catalog_dat.add_row(catalog_dat[0])
    catalog_slice = catalog_dat[0:2]
    assert catalog_slice.catalog_name == "VSX"
    assert catalog_slice.catalog_source == "Vizier"


def test_catalog_no_catalog_error_without_colname_map():
    # Regression test: no_catalog_error should fill in a NaN mag_error
    # column even when the input table already uses the standard
    # column names and no colname_map is provided.
    standard_cat = Table(
        data=[
            ["ASASSN-V J000052.03+002216.6"],
            [0.21675],
            [0.37127],
            [12.660],
            ["g"],
        ],
        names=["id", "ra", "dec", "mag", "passband"],
    )
    standard_cat["ra"].unit = u.deg
    standard_cat["dec"].unit = u.deg

    catalog_dat = CatalogData(
        input_data=standard_cat,
        catalog_name="VSX",
        catalog_source="Vizier",
        colname_map=None,
        no_catalog_error=True,
    )

    assert np.all(np.isnan(catalog_dat["mag_error"]))


def test_catalog_bandpassmap():
    # Map column and bandpass names
    vsx_colname_map = {
        "Name": "id",
        "RAJ2000": "ra",
        "DEJ2000": "dec",
        "max": "mag",
        "n_max": "passband",
    }
    passband_map = {"g": "SG", "r": "SR"}
    catalog_dat = CatalogData(
        input_data=test_cat,
        catalog_name="VSX",
        catalog_source="Vizier",
        colname_map=vsx_colname_map,
        passband_map=passband_map,
        no_catalog_error=True,
    )

    assert catalog_dat["passband"][0] == "SG"
    assert catalog_dat.catalog_name == "VSX"
    assert catalog_dat.catalog_source == "Vizier"

    # Also test that we can read the bandpass map
    assert catalog_dat.passband_map["g"] == "SG"


def test_catalog_recursive():
    # Construct good objects
    vsx_colname_map = {
        "Name": "id",
        "RAJ2000": "ra",
        "DEJ2000": "dec",
        "max": "mag",
        "n_max": "passband",
    }
    catalog_dat = CatalogData(
        input_data=test_cat,
        catalog_name="VSX",
        catalog_source="Vizier",
        colname_map=vsx_colname_map,
        no_catalog_error=True,
    )

    # Attempt recursive call
    with pytest.raises(TypeError):
        _ = CatalogData(
            input_data=catalog_dat,
            catalog_name="VSX",
            catalog_source="Vizier",
            colname_map=vsx_colname_map,
        )


def test_tidy_vizier_catalog():
    # Test just the part of the code that converts the table returned by Vizier
    # into a table that can be used by CatalogData.
    apass_input = Table.read(get_pkg_data_filename("data/test_apass_subset.ecsv"))

    result = CatalogData._tidy_vizier_catalog(
        apass_input,
        r"^([a-zA-Z]+|[a-zA-Z]+-[a-zA-Z]+)_?mag$",
        r"^([a-zA-Z]+-[a-zA-Z]+)$",
    )
    assert len(result) == 6

    # Check some column names
    assert "passband" in result.colnames
    assert "mag" in result.colnames
    assert "mag_error" in result.colnames

    # Spot check a couple of values
    one_star = 16572870
    one_Vmag = 13.399
    one_Vmag_error = 0.075

    just_one = result[(result["recno"] == one_star) & (result["passband"] == "V")]
    assert np.abs(just_one["mag"][0] - one_Vmag) < 1e-6
    assert np.abs(just_one["mag_error"][0] - one_Vmag_error) < 1e-6


def test_tidy_vizier_catalog_several_mags():
    # Test table conversion when there are several magnitude columns.
    apass_input = Table.read(get_pkg_data_filename("data/test_apass_subset.ecsv"))

    # Make sure the columns we expect in the test data exists before proceeding
    assert "Vmag" in apass_input.colnames
    assert "i_mag" in apass_input.colnames
    assert "B-V" in apass_input.colnames

    # Add a B magnitude column, and an r-i color. The values are nonsense.
    apass_input["Bmag"] = apass_input["Vmag"]
    apass_input["r-i"] = apass_input["B-V"]

    result = CatalogData._tidy_vizier_catalog(
        apass_input,
        r"^([a-zA-Z]+|[a-zA-Z]+-[a-zA-Z]+)_?mag$",
        r"^([a-zA-Z]+-[a-zA-Z]+)$",
    )

    assert set(result["passband"]) == {"V", "B", "i", "r-i", "B-V"}


def test_catalog_to_passband_columns():
    # Test that the passband columns are correctly identified
    # even if the passband names are not in the passband map.
    apass_input = Table.read(get_pkg_data_filename("data/test_apass_subset.ecsv"))

    input_data = CatalogData._tidy_vizier_catalog(
        apass_input,
        r"^([a-zA-Z]+|[a-zA-Z]+-[a-zA-Z]+)_?mag$",
        r"^([a-zA-Z]+-[a-zA-Z]+)$",
    )
    print(input_data.colnames)
    input_data["RAJ2000"].unit = u.deg
    input_data["DEJ2000"].unit = u.deg
    cat = CatalogData(
        input_data=input_data,
        colname_map=dict(recno="id", RAJ2000="ra", DEJ2000="dec"),
        catalog_name="APASS",
        catalog_source="Vizier",
        passband_map=dict(g="SG", r="SR", i="SI"),
    )

    # Check that calling with a bad filter name raises an error
    with pytest.raises(ValueError, match="not found in catalog"):
        cat.passband_columns(["not a filter"])

    # These are the only passbands in the input test data
    passbands = ["V", "SI"]
    new_cat = cat.passband_columns(passbands=passbands)

    # Check the column names
    for pb in passbands:
        assert f"mag_{pb}" in new_cat.colnames
        assert f"mag_error_{pb}" in new_cat.colnames

    # Check the data
    assert set(new_cat["mag_V"]) == set(apass_input["Vmag"])
    assert set(new_cat["mag_error_V"]) == set(apass_input["e_Vmag"])
    assert set(new_cat["mag_SI"]) == set(apass_input["i_mag"])
    assert set(new_cat["mag_error_SI"]) == set(apass_input["e_i_mag"])

    # Check that calling with no passbands returns all of the passbands
    new_cat = cat.passband_columns()
    cat_pbs = set(cat["passband"])
    for pb in cat_pbs:
        assert f"mag_{pb}" in new_cat.colnames
        assert f"mag_error_{pb}" in new_cat.colnames


@pytest.mark.remote_data
@pytest.mark.parametrize("location_method", ["coord", "header", "wcs"])
def test_catalog_from_vizier_search_vsx(location_method):
    # Do a cone search with a small enough radius to return exactly one star,
    # DQ Psc, which happens to already be in the test data.
    coordinate = SkyCoord(ra=359.94371 * u.deg, dec=-0.2801 * u.deg)

    if location_method == "coord":
        center = coordinate
    else:
        # We need a WCS for each of these methods, so make that first.
        # The projection doesn't matter because we only need the center
        # coordinate. The code below is more or less copied from
        # https://docs.astropy.org/en/stable/wcs/example_create_imaging.html
        wcs = WCS(naxis=2)
        # Put the center in the right place
        wcs.wcs.crpix = [100, 100]
        wcs.wcs.crval = [coordinate.ra.degree, coordinate.dec.degree]
        wcs.array_shape = [200, 200]

        # The rest of these values shouldn't matter for this test
        wcs.wcs.ctype = ["RA---AIR", "DEC--AIR"]
        wcs.wcs.set_pv([(2, 1, 45.0)])
        wcs.wcs.cdelt = np.array([-0.066667, 0.066667])
        if location_method == "header":
            center = wcs.to_header()
            center["NAXIS1"] = wcs.array_shape[0]
            center["NAXIS2"] = wcs.array_shape[1]
        else:
            center = wcs

    vsx_map = dict(
        Name="id",
        RAJ2000="ra",
        DEJ2000="dec",
    )

    # This one is easier -- it already has the passband in a column name.
    # We'll use the maximum magnitude as the magnitude column.
    def prepare_cat(cat):
        cat.rename_column("max", "mag")
        cat.rename_column("n_max", "passband")
        return cat

    my_cat = CatalogData.from_vizier(
        center,
        "B/vsx/vsx",
        radius=0.1 * u.arcmin,
        clip_by_frame=False,
        colname_map=vsx_map,
        prepare_catalog=prepare_cat,
        no_catalog_error=True,
        tidy_catalog=False,
    )

    assert my_cat["id"][0] == "DQ Psc"
    assert my_cat["passband"][0] == "Hp"
    assert my_cat["Type"][0] == "SRB"

    # Make sure has been set to NaN
    assert np.isnan(my_cat["mag_error"][0])


def test_from_vizier_with_coord_and_frame_clip_fails():
    # Check that calling from_vizier with a coordinate instead
    # of WCS and with clip_by_frame = True generates an appropriate
    # error.
    data_file = "data/sample_wcs_ey_uma.fits"
    data = get_pkg_data_filename(data_file)
    with fits.open(data) as hdulist:
        with warnings.catch_warnings():
            # Ignore the warning about the WCS having a different number of
            # axes than the (non-existent) image.
            warnings.filterwarnings(
                "ignore",
                message="The WCS transformation has more",
                category=FITSFixedWarning,
            )
            wcs = WCS(hdulist[0].header)
    cen_coord = wcs.pixel_to_world(4096 / 2, 4096 / 2)
    with pytest.raises(ValueError, match="To clip entries by frame"):
        _ = CatalogData.from_vizier(cen_coord, "B/vsx/vsx", clip_by_frame=True)


def test_from_vizier_with_header_no_wcs_raise_error():
    # Check that calling from_vizier with a header that has no WCS
    # information generates the appropriate error.
    ccd = CCDData(data=np.ones((10, 10)), unit="adu")
    header = ccd.to_hdu()[0].header

    with pytest.raises(ValueError, match="Invalid coordinates in input"):
        CatalogData.from_vizier(header, "B/vsx/vsx", clip_by_frame=True)


class _FakeWCS:
    """
    Stand-in for a WCS whose ``all_world2pix`` returns fixed pixel
    coordinates, regardless of input. This isolates the boundary/padding
    logic in ``coords_in_frame`` from the floating-point noise a real WCS
    round trip (world -> pixel -> world -> pixel) introduces right at pixel
    edges (e.g. pixel 0 round-tripping to ``-7e-12`` instead of exactly
    ``0.0``).
    """

    # Deliberately do not set pixel_shape -- coords_in_frame must rely on
    # the shape argument, not wcs.pixel_shape, since the latter is often
    # None in practice.

    def __init__(self, x, y):
        self._x = np.asarray(x, dtype=float)
        self._y = np.asarray(y, dtype=float)

    def all_world2pix(self, ra, dec, origin):  # noqa: ARG002
        return self._x, self._y


def _fake_coords(n):
    # coords_in_frame only reads .ra/.dec off of this to hand to
    # all_world2pix, which _FakeWCS ignores, so the actual values don't
    # matter -- just the length.
    return SkyCoord(ra=np.zeros(n) * u.deg, dec=np.zeros(n) * u.deg)


class TestCoordsInFrame:
    def test_padding_excludes_sources_within_margin(self):
        # x=40 is inside the image but inside the 50-pixel padding margin;
        # x=200 is well clear of the margin. y=100 is within [50, 150] for
        # both.
        wcs = _FakeWCS(x=[40.0, 200.0], y=[100.0, 100.0])
        coords = _fake_coords(2)

        mask = coords_in_frame(coords, wcs, (400, 200), padding=50)

        assert list(mask) == [False, True]

    def test_edge_pixel_counts_as_inside(self):
        # Corners exactly on the frame edge should be included; a point just
        # past the edge should not.
        wcs = _FakeWCS(x=[0.0, 400.0, 401.0], y=[0.0, 200.0, 100.0])
        coords = _fake_coords(3)

        mask = coords_in_frame(coords, wcs, (400, 200))

        assert list(mask) == [True, True, False]

    def test_non_square_shape_axes_are_not_swapped(self):
        # x=300 is only valid on the wide (400-pixel) axis; if the helper
        # swapped shape's axes this point would be incorrectly excluded.
        wcs = _FakeWCS(x=[300.0], y=[100.0])
        coords = _fake_coords(1)

        mask = coords_in_frame(coords, wcs, (400, 200))

        assert list(mask) == [True]


class FakeVizier:
    """
    Stand-in for astroquery's Vizier that returns a canned result per server,
    recording the servers queried. Empty-list results mimic what astroquery
    returns when a VizieR server is down (it turns the error VOTable into an
    empty TableList). An exception instance as the canned result is raised
    instead, mimicking a network failure (e.g. a read timeout).
    """

    # server name -> list of tables to return (or exception to raise);
    # tests set this.
    results_by_server = {}
    servers_queried = []

    def __init__(self, *_args, vizier_server=None, **_kwargs):
        self.vizier_server = vizier_server

    def query_region(self, *_args, **_kwargs):
        FakeVizier.servers_queried.append(self.vizier_server)
        result = FakeVizier.results_by_server[self.vizier_server]
        if isinstance(result, Exception):
            raise result
        return result


def fake_vizier_table():
    return Table(
        {
            "Name": ["DQ Psc"],
            "RAJ2000": [359.94371],
            "DEJ2000": [-0.2801],
            "mag": [5.9],
            "passband": ["Hp"],
        }
    )


def test_from_vizier_falls_back_to_mirror(monkeypatch):
    # When the first VizieR server returns an empty result (e.g. the server's
    # database is down), from_vizier should retry against the next server in
    # the list and succeed.
    monkeypatch.setattr("stellarphot.catalog_backends.Vizier", FakeVizier)
    monkeypatch.setattr(
        "stellarphot.catalog_backends.VIZIER_SERVERS",
        ("dead.example.com", "mirror.example.com"),
    )
    FakeVizier.results_by_server = {
        "dead.example.com": [],
        "mirror.example.com": [fake_vizier_table()],
    }
    FakeVizier.servers_queried = []

    cat = CatalogData.from_vizier(
        SkyCoord(ra=359.94371 * u.deg, dec=-0.2801 * u.deg),
        "B/vsx/vsx",
        colname_map=dict(Name="id", RAJ2000="ra", DEJ2000="dec"),
        no_catalog_error=True,
        tidy_catalog=False,
    )

    assert FakeVizier.servers_queried == ["dead.example.com", "mirror.example.com"]
    assert len(cat) == 1
    assert cat["id"][0] == "DQ Psc"


def test_from_vizier_all_servers_empty_raises(monkeypatch):
    # If every VizieR server returns an empty result the user should get an
    # informative error, not an IndexError.
    monkeypatch.setattr("stellarphot.catalog_backends.Vizier", FakeVizier)
    monkeypatch.setattr(
        "stellarphot.catalog_backends.VIZIER_SERVERS",
        ("dead.example.com", "mirror.example.com"),
    )
    FakeVizier.results_by_server = {
        "dead.example.com": [],
        "mirror.example.com": [],
    }
    FakeVizier.servers_queried = []

    with pytest.raises(RuntimeError, match="No results returned from Vizier"):
        CatalogData.from_vizier(
            SkyCoord(ra=359.94371 * u.deg, dec=-0.2801 * u.deg),
            "B/vsx/vsx",
            colname_map=dict(Name="id", RAJ2000="ra", DEJ2000="dec"),
            no_catalog_error=True,
            tidy_catalog=False,
        )

    assert FakeVizier.servers_queried == ["dead.example.com", "mirror.example.com"]


def test_from_vizier_falls_back_on_network_error(monkeypatch):
    # When the first VizieR server fails at the network level (e.g. a read
    # timeout on a query the server cannot handle), from_vizier should retry
    # against the next server in the list and succeed.
    monkeypatch.setattr("stellarphot.catalog_backends.Vizier", FakeVizier)
    monkeypatch.setattr(
        "stellarphot.catalog_backends.VIZIER_SERVERS",
        ("dead.example.com", "mirror.example.com"),
    )
    FakeVizier.results_by_server = {
        "dead.example.com": requests.exceptions.ReadTimeout("read timed out"),
        "mirror.example.com": [fake_vizier_table()],
    }
    FakeVizier.servers_queried = []

    cat = CatalogData.from_vizier(
        SkyCoord(ra=359.94371 * u.deg, dec=-0.2801 * u.deg),
        "B/vsx/vsx",
        colname_map=dict(Name="id", RAJ2000="ra", DEJ2000="dec"),
        no_catalog_error=True,
        tidy_catalog=False,
    )

    assert FakeVizier.servers_queried == ["dead.example.com", "mirror.example.com"]
    assert len(cat) == 1
    assert cat["id"][0] == "DQ Psc"


def test_from_vizier_all_servers_error_raises(monkeypatch):
    # If every VizieR server fails at the network level the user should get
    # the same informative RuntimeError as when they all return empty, with
    # the network error chained as the cause.
    monkeypatch.setattr("stellarphot.catalog_backends.Vizier", FakeVizier)
    monkeypatch.setattr(
        "stellarphot.catalog_backends.VIZIER_SERVERS",
        ("dead.example.com", "mirror.example.com"),
    )
    timeout_error = requests.exceptions.ReadTimeout("read timed out")
    FakeVizier.results_by_server = {
        "dead.example.com": requests.exceptions.ConnectionError("no route to host"),
        "mirror.example.com": timeout_error,
    }
    FakeVizier.servers_queried = []

    with pytest.raises(
        RuntimeError, match="No results returned from Vizier"
    ) as excinfo:
        CatalogData.from_vizier(
            SkyCoord(ra=359.94371 * u.deg, dec=-0.2801 * u.deg),
            "B/vsx/vsx",
            colname_map=dict(Name="id", RAJ2000="ra", DEJ2000="dec"),
            no_catalog_error=True,
            tidy_catalog=False,
        )

    assert FakeVizier.servers_queried == ["dead.example.com", "mirror.example.com"]
    assert excinfo.value.__cause__ is timeout_error


# Load test apertures
test_sl_data = ascii.read(
    get_pkg_data_filename("data/test_sourcelist.ecsv"), format="ecsv", fast_reader=False
)


def test_sourcelist():
    sl_test = SourceListData(input_data=test_sl_data, colname_map=None)
    assert sl_test["star_id"][0] == 0


def test_sourcelist_no_skypos():
    test_sl_data2 = test_sl_data.copy()
    del test_sl_data2["ra"]
    del test_sl_data2["dec"]
    sl_test = SourceListData(input_data=test_sl_data2, colname_map=None)
    assert sl_test["star_id"][0] == 0
    assert np.isnan(sl_test["ra"][4])
    assert np.isnan(sl_test["dec"][2])


def test_sourcelist_no_imgpos():
    test_sl_data3 = test_sl_data.copy()
    del test_sl_data3["xcenter"]
    del test_sl_data3["ycenter"]
    sl_test = SourceListData(input_data=test_sl_data3, colname_map=None)
    assert sl_test["star_id"][0] == 0
    assert np.isnan(sl_test["xcenter"][4])
    assert np.isnan(sl_test["ycenter"][2])


def test_sourcelist_missing_cols():
    test_sl_data4 = test_sl_data.copy()
    del test_sl_data4["ra"]
    del test_sl_data4["dec"]
    del test_sl_data4["xcenter"]
    del test_sl_data4["ycenter"]
    with pytest.raises(ValueError):
        _ = SourceListData(input_data=test_sl_data4, colname_map=None)

    test_sl_data5 = test_sl_data.copy()
    del test_sl_data5["star_id"]
    with pytest.raises(ValueError):
        _ = SourceListData(input_data=test_sl_data5, colname_map=None)


def test_sourcelist_recursive():
    # Create good sourcelist data instance
    sl_test = SourceListData(input_data=test_sl_data, colname_map=None)
    assert sl_test["star_id"][0] == 0

    # Attempt recursive call
    with pytest.raises(TypeError):
        _ = SourceListData(input_data=sl_test, colname_map=None)


def test_sourcelist_dropping_skycoords():
    # Create good sourcelist data instance
    sl_test = SourceListData(input_data=test_sl_data, colname_map=None)

    # Drop sky coordinates
    sl_test.drop_ra_dec()
    assert not sl_test.has_ra_dec
    assert sl_test.has_x_y
    # The dropped columns should be all NaN with the documented units
    assert sl_test["ra"].unit == u.deg
    assert sl_test["dec"].unit == u.deg
    assert np.isnan(sl_test["ra"]).all()
    assert np.isnan(sl_test["dec"]).all()


def test_sourcelist_dropping_imagecoords():
    # Create good sourcelist data instance
    sl_test = SourceListData(input_data=test_sl_data, colname_map=None)

    # Drop image coordinates
    sl_test.drop_x_y()
    assert sl_test.has_ra_dec
    assert not sl_test.has_x_y
    # The dropped columns should be all NaN with the documented units
    assert sl_test["xcenter"].unit == u.pix
    assert sl_test["ycenter"].unit == u.pix
    assert np.isnan(sl_test["xcenter"]).all()
    assert np.isnan(sl_test["ycenter"]).all()


def test_sourcelist_slicing():
    # Create good sourcelist data instance
    sl_test = SourceListData(input_data=test_sl_data, colname_map=None)

    # Test slicing works as expected
    slicing_test = sl_test[:][1:3]

    # compare this slice to the original data table passed in
    assert slicing_test["star_id"][0] == 1
    assert slicing_test["star_id"][1] == 2
    assert slicing_test["xcenter"][0] == sl_test["xcenter"][1]
    assert slicing_test["xcenter"][1] == sl_test["xcenter"][2]
    # Checking attributes survive slicing
    assert slicing_test.has_ra_dec
    assert slicing_test.has_x_y


# Keep the name option separate because it requires remote data access
@pytest.mark.parametrize("target_by", ["star_id", "coordinates"])
@pytest.mark.parametrize("target_star_id", [1, 6])
def test_to_lightcurve(simple_photometry_data, target_by, target_star_id):
    # Make a few more rows of data, changing only date_obs, then update the BJD
    delta_t = 3 * u.minute
    new_data = [simple_photometry_data.copy()]
    t_init = simple_photometry_data["date-obs"][0]

    for i in range(1, 5):
        data = simple_photometry_data.copy()
        data["date-obs"] = t_init + i * delta_t
        new_data.append(data)

    # Make a new table with the new data
    new_table = vstack(new_data)

    # make absolutely sure we have a PhotometryData object
    assert isinstance(new_table, PhotometryData)

    # Get the coordinates of the target star
    select_star_id = simple_photometry_data["star_id"] == target_star_id
    star_id_coords = SkyCoord(
        simple_photometry_data["ra"][select_star_id],
        simple_photometry_data["dec"][select_star_id],
    )

    if target_by == "coordinates":
        target = star_id_coords
    else:
        target = target_star_id

    # Grab just the keywords we need for this test
    lc = new_table.lightcurve_for(target)

    # We made 5 times, so there should be 5 rows in the lightcurve
    assert len(lc) == 5

    # We should only have the star_id we wanted
    assert (lc["star_id"] == target_star_id).all()

    # The default flux should be the mag_inst column for the target, so check that
    assert (lc["flux"] == simple_photometry_data["mag_inst"][select_star_id]).all()


@pytest.mark.usefixtures("fixed_name_lookup")
def test_to_lightcurve_from_name(simple_photometry_data):
    # Make a few more rows of data, changing only date_obs, then update the BJD
    delta_t = 3 * u.minute
    new_data = [simple_photometry_data.copy()]
    t_init = simple_photometry_data["date-obs"][0]

    for i in range(1, 5):
        data = simple_photometry_data.copy()
        data["date-obs"] = t_init + i * delta_t
        new_data.append(data)

    # Make a new table with the new data
    new_table = vstack(new_data)

    assert isinstance(new_table, PhotometryData)

    lc = new_table.lightcurve_for("wasp 10")

    # We made 5 times, so there should be 5 rows in the lightcurve
    assert len(lc) == 5
    # wasp 10 is star_id 1
    assert (lc["star_id"] == 1).all()


def test_to_lightcurve_argument_errors(simple_photometry_data):
    # providing no argument should raise an error
    with pytest.raises(TypeError, match="missing 1 required positional argument"):
        simple_photometry_data.lightcurve_for()

    # Providing a coordinate that does not match anything should raise an error
    with pytest.raises(
        ValueError, match="No matching star in the photometry data found"
    ):
        simple_photometry_data.lightcurve_for(SkyCoord(0, 0, unit="deg"))

    # Providing a star_id that does not match anything should raise an error
    with pytest.raises(ValueError, match="No star found that matched"):
        simple_photometry_data.lightcurve_for(999)

    # Turn star_id into a string and check that we can match star_id in that case
    simple_photometry_data["star_id"] = simple_photometry_data["star_id"].astype(str)

    lc = simple_photometry_data.lightcurve_for("1")
    assert len(lc) == 1


def test_to_lightcurve_multiple_passbands(simple_photometry_data):
    # Check that data with multiple passbands can be converted to a lightcurve
    second_filter = simple_photometry_data.copy()
    second_filter["passband"] = "SG"
    two_filters = vstack([simple_photometry_data, second_filter])
    lc_sr = two_filters.lightcurve_for(1, passband="SR")
    assert all(lc_sr["passband"] == "SR")

    # Make sure not specifying a passband in this case fails
    with pytest.raises(
        ValueError, match=r"Multiple passbands found for this star: SG, SR"
    ):
        two_filters.lightcurve_for(1)

    # Make sure specifying a passband that doesn't exist fails
    with pytest.raises(
        ValueError,
        match=r"Passband SI not found for this star",
    ):
        two_filters.lightcurve_for(1, passband="SI")


def test_reading_2_0_0_alpha_photometry_file():
    """
    Just make sure that old photometry files are still readable.
    """
    settings_file = Path(
        get_pkg_data_path("data/sample_small_photometry_2.0.0alpha.ecsv")
    )
    phot = PhotometryData.read(settings_file)
    assert len(phot) == 5
