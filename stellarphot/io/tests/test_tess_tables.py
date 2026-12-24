import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from astropy.table import Table
from astropy.time import Time

from stellarphot import PhotometryData
from stellarphot.io.aij import generate_aij_table
from stellarphot.io.tess import TOI, TessSubmission
from stellarphot.io.tess_tables import (
    TessTablesError,
    aperture_locations_table,
    write_tess_tables,
)
from stellarphot.io.tests.test_aij_io import _photometry_with_relative_flux

# The label of each star of the sample photometry in a made-up source list.
# Stars 6, 9 and 12 are the comparison stars used for the relative flux, so
# star 4 is one that was left out. Star 18 is not in the list.
MARKER_NAMES = {
    1: "TESS Targets",
    2: "TESS Targets",
    4: "APASS comparison",
    6: "APASS comparison",
    9: "APASS comparison",
    12: "APASS comparison",
    15: "TESS Targets",
    18: "",
}


def make_toi(coord):
    """TESS information for a target at a position, with made-up numbers."""
    return TOI(
        tic_id=237205154,
        coord=coord,
        depth_ppt=5,
        depth_error_ppt=0.1,
        duration=2 * u.hour,
        duration_error=0.1 * u.hour,
        epoch=Time(2459000, format="jd", scale="tdb"),
        epoch_error=0.001 * u.day,
        period=3 * u.day,
        period_error=0.001 * u.day,
        tess_mag=11,
        tess_mag_error=0.01,
    )


def star_coord(photometry, star_id):
    """The position of a star of the photometry."""
    row = photometry[photometry["star_id"] == star_id][0]
    return SkyCoord(row["ra"], row["dec"])


def _labelled_photometry():
    """The sample photometry of two images, with relative flux and labels."""
    photometry = _photometry_with_relative_flux()
    photometry["marker name"] = [MARKER_NAMES[star] for star in photometry["star_id"]]
    return photometry


def _names(photometry, passband):
    return TessSubmission.from_photometry(photometry, 237205154, passband=passband)


@pytest.mark.parametrize("from_file", [True, False])
def test_measurements_table_has_the_listed_stars(tmp_path, from_file):
    photometry = _labelled_photometry()
    # A known variable star is written like any other star of the list.
    photometry["marker name"][photometry["star_id"] == 4] = "VSX"
    if from_file:
        # The empty label of star 18 is masked when it is read from a file.
        photometry.write(tmp_path / "photometry.ecsv")
        photometry = PhotometryData.read(tmp_path / "photometry.ecsv")
    folder = tmp_path / "report"

    paths = write_tess_tables(photometry, make_toi(star_coord(photometry, 1)), folder)

    names = _names(photometry, photometry["passband"][0])
    assert paths == [folder / names.measurements, folder / names.aperture_locations]
    written = Table.read(paths[0], format="ascii.csv")
    expected = generate_aij_table(photometry[photometry["star_id"] != 18])
    assert written.colnames == expected.colnames
    assert {"rel_flux_T1", "rel_flux_T4", "rel_flux_C6"} < set(written.colnames)
    np.testing.assert_allclose(written["rel_flux_T1"], expected["rel_flux_T1"])
    # The two files are about the same stars.
    assert list(Table.read(paths[1])["star_id"]) == [1, 2, 4, 6, 9, 12, 15]


def test_aperture_locations():
    photometry = _labelled_photometry()
    photometry = photometry[photometry["marker name"] != ""]
    files = photometry["file"][np.argsort(photometry["date-obs"].jd)]
    first_image = photometry["file"] == files[0]
    # Star 2 is not measured in the first image.
    photometry = photometry[~(first_image & (photometry["star_id"] == 2))]
    target = star_coord(photometry, 1)

    table = aperture_locations_table(photometry, target)

    assert table.colnames == [
        "star_id",
        "ra",
        "dec",
        "xcenter",
        "ycenter",
        "marker name",
        "separation",
        "sort",
    ]
    assert list(table["star_id"]) == [1, 2, 4, 6, 9, 12, 15]
    assert list(table["marker name"]) == [
        "TESS Targets",
        "TESS Targets",
        "comparison not used",
        "APASS comparison",
        "APASS comparison",
        "APASS comparison",
        "TESS Targets",
    ]
    coords = SkyCoord(table["ra"], table["dec"], unit="deg")
    np.testing.assert_allclose(table["separation"], target.separation(coords).deg)
    # TESS targets nearest first, then the comparison stars, then the rest.
    # Star 15, in the last row, is nearer to the target than star 2.
    assert list(table["sort"]) == [0, 2, 5, 4, 4, 4, 1]

    in_first = photometry[photometry["file"] == files[0]]
    for name in ("xcenter", "ycenter"):
        expected = dict(zip(in_first["star_id"], in_first[name].value, strict=True))
        np.testing.assert_allclose(
            table[name], [expected.get(star, np.nan) for star in table["star_id"]]
        )
        assert np.isnan(table[name][1])


def test_each_passband_gets_its_own_files(tmp_path):
    photometry = _labelled_photometry()
    second = photometry["file"] == sorted(set(photometry["file"]))[1]
    photometry["passband"] = np.where(second, "SI", "SR")

    paths = write_tess_tables(photometry, make_toi(star_coord(photometry, 1)), tmp_path)

    si, sr = _names(photometry, "SI"), _names(photometry, "SR")
    assert [path.name for path in paths] == [
        si.measurements,
        si.aperture_locations,
        sr.measurements,
        sr.aperture_locations,
    ]
    for path, passband in ((paths[0], "SI"), (paths[2], "SR")):
        assert list(Table.read(path)["FILTER"]) == [passband]
    # The positions are from the first image of each passband.
    for path, rows in ((paths[1], second), (paths[3], ~second)):
        star_1 = photometry[rows & (photometry["star_id"] == 1)]
        np.testing.assert_allclose(
            Table.read(path)["xcenter"][0], star_1["xcenter"][0].value
        )


@pytest.mark.parametrize(
    "star, offset, message",
    [
        (1, 4 * u.arcsec, "within 3 arcsec of the position of TIC 237205154"),
        # Star 18 is measured but is not in the source list
        (18, 0 * u.arcsec, "within 3 arcsec of the position of TIC 237205154"),
        (2, 0 * u.arcsec, "is star 2, not star 1"),
    ],
)
def test_target_must_be_star_1(tmp_path, star, offset, message):
    photometry = _labelled_photometry()
    coord = star_coord(photometry, star).directional_offset_by(0 * u.deg, offset)
    folder = tmp_path / "report"

    with pytest.raises(TessTablesError, match=message):
        write_tess_tables(photometry, make_toi(coord), folder)

    assert not folder.exists()
