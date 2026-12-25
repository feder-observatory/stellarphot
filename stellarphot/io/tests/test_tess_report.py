import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS
from matplotlib.figure import Figure

from stellarphot.io.tess import TOI
from stellarphot.io.tess_report import ReportProblem, TessReport
from stellarphot.io.tests.test_aij_io import _photometry_with_relative_flux

# The label of each star in the source list. Star 2 is a known variable and
# star 4 a comparison star that the relative flux did not use. Star 18 of the
# photometry is not in the source list.
MARKERS = {
    1: "TESS Targets",
    2: "VSX",
    4: "APASS comparison",
    6: "APASS comparison",
    9: "APASS comparison",
    12: "APASS comparison",
    15: "TESS Targets",
    18: "",
}
TIC_ID = 236158940
IMAGE_NAME = "fake-image.fit"
# Standard deviation, in pixels, of the star in the fake image.
STAR_SIGMA = 4.0


def labeled_photometry():
    """The sample photometry, with relative flux and source list labels."""
    photometry = _photometry_with_relative_flux()
    photometry["marker name"] = [MARKERS[star] for star in photometry["star_id"]]
    # Star 1 is where write_image puts the star.
    for name in ("xcenter", "ycenter"):
        photometry[name][photometry["star_id"] == 1] = 100 * u.pixel
    return photometry


def star_coord(photometry, star_id=1):
    """Position of a star in the photometry."""
    row = photometry[photometry["star_id"] == star_id][0]
    return SkyCoord(row["ra"], row["dec"])


def write_tic_info(coord, path):
    """Write a TIC info file; only the TIC ID and the position matter here."""
    toi = TOI(
        tic_id=TIC_ID,
        coord=coord,
        depth_ppt=3,
        depth_error_ppt=0.1,
        duration=3 * u.hour,
        duration_error=0.1 * u.hour,
        epoch=Time(2459817, format="jd", scale="tdb"),
        epoch_error=0.001 * u.day,
        period=3 * u.day,
        period_error=0.001 * u.day,
        tess_mag=10,
        tess_mag_error=0.01,
    )
    path.write_text(toi.model_dump_json())


def fake_star(x_star, sigma=STAR_SIGMA):
    """The pixel values of a star at (``x_star``, 100) with a height of 1."""
    y, x = np.mgrid[:200, :200]
    return np.exp(-((x - x_star) ** 2 + (y - 100) ** 2) / (2 * sigma**2))


def fake_sky():
    """The pixel values of a noisy sky."""
    return np.random.default_rng(seed=1).normal(100, 10, size=(200, 200))


def write_image(coord, date_obs, path):
    """
    Write a 200 x 200 pixel image, 0.5 arcsec per pixel, with a single star.

    The star is at ``coord``, which is at pixel (100, 100).
    """
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crval = [coord.ra.degree, coord.dec.degree]
    # FITS pixel numbers start at 1.
    wcs.wcs.crpix = [101, 101]
    wcs.wcs.cdelt = [-0.5 / 3600, 0.5 / 3600]
    data = 10_000 * fake_star(100)
    header = wcs.to_header()
    header["BUNIT"] = "adu"
    header["DATE-OBS"] = date_obs
    fits.writeto(path, data, header=header, overwrite=True)


def write_inputs(photometry, folder):
    """
    Write the three files a report is made from and return their paths.

    The image is the second one in the photometry.
    """
    paths = (
        folder / IMAGE_NAME,
        folder / f"TIC-{TIC_ID}-info.json",
        folder / "photometry-relative-flux.ecsv",
    )
    target = star_coord(photometry)
    write_image(target, photometry["date-obs"].max().isot, paths[0])
    write_tic_info(target, paths[1])
    photometry.write(paths[2], overwrite=True)
    return paths


@pytest.fixture
def photometry():
    return labeled_photometry()


def test_from_files(photometry, tmp_path):
    # Files that belong together should be accepted, and give the right target,
    # folder and file names. A mistake here would be in every file of the report.
    #
    # The paths are strings, which is what a file chooser gives.
    report = TessReport.from_files(*map(str, write_inputs(photometry, tmp_path)))

    assert report.target_row["star_id"] == 1
    assert report.n_comparisons == 3
    assert report.folder == tmp_path / "TESS-report-files"
    assert report.names.base_name == f"TIC{TIC_ID}-01_20180823_Paul-P-Feder-0.4m_SR"


def test_passband_is_the_one_of_the_image(photometry, tmp_path):
    # One night's photometry can have several passbands, but a report is for
    # one. It should be the passband of the chosen image, since it goes in the
    # file names.
    photometry["passband"][photometry["file"] == photometry["file"][-1]] = "B"
    report = TessReport.from_files(*write_inputs(photometry, tmp_path))
    assert report.names.filter == "B"


@pytest.mark.parametrize(
    "problem, message",
    [
        ("image is not FITS", "could not be read as a FITS image"),
        ("image has no WCS", "not plate solved"),
        ("image has no date", "not one of the images"),
        ("image is of another night", "not one of the images"),
        ("TIC info is not a TOI", "not a TIC info file"),
        ("photometry is not a table", "could not be read as a photometry file"),
        ("no relative flux", "has no relative flux in it"),
        ("no source list labels", "Run Calculate relative flux again"),
        ("target is not in the photometry", "None of the stars"),
    ],
)
def test_from_files_problems(photometry, tmp_path, problem, message):
    # Each case is a wrong or unusable file that a student could choose. Each
    # should give a message about that problem, not a traceback from whatever
    # fails later.
    paths = write_inputs(photometry, tmp_path)
    image_path, tic_info_path, photometry_path = paths
    target = star_coord(photometry)
    if problem == "image is not FITS":
        image_path.write_text("not an image")
    elif problem == "image has no WCS":
        fits.writeto(image_path, np.zeros((10, 10)), overwrite=True)
    elif problem == "image has no date":
        fits.delval(image_path, "DATE-OBS")
    elif problem == "image is of another night":
        write_image(target, "2018-08-24T05:55:39", image_path)
    elif problem == "TIC info is not a TOI":
        tic_info_path.write_text("{}")
    elif problem == "photometry is not a table":
        photometry_path.write_text("not a table")
    elif problem == "no relative flux":
        del photometry["relative_flux"]
        photometry.write(photometry_path, overwrite=True)
    elif problem == "no source list labels":
        # A relative flux file made before the column was added
        del photometry["marker name"]
        photometry.write(photometry_path, overwrite=True)
    elif problem == "target is not in the photometry":
        # Farther from star 1 than the 3 arcsec allowed
        moved = target.directional_offset_by(0 * u.deg, 5 * u.arcsec)
        write_tic_info(moved, tic_info_path)

    with pytest.raises(ReportProblem, match=message):
        TessReport.from_files(*paths)


@pytest.mark.parametrize("label_of_18", ["", "TESS Targets"])
def test_source_list(photometry, tmp_path, label_of_18):
    # The field images mark the stars in this list, so a star missing from it or
    # wrongly in it would be a mistake in the pictures sent with the report.
    #
    # An empty label is masked when the file is read back; with no empty label
    # the column is not masked at all.
    photometry["marker name"][photometry["star_id"] == 18] = label_of_18
    report = TessReport.from_files(*write_inputs(photometry, tmp_path))

    source_list = report.source_list()

    # Every star of the source list, with its label
    markers = MARKERS | {18: label_of_18}
    assert dict(source_list["star_id", "marker name"].iterrows()) == {
        star: marker for star, marker in markers.items() if marker
    }
    assert source_list["ra"][0] == star_coord(photometry).ra


def test_make_seeing_profile(photometry, tmp_path, mocker):
    # The plot should show the aperture and annulus that were used on the image
    # it is made from, or the report would misstate how the star was measured.
    #
    # The chosen image is the second, which has a larger aperture than the first.
    second = photometry["file"] == photometry["file"][-1]
    photometry["aperture"][second] = 12 * u.pixel
    report = TessReport.from_files(*write_inputs(photometry, tmp_path))
    savefig = mocker.spy(Figure, "savefig")

    path = report.make_seeing_profile()

    assert path == report.folder / report.names.seeing_profile
    assert path.read_bytes().startswith(b"\x89PNG")
    axes = savefig.call_args.args[0].gca()
    assert f"TIC {TIC_ID}" in axes.get_title()
    assert IMAGE_NAME in axes.get_title()
    labels = [text.get_text() for text in axes.texts]
    # The half width of a Gaussian at half its height is 1.1774 sigma.
    assert f"HWHM {1.1774 * STAR_SIGMA:.1f}" in labels
    # The aperture and annulus radii in the photometry of the chosen image
    assert "Radius 12.0" in labels
    assert "Back> 15.0" in labels
    assert "<Back 30.0" in labels


def test_make_seeing_profile_no_star(photometry, tmp_path):
    # The image is only sky, as when clouds hide the target. The student should
    # get a message that says no star was found and to try another image, not
    # a traceback from the centering code.
    report = TessReport.from_files(*write_inputs(photometry, tmp_path))
    report.data = fake_sky()
    message = r"(?s)No star could be centered.*Try another image"
    with pytest.raises(ReportProblem, match=message):
        report.make_seeing_profile()


def test_make_seeing_profile_drifts_to_neighbor(photometry, tmp_path):
    # Without this check the report could have the profile of the wrong star.
    #
    # A brighter neighbor 8 pixels away pulls the centering off the target.
    report = TessReport.from_files(*write_inputs(photometry, tmp_path))
    report.data = 3000 * fake_star(100, 2.5) + 9000 * fake_star(108, 2.5) + fake_sky()
    with pytest.raises(ReportProblem, match="brighter star"):
        report.make_seeing_profile()
    assert not report.folder.exists()


def test_make_seeing_profile_starts_at_measured_position(photometry, tmp_path):
    # An image with a slightly wrong plate solution should still give a profile,
    # since the photometry already found the star.
    #
    # The star is not where the WCS puts it, but is where it was measured.
    report = TessReport.from_files(*write_inputs(photometry, tmp_path))
    report.data = 3000 * fake_star(100) + fake_sky()
    report.header["CRPIX1"] += 30
    assert report.make_seeing_profile().exists()


def test_files(photometry, tmp_path):
    # The list of files tells a student what is left to make. This checks that
    # it has all six files, in the report folder, each with the notebook that
    # makes it, and that only the seeing profile exists once it is made.
    report = TessReport.from_files(*write_inputs(photometry, tmp_path))
    report.make_seeing_profile()

    files = report.files()

    endings = {
        "_measurements.csv": "Calculate relative flux",
        "_measurement_apertures.csv": "Calculate relative flux",
        "_lightcurve.png": "Second exoplanet model fit",
        "_seeing-profile.png": "This notebook",
        "_field.png": "This notebook",
        "_field-zoom.png": "This notebook",
    }
    assert [path.name.removeprefix(report.names.base_name) for path, _, _ in files] == (
        list(endings)
    )
    assert all(path.parent == report.folder for path, _, _ in files)
    assert all(
        made_by.startswith(notebook)
        for (_, _, made_by), notebook in zip(files, endings.values(), strict=True)
    )
    assert [path.name for path, _, _ in files if path.exists()] == [
        report.names.seeing_profile
    ]
