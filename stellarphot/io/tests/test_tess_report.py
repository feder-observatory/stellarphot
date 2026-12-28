import bz2
import gzip

import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import vstack
from astropy.time import Time
from astropy.wcs import WCS
from matplotlib.figure import Figure

from stellarphot.io.tess import TOI
from stellarphot.io.tess_report import (
    ReportProblem,
    TessReport,
    minutes_late,
    observation_notes,
    short_bjd,
)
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


def thirty_image_night(photometry):
    """
    Repeat the two images of the sample photometry to make a night of 30 images.

    The images are 2 minutes apart and the airmass falls steadily from 1.5 to
    1.2, as it does for a target that is rising.
    """
    n_stars = len(set(photometry["star_id"]))
    night = vstack([photometry] * 15)
    image = np.arange(len(night)) // n_stars
    night["file"] = [f"image-{number:02d}.fit" for number in image]
    for column in ("date-obs", "bjd"):
        night[column] = night[column][0] + image * 2 * u.min
    night["airmass"] = np.linspace(1.5, 1.2, 30)[image]
    return night


def photometry_with_seven_comparisons():
    """
    A night of 30 images with every star but the target used as a comparison.

    The target has 1000 counts. Star 12 is closer to it in magnitude than star
    15 is, though farther from it in counts, and star 18 is much brighter. The
    flux of star 6 is 0.9% above its median in half of the images and 0.9%
    below it in the others, with no trend through the night. The flux of the
    other stars is constant.
    """
    photometry = thirty_image_night(labeled_photometry())
    counts = {1: 1000, 2: 1000, 4: 1100, 6: 900, 9: 1200, 12: 1800, 15: 500, 18: 10000}
    for star, count in counts.items():
        rows = photometry["star_id"] == star
        photometry["aperture_net_cnts"][rows] = count * u.adu
        photometry["relative_flux"][rows] = count / 10000
    star_6_flux = 0.09 * (1 + 0.009 * np.resize([1, -1, -1, 1], 30))
    photometry["relative_flux"][photometry["star_id"] == 6] = star_6_flux
    photometry["used_as_comparison"] = photometry["star_id"] != 1
    return photometry


def star_coord(photometry, star_id=1):
    """Position of a star in the photometry."""
    row = photometry[photometry["star_id"] == star_id][0]
    return SkyCoord(row["ra"], row["dec"])


def write_tic_info(coord, path, epoch=2459817, period=3 * u.day):
    """
    Write a TIC info file.

    The period is 3 days unless one is given, and the epoch and the period are
    each uncertain by 0.001 days.
    """
    toi = TOI(
        tic_id=TIC_ID,
        coord=coord,
        depth_ppt=3,
        depth_error_ppt=0.1,
        duration=3 * u.hour,
        duration_error=0.1 * u.hour,
        epoch=Time(epoch, format="jd", scale="tdb"),
        epoch_error=0.001 * u.day,
        period=period,
        period_error=0.001 * u.day,
        tess_mag=10,
        tess_mag_error=0.01,
        toi_number="5338.01",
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

    The image is the last one in the photometry.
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


def test_default_comparison_stars(tmp_path):
    # The plot starts with the five used comparison stars closest in magnitude
    # to the target. Closest in counts would give star 15 in place of star 12.
    photometry = photometry_with_seven_comparisons()
    report = TessReport.from_files(*write_inputs(photometry, tmp_path))

    assert report.comparison_stars == [2, 4, 6, 9, 12, 15, 18]
    assert report.default_comparison_stars() == [2, 4, 6, 9, 12]


def test_default_comparison_stars_when_few_were_used(photometry, tmp_path):
    # With fewer than five used, all of them are chosen, and no star that was
    # not used as a comparison is added to make up the number.
    report = TessReport.from_files(*write_inputs(photometry, tmp_path))
    assert report.default_comparison_stars() == [6, 9, 12]


def test_comparison_offset_is_of_the_detrended_light_curves(tmp_path):
    # The starting offset has to keep apart the curves that are plotted, which
    # have their trend with airmass removed. The 0.009 scatter of star 6 gives
    # 0.04. A trend with airmass several times larger than that scatter, which
    # would give 0.21 if it were left in, does not change the offset.
    photometry = photometry_with_seven_comparisons()
    report = TessReport.from_files(*write_inputs(photometry, tmp_path))
    assert report.comparison_offset([6, 9]) == pytest.approx(0.04)

    star_6 = report.photometry["star_id"] == 6
    airmass = report.photometry["airmass"][star_6]
    trend = 0.05 * (airmass - np.mean(airmass))
    report.photometry["relative_flux"][star_6] += trend
    assert report.comparison_offset([6, 9]) == pytest.approx(0.04)


def test_comparison_stars_are_those_of_the_report_passband(photometry, tmp_path):
    # Star 4 is used as a comparison only in the other passband of the file, so
    # it is not one of the report's comparison stars.
    other = photometry["file"] == photometry["file"][0]
    photometry["passband"][other] = "B"
    photometry["used_as_comparison"][other & (photometry["star_id"] == 4)] = True
    report = TessReport.from_files(*write_inputs(photometry, tmp_path))

    assert report.comparison_stars == [6, 9, 12]


def test_plot_comparison_lightcurves(photometry, tmp_path):
    # The plot is of the stars and offset asked for, and has only the images in
    # the passband of the report: here the second half of the night.
    photometry = thirty_image_night(photometry)
    second_half = photometry["file"] >= "image-15.fit"
    photometry["passband"][second_half] = "B"
    report = night_with_transit(photometry, tmp_path)

    axes = report.plot_comparison_lightcurves([6, 12], offset=0.1).gca()

    assert "(B filter" in axes.get_title()
    curves = axes.get_lines()
    assert [curve.get_label()[:4] for curve in curves] == ["C6 (", "C12 "]
    # Each star has its 15 images in B, scaled to a median of 1 and offset.
    assert [len(curve.get_ydata()) for curve in curves] == [15, 15]
    medians = [np.median(curve.get_ydata()) for curve in curves]
    np.testing.assert_allclose(medians, [1, 1.1])


def test_files(photometry, tmp_path):
    # The list of files tells a student what is left to make. This checks that
    # it has all nine files, in the report folder, each with the notebook that
    # makes it, and that only the seeing profile exists once it is made.
    report = TessReport.from_files(*write_inputs(photometry, tmp_path))
    report.make_seeing_profile()

    files = report.files()

    endings = {
        "_measurements.csv": "Calculate relative flux",
        "_measurement_apertures.csv": "Calculate relative flux",
        "_lightcurve.png": "Second exoplanet model fit",
        "_compstar-lightcurves.png": "This notebook, step 6",
        "_seeing-profile.png": "This notebook",
        "_field.png": "This notebook",
        "_field-zoom.png": "This notebook",
        "_WCS.fits.fz": "This notebook",
        "_notes.txt": "This notebook, step 7",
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


@pytest.mark.parametrize(
    "suffix,compress",
    [
        ("", None),
        (".gz", gzip.compress),
        (".bz2", bz2.compress),
        # Compressed, but the name does not say so.
        ("", gzip.compress),
    ],
)
def test_copy_image(photometry, tmp_path, suffix, compress):
    # The report needs the plate-solved image itself, under its report name.
    # That name ends in .fits.fz, so the copy must be a tile-compressed FITS
    # file, much smaller than the image. Its pixels must be those of the
    # chosen image (not turned north up like the field pictures), changed by
    # no more than a small part of the noise, and its header, which holds the
    # sky solution, must be kept. An image that is itself compressed with gzip
    # or bzip2 must give the same copy.
    image_path, *others = write_inputs(photometry, tmp_path)
    # Give the image a noisy sky and 4-byte pixels, as a calibrated image has.
    star, header = fits.getdata(image_path, header=True)
    pixels = (star + fake_sky()).astype("float32")
    fits.writeto(image_path, pixels, header, overwrite=True)
    header = fits.getheader(image_path)
    original = image_path.read_bytes()
    if compress:
        image_path = image_path.rename(image_path.with_name(IMAGE_NAME + suffix))
        image_path.write_bytes(compress(original))
    report = TessReport.from_files(image_path, *others)

    copy = report.copy_image()

    assert copy == report.folder / f"{report.names.base_name}_WCS.fits.fz"
    with fits.open(copy) as hdus:
        assert isinstance(hdus[1], fits.CompImageHDU)
        # The noise of the sky is 10, so this is 5% of the noise.
        np.testing.assert_allclose(hdus[1].data, pixels, atol=0.5)
        for key, value in header.items():
            assert hdus[1].header[key] == value
    assert copy.stat().st_size < len(original) / 2


def test_copy_image_when_the_copy_is_chosen(photometry, tmp_path):
    # On a later visit a student may choose the copy in the report folder as
    # the image. Copying a file onto itself would empty it.
    paths = write_inputs(photometry, tmp_path)
    copy = TessReport.from_files(*paths).copy_image()
    original = copy.read_bytes()

    report = TessReport.from_files(copy, *paths[1:])

    assert report.copy_image() == copy
    assert copy.read_bytes() == original


def night_with_transit(photometry, folder):
    """
    Make a report of a night whose predicted transit is at BJD 2458353.75.

    That is during the night and 10 periods after the epoch, so the
    predicted time is uncertain by 0.001 * sqrt(1 + 10**2) days, 14.47 minutes.
    Star 1, the target, has apertures of 10 and 12 pixels and widths of 6 and 8
    pixels in alternate images; the image has 0.5 arcsec pixels.
    """
    target = photometry["star_id"] == 1
    photometry["aperture"][target] = np.resize([10, 12], target.sum()) * u.pixel
    photometry["width"][target] = np.resize([6, 8], target.sum()) * u.pixel
    paths = write_inputs(photometry, folder)
    write_tic_info(star_coord(photometry), paths[1], epoch=2458353.75 - 30)
    return TessReport.from_files(*paths)


def test_predicted_transit(photometry, tmp_path):
    # The predicted mid-transit time goes in the notes, and its uncertainty
    # turns the minutes early or late into a number of sigma. The uncertainty
    # must grow with the number of periods since the epoch.
    report = night_with_transit(photometry, tmp_path)

    predicted, error = report.predicted_transit()

    assert predicted.tdb.jd == pytest.approx(2458353.75, abs=1e-8)
    assert error.to_value(u.min) == pytest.approx(1440 * 0.001 * np.sqrt(101))


def test_predicted_transit_is_found_from_bjd(photometry, tmp_path):
    # The light curve plot finds the transit nearest the first image from its
    # bjd, so the notes must too. date-obs is 6.6 minutes earlier, which here
    # is on the other side of halfway between two transits.
    paths = write_inputs(photometry, tmp_path)
    period = 0.5 * u.day
    epoch = photometry.bjd.min() - period / 2 - 3 * u.min
    write_tic_info(star_coord(photometry), paths[1], epoch=epoch.jd, period=period)

    predicted, _ = TessReport.from_files(*paths).predicted_transit()

    assert predicted.tdb.jd == pytest.approx((epoch + period).jd, abs=1e-8)


def test_email_subject(photometry, tmp_path):
    # The subject line of the report email has a fixed layout. The TOI number
    # is left to fill in if it is not given. It may be typed with "TOI" before
    # it, and a planet number typed after it is kept as it was typed.
    report = night_with_transit(photometry, tmp_path)

    start = f"TIC {TIC_ID}.01 (TOI-"
    end = ") on UT2018.08.23 from Paul-P-Feder-0.4m in SR"
    for typed in ("5338", "5338.01", "TOI-5338", " toi 5338.01 "):
        assert report.email_subject(typed) == start + "5338.01" + end
    assert report.email_subject("5338.02") == start + "5338.02" + end
    assert report.email_subject("") == start + "[TOI number].01" + end


# What a student might put in the notes form, with made-up names.
NOTES = dict(
    observers="Ann Lee and Sam Roe/Feder",
    coverage="full",
    date="20180823",
    passband="SR",
    direction="late",
    minutes="28",
    tc_error="31",
    depth="18",
    event="event",
    neighbor="",
    aperture="5.5",
    fwhm="3.5",
    predicted_tc="8353.7500",
    measured_tc="8353.7694",
    neb_check="No NEBcheck performed",
)


@pytest.mark.parametrize(
    "changes,expected",
    [
        # The article follows the first word that describes the coverage.
        (dict(coverage="ingress"), " observed an ingress on "),
        (dict(coverage="egress", gapped=True), " observed a gapped egress on "),
        # An event on time has no minutes or sigma.
        (dict(direction="on-time", minutes=""), "detected an on-time 18 ppt event"),
        # A neighbor box with only spaces in it is an empty one.
        (dict(neighbor="  "), 'using an uncontaminated 5.5" target aperture.\n'),
        # A neighbor in the target aperture is described after the aperture.
        (
            dict(neighbor='dT=3.1 neighbor 1" SW', aperture="8.1"),
            'using an 8.1" target aperture that is contaminated with a dT=3.1 '
            'neighbor 1" SW.\n',
        ),
        # "8", "11" and "18" are said with a vowel first.
        (dict(minutes="8", direction="early"), "detected an 8 min (0.26σ) early 18"),
        (dict(minutes="11"), "detected an 11 min (0.35σ) late 18"),
        # Anything left empty is marked, so that it is easy to find and fill in.
        (dict(minutes="", depth=""), "a [minutes] min ([sigma]σ) late [depth] ppt"),
        (dict(observers=" "), "[observers/observatory] observed a full"),
        (dict(coverage=" ", gapped=True), " observed a gapped [coverage] on "),
        (dict(measured_tc=""), "4. Measured Tc = [measured Tc]\n"),
        # Minutes that are not a number are kept, but have no sigma.
        (dict(minutes="about 30"), "an about 30 min ([sigma]σ) late"),
        # With no uncertainty of the prediction there is no sigma.
        (dict(tc_error="0"), "a 28 min ([sigma]σ) late"),
        # A large number of sigma is written out in full.
        (dict(minutes="29", tc_error="0.25"), "a 29 min (120σ) late"),
        # Remarks go in a paragraph of their own at the end.
        (dict(remarks="Clouds at the end. "), "performed\n\nClouds at the end.\n"),
    ],
)
def test_observation_notes_variations(changes, expected):
    # The sentence has to read correctly for the cases that change its wording.
    # The whole text is checked through the form, in the tests of the widgets.
    assert expected in observation_notes(**(NOTES | changes))


@pytest.mark.parametrize(
    "measured,expected",
    [
        # A time may be typed in full, as on the plot's axis, or as its last
        # four digits before the decimal point, as in the notes.
        ("2458353.76", 14.4),
        ("58353.76", 14.4),
        ("8353.74", -14.4),
        # Not a time: there is nothing to compare.
        ("N/A, egress was 12 min early", None),
        ("", None),
    ],
)
def test_minutes_late(measured, expected):
    # The difference between the measured and predicted mid-transit times is
    # the main result of the report, so it is calculated, not read off a plot.
    late = minutes_late(measured, "8353.7500")
    assert late == (expected if expected is None else pytest.approx(expected))
    # The four digits start again at 0000 every 10000 days.
    assert minutes_late("0000.0010", "9999.9990") == pytest.approx(2.88)


@pytest.mark.parametrize(
    "time,expected",
    [
        (2459910.85774, "9910.8577"),
        # The leading zero is kept.
        ("2460525.765", "0525.7650"),
        # Rounding up to the next 10000 days starts again at 0000.
        (2459999.99996, "0000.0000"),
        ("N/A, egress was 12 min early", "N/A, egress was 12 min early"),
    ],
)
def test_short_bjd(time, expected):
    # Times in a report are written with only the last four digits before the
    # decimal point. Text that explains why there is no time is left alone.
    assert short_bjd(time) == expected
