from pathlib import Path

import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from astropy.table import Table
from astropy.time import Time
from astropy.utils.exceptions import AstropyUserWarning

from stellarphot import PhotometryData, SourceListData
from stellarphot.conftest import star_coord
from stellarphot.differential_photometry.aij_rel_fluxes import (
    add_relative_flux_column,
    calc_aij_relative_flux,
)
from stellarphot.io.tess import TESS_REPORT_FOLDER

# Camera gain used to build the test photometry, in electron / adu. It is
# not 1 so that mixing up noise in electrons with noise in ADU shows up.
GAIN = 1.5


def _repeat(array, count):
    return np.concatenate([array for _ in range(count)])


def _photometry_table(fluxes, noise_electrons, n_times):
    """
    Make photometry data for several stars measured at several times.

    Parameters
    ----------
    fluxes : `astropy.units.Quantity`
        Net counts of each star, in ADU; the same at every time.

    noise_electrons : `astropy.units.Quantity`
        Noise of each star, in electrons; the same at every time.

    n_times : int
        Number of times (images), 30 seconds apart.

    Returns
    -------
    `stellarphot.PhotometryData`
        Table sorted by time, with star_id running from 1 to the number of
        stars and the noise in ADU (``noise_cnts``) computed with `GAIN`.
    """
    n_stars = len(fluxes)
    times = Time("2018-06-25T01:00:00", format="isot", scale="utc")
    times = times + np.arange(n_times) * 30 * u.second
    times = times.value

    star_ra = 250.0 * u.degree + np.arange(n_stars) * 10 * u.arcmin
    star_dec = np.array([45.0] * n_stars) * u.degree
    noise_cnts = noise_electrons.to_value(u.electron) / GAIN * u.adu
    star_ids = np.arange(1, n_stars + 1, dtype="int")

    raw_table = Table(
        data=[
            np.sort(_repeat(times, n_stars)),
            _repeat(star_ra, n_times),
            _repeat(star_dec, n_times),
            _repeat(fluxes, n_times),
            _repeat(noise_electrons, n_times),
            _repeat(noise_cnts, n_times),
            _repeat(star_ids, n_times),
        ],
        names=[
            "date-obs",
            "ra",
            "dec",
            "aperture_net_cnts",
            "noise_electrons",
            "noise_cnts",
            "star_id",
        ],
        units=[
            None,
            u.degree,
            u.degree,
            u.adu,
            u.electron,
            u.adu,
            None,
        ],
    )

    return PhotometryData(raw_table)


def _raw_photometry_table():
    """
    Generate an input raw photometry table and expected flux ratios
    for use in tests.
    """

    # Ten times and four stars
    n_times = 10
    fluxes = np.array([10000.0, 20000, 30000, 40000]) * u.adu
    errors_electrons = (np.sqrt(fluxes.value) + 50) * u.electron
    # The relative flux error is built from the noise in the same units as
    # the counts, ADU.
    errors = errors_electrons.value / GAIN * u.adu

    # Stars 2, 3 and 4 will be the comparison stars
    comp_stars = np.array([0, 1, 1, 1])
    expected_comp_fluxes = np.sum(fluxes[1:])

    # A comparison star is excluded from its own comparison ensemble, both
    # in the comparison total and in the comparison error, so the expected
    # values are different for each comparison star (see #605).
    comp_flux_offset = -comp_stars * fluxes
    expected_comp_flux_by_star = expected_comp_fluxes + comp_flux_offset
    expected_flux_ratios = fluxes / expected_comp_flux_by_star

    comp_error_total = np.sqrt((errors[1:] ** 2).sum())
    comp_error_by_star = np.sqrt(comp_error_total**2 - comp_stars * errors**2)

    expected_flux_error = (
        fluxes
        / expected_comp_flux_by_star
        * np.sqrt(
            errors**2 / fluxes**2
            + comp_error_by_star**2 / expected_comp_flux_by_star**2
        )
    )

    photom = _photometry_table(fluxes, errors_electrons, n_times)
    # MAKE SURE to return photom, not raw_table, below to trigger the bug
    # https://github.com/feder-observatory/stellarphot/issues/421
    # in which, it turns out, QTable columns with units cannot be aggregated.
    return expected_flux_ratios, expected_flux_error, photom, photom[1:4]


@pytest.mark.parametrize("comp_ra_dec_have_units", [True, False])
@pytest.mark.parametrize("star_ra_dec_have_units", [True, False])
@pytest.mark.parametrize("in_place", [True, False])
def test_relative_flux_calculation(
    in_place, star_ra_dec_have_units, comp_ra_dec_have_units
):
    # In addition to checking the flux calculation values, this is also a regression
    # test for #421.
    expected_flux, expected_error, input_table, comp_star = _raw_photometry_table()

    # Try doing it all at once
    n_times = len(np.unique(input_table["date-obs"]))
    all_expected_flux = _repeat(expected_flux, n_times)
    all_expected_error = _repeat(expected_error, n_times)

    if not star_ra_dec_have_units:
        input_table["ra"] = input_table["ra"].data
        input_table["dec"] = input_table["dec"].data

    if not comp_ra_dec_have_units:
        comp_star["ra"] = comp_star["ra"].data
        comp_star["dec"] = comp_star["dec"].data

    output_table = calc_aij_relative_flux(input_table, comp_star, in_place=in_place)
    output_flux = output_table["relative_flux"]
    output_error = output_table["relative_flux_error"]

    np.testing.assert_allclose(output_flux, all_expected_flux)
    np.testing.assert_allclose(output_error, all_expected_error)
    # Stars 2, 3 and 4 are the comparison stars.
    np.testing.assert_array_equal(
        output_table["used_as_comparison"], output_table["star_id"] != 1
    )
    if in_place:
        assert "relative_flux" in input_table.colnames
    else:
        assert "relative_flux" not in input_table.colnames


@pytest.mark.parametrize(
    "bad_thing, reason",
    [
        ("RA", "more than 1.2 arcsec from its position in the list in 1 of 10 images"),
        ("NaN", "counts are NaN in 1 of 10 images"),
        ("missing", "not measured in 1 of 10 images"),
    ],
)
def test_bad_comp_star(bad_thing, reason):
    expected_flux, expected_error, input_table, comp_star = _raw_photometry_table()
    # We'll do modify the "bad" property for the last star in the last
    # image.

    # First, let's sort so the row we want to modify is the last one
    input_table.sort(["date-obs", "star_id"])

    # Force a copy of this row so we have access to the original values
    last_one = Table(input_table[-1])

    if bad_thing == "RA":
        # "Jiggle" one of the stars by moving it by a few arcsec in one image.
        coord_inp = SkyCoord(
            ra=last_one["ra"][0], dec=last_one["dec"][0], unit=u.degree
        )
        coord_bad_ra = coord_inp.ra + 3 * u.arcsecond
        input_table["ra"][-1] = coord_bad_ra
    elif bad_thing == "NaN":
        input_table["aperture_net_cnts"][-1] = np.nan
    elif bad_thing == "missing":
        input_table.remove_row(-1)

    # The star is left out of every image. That must not happen silently:
    # there is one warning that names the star and gives only what is wrong
    # with it, and a column that says which stars were used.
    with pytest.warns(UserWarning) as warned:
        output_table = calc_aij_relative_flux(input_table, comp_star, in_place=False)

    assert len(warned) == 1
    assert str(warned[0].message).splitlines() == [
        "Comparison stars left out of the relative flux, in every image: "
        "1 of the 3 in the list",
        f"  star 4: {reason}",
    ]
    np.testing.assert_array_equal(
        output_table["used_as_comparison"], np.isin(output_table["star_id"], [2, 3])
    )

    old_total_flux = comp_star["aperture_net_cnts"].sum()
    new_flux = old_total_flux - last_one["aperture_net_cnts"]
    # This works for target stars, i.e. those never in comparison set
    new_expected_flux = old_total_flux / new_flux * expected_flux

    # Oh wow, this is terrible....
    # Need to manually calculate for the only two that are still in comparison
    new_expected_flux[1] = (
        comp_star["aperture_net_cnts"][0] / comp_star["aperture_net_cnts"][1]
    )
    new_expected_flux[2] = (
        comp_star["aperture_net_cnts"][1] / comp_star["aperture_net_cnts"][0]
    )

    new_expected_flux[3] = expected_flux[3]
    if bad_thing == "NaN":
        new_expected_flux[3] = np.nan

    comparison_start = -4 if bad_thing != "missing" else -3
    np.testing.assert_allclose(
        new_expected_flux[:-comparison_start],
        output_table["relative_flux"][comparison_start:],
    )


def test_many_left_out_comp_stars_are_counted_not_named():
    # A line for each of dozens of stars is of no use to the reader, so above
    # 10 stars the warning gives the number of stars for each reason.
    n_stars = 14
    fluxes = np.arange(1, n_stars + 1) * 10000.0 * u.adu
    input_table = _photometry_table(fluxes, np.sqrt(fluxes.value) * u.electron, 2)
    # Every star but the first is in the list. The first entry is moved a
    # degree north, to be a star that is not in the photometry.
    comp_star = Table(input_table["ra", "dec"][:n_stars], copy=True)
    comp_star["dec"][0] += 1

    # In the second image stars 4 to 12 have no counts and stars 13 and 14
    # are not measured.
    second_image = np.arange(len(input_table)) >= n_stars
    star_id = input_table["star_id"]
    input_table["aperture_net_cnts"][second_image & (star_id >= 4)] = np.nan
    input_table.remove_rows(np.flatnonzero(second_image & (star_id >= 13)))

    with pytest.warns(UserWarning) as warned:
        output = calc_aij_relative_flux(input_table, comp_star, in_place=False)

    assert len(warned) == 1
    assert str(warned[0].message).splitlines() == [
        "Comparison stars left out of the relative flux, in every image: "
        "12 of the 14 in the list",
        "  2 stars: not measured in some image",
        "  9 stars: counts are NaN in some image",
        "  1 star: not in the photometry",
    ]
    np.testing.assert_array_equal(
        output["used_as_comparison"], np.isin(output["star_id"], [2, 3])
    )


def test_comp_star_not_in_photometry_is_reported():
    # A comparison star of the list that is not in the photometry at all
    # cannot be named by its star_id, but it is counted in the warning.
    _, _, input_table, comp_star = _raw_photometry_table()
    # One more star in the list, a degree from the first.
    ra = comp_star["ra"].to_value(u.degree)
    dec = comp_star["dec"].to_value(u.degree)
    comp_star = Table({"ra": [*ra, ra[0] + 1], "dec": [*dec, dec[0]]})

    with pytest.warns(UserWarning) as warned:
        output = calc_aij_relative_flux(input_table, comp_star, in_place=False)

    assert len(warned) == 1
    assert str(warned[0].message).splitlines() == [
        "Comparison stars left out of the relative flux, in every image: "
        "1 of the 4 in the list",
        "  1 star: not in the photometry",
    ]
    np.testing.assert_array_equal(output["used_as_comparison"], output["star_id"] != 1)


def test_comp_star_error_uses_self_excluded_ensemble():
    # Regression test for #605 -- the error of a comparison star must be
    # computed against the same ensemble as its relative flux, that is, with
    # the star itself excluded from both the comparison total counts and the
    # comparison error added in quadrature. Previously the error used the
    # full ensemble even though the flux excluded the star itself.
    _, _, input_table, comp_star = _raw_photometry_table()

    output = calc_aij_relative_flux(input_table, comp_star, in_place=False)

    # Hand-computed expectation for star 2, a comparison star whose
    # comparison ensemble is stars 3 and 4. These values match the ones
    # in _raw_photometry_table; the noise is in ADU, like the counts.
    flux_2 = 20000.0
    error_2 = (np.sqrt(flux_2) + 50) / GAIN
    comp_total = 30000.0 + 40000.0
    comp_error = (
        np.sqrt((np.sqrt(30000.0) + 50) ** 2 + (np.sqrt(40000.0) + 50) ** 2) / GAIN
    )
    expected_error_2 = (
        flux_2
        / comp_total
        * np.sqrt((error_2 / flux_2) ** 2 + (comp_error / comp_total) ** 2)
    )

    star_2 = output["star_id"] == 2
    np.testing.assert_allclose(
        output["relative_flux_error"][star_2].to_value(u.dimensionless_unscaled),
        expected_error_2,
    )
    # The SNR should be consistent with the flux and error columns.
    np.testing.assert_allclose(
        output["relative_flux_snr"][star_2],
        (output["relative_flux"][star_2] / output["relative_flux_error"][star_2]),
    )


def test_relative_flux_error_matches_target_snr():
    # Regression test for #780 -- the relative flux error was built from the
    # noise in electrons divided by counts in ADU, so it had unit
    # electron / adu and was too large by the camera gain. With comparison
    # stars so bright that they add almost no noise, the fractional error of
    # the target's relative flux should be one over the target's own
    # signal-to-noise ratio.
    counts = np.array([10000.0, 4e6, 5e6, 6e6]) * u.adu  # star 1 is the target
    # Pure photon noise, in electrons
    noise_electrons = np.sqrt(GAIN * counts.value) * u.electron
    # Signal-to-noise ratio as single_image_photometry computes it
    snr = GAIN * counts.value / noise_electrons.value

    photom = _photometry_table(counts, noise_electrons, n_times=3)
    output = calc_aij_relative_flux(photom, photom[1:4], in_place=False)

    assert output["relative_flux_error"].unit.is_equivalent(u.dimensionless_unscaled)

    target = output["star_id"] == 1
    fractional_error = (
        output["relative_flux_error"][target] / output["relative_flux"][target]
    )
    # The comparison stars change the fractional error by about 0.03%.
    np.testing.assert_allclose(
        fractional_error.to_value(u.dimensionless_unscaled), 1 / snr[0], rtol=1e-3
    )
    np.testing.assert_allclose(
        output["relative_flux_snr"][target].to_value(u.dimensionless_unscaled),
        snr[0],
        rtol=1e-3,
    )


def test_comp_star_with_zero_flux_is_counted():
    # Regression test for #605 -- exactly zero net counts is a legitimate
    # measured value (net counts can even be negative after sky subtraction).
    # The per-image consistency check used np.count_nonzero, so a comparison
    # star with exactly zero flux in one image was miscounted as a missing
    # star, raising a misleading "Different number of stars in comparison
    # sets" error.
    _, _, input_table, comp_star = _raw_photometry_table()
    input_table.sort(["date-obs", "star_id"])

    # Star 4, a comparison star, has exactly zero net counts in the
    # last image.
    input_table["aperture_net_cnts"][-1] = 0.0

    output = calc_aij_relative_flux(input_table, comp_star, in_place=False)

    # In the last image the comparison total is 20000 + 30000 + 0.
    last_image = output["date-obs"] == np.unique(output["date-obs"])[-1]
    target_star = last_image & (output["star_id"] == 1)
    zero_flux_comp = last_image & (output["star_id"] == 4)

    np.testing.assert_allclose(output["relative_flux"][target_star], 10000.0 / 50000.0)
    np.testing.assert_allclose(output["relative_flux"][zero_flux_comp], 0.0)
    # The error should be finite everywhere, including the zero-flux row.
    assert np.all(np.isfinite(output["relative_flux_error"]))


def test_no_matching_comp_stars_raises_error():
    # Regression test for #590 -- if none of the comparison stars match
    # the positions in the photometry data the result used to be a silent
    # "success" in which the comparison counts were set to 1, i.e. the
    # relative flux was just the net counts. It should raise an error instead.
    _, _, input_table, comp_star = _raw_photometry_table()

    # Shift the comparison star positions by a degree so that none of them
    # match the positions in the photometry table.
    comp_star["ra"] = comp_star["ra"] + 1 * u.degree

    with pytest.raises(RuntimeError, match="No comparison stars"):
        calc_aij_relative_flux(input_table, comp_star, in_place=False)


def test_comp_stars_missing_at_one_time_raises_error():
    # Related to #590 -- if the comparison stars have no valid data at one
    # (or more) of the times, they are excluded as comparison stars at every
    # time. The error in that case should explain that, rather than say that
    # no comparison star positions matched, since the positions match just
    # fine at the other times.
    _, _, input_table, comp_star = _raw_photometry_table()
    input_table.sort(["date-obs", "star_id"])

    # Remove the comparison stars (stars 2, 3 and 4) from the last time,
    # keeping the target star at that time and all of the comparison stars
    # at the other times.
    last_time = np.unique(input_table["date-obs"])[-1]
    comps_at_last_time = (input_table["date-obs"] == last_time) & (
        input_table["star_id"] != 1
    )
    input_table = input_table[~comps_at_last_time]

    with pytest.raises(RuntimeError, match="one or more times"):
        calc_aij_relative_flux(input_table, comp_star, in_place=False)


def test_photometry_in_a_plain_table_raises_error():
    # A plain table carries its units as labels only, so the calculation used
    # to stop part way through with an error about units.
    _, _, input_table, comp_star = _raw_photometry_table()

    with pytest.raises(TypeError, match="must be a PhotometryData, not a Table"):
        calc_aij_relative_flux(Table(input_table), comp_star, in_place=False)


def test_images_with_the_same_time_are_kept_apart():
    # Two images can carry the same time, for example stacks in two filters.
    # They are told apart by their file names, so the comparison counts of
    # one must not be added to those of the other.
    fluxes = np.array([10000.0, 20000, 30000]) * u.adu
    star_data = _photometry_table(fluxes, np.sqrt(fluxes.value) * u.electron, 2)
    # The file names are not in the order of the rows, and every star is
    # twice as bright and three times as noisy in the second image, so that
    # each image must get its own total and its own error.
    star_data["file"] = np.repeat(["b.fit", "a.fit"], len(fluxes))
    star_data["aperture_net_cnts"][len(fluxes) :] *= 2
    star_data["noise_cnts"][len(fluxes) :] *= 3
    star_data["date-obs"] = star_data["date-obs"][0]
    # Stars 2 and 3 are the comparison stars.
    comp_stars = star_data[1:3]

    output = calc_aij_relative_flux(star_data, comp_stars, in_place=False)

    np.testing.assert_allclose(
        output["comparison counts"].value, np.repeat([50000, 100000], len(fluxes))
    )
    # The error of a total is the errors of stars 2 and 3 added in quadrature.
    first_error = np.sqrt(20000 + 30000) / GAIN
    np.testing.assert_allclose(
        output["comparison error"].value,
        np.repeat([first_error, 3 * first_error], len(fluxes)),
    )
    np.testing.assert_allclose(
        output["relative_flux"][output["star_id"] == 1], 10000 / (20000 + 30000)
    )


def _run_add_relative_flux_column(phot_data, not_listed=(), tic_info_file=None):
    """
    Run `add_relative_flux_column` on photometry data and read the result.

    Parameters
    ----------
    phot_data : `stellarphot.PhotometryData`
        Photometry to add relative flux to. Every star but the one with the
        lowest ``star_id`` is used as a comparison star.

    not_listed : iterable of int, optional
        The ``star_id`` of each star to leave out of the source list.

    tic_info_file : `pathlib.Path`, optional
        TIC info file to pass on.

    Returns
    -------
    `stellarphot.PhotometryData`
        The table read back from the output file.

    Notes
    -----
    Files are written to the current working directory, so tests that use this
    should also use the ``change_to_tmp_dir`` fixture.
    """
    phot_file = Path("photometry.ecsv")
    phot_data.write(phot_file)

    # Make a source list from the photometry data itself so that the
    # comparison star coordinates are guaranteed to match.
    comp_ids = sorted(set(phot_data["star_id"]))[1:]
    marker_name = [
        "APASS comparison" if star_id in comp_ids else "TESS Targets"
        for star_id in phot_data["star_id"]
    ]
    source_table = Table(
        {
            "star_id": phot_data["star_id"],
            "ra": phot_data["ra"],
            "dec": phot_data["dec"],
            "xcenter": phot_data["xcenter"],
            "ycenter": phot_data["ycenter"],
            "marker name": marker_name,
        }
    )
    source_table = source_table[~np.isin(source_table["star_id"], not_listed)]
    source_list = SourceListData(input_data=source_table)
    source_list_file = Path("source_list.ecsv")
    source_list.write(source_list_file)

    add_relative_flux_column(
        phot_file, source_list_file, verbose=True, tic_info_file=tic_info_file
    )

    output_file = Path("photometry-relative-flux.ecsv")
    assert output_file.exists()
    return PhotometryData.read(output_file)


@pytest.mark.usefixtures("change_to_tmp_dir")
def test_add_relative_flux_column_missing_exposure(simple_photometry_data):
    # A row without an exposure has no BJD. It must not get a made-up one.
    phot_data = simple_photometry_data
    expected = phot_data["bjd"].jd
    del phot_data["bjd"]
    phot_data["exposure"][1] = np.nan

    with pytest.warns(AstropyUserWarning, match="BJD could not be computed for 1 of"):
        bjd = _run_add_relative_flux_column(phot_data)["bjd"]

    has_bjd = np.arange(len(phot_data)) != 1
    np.testing.assert_array_equal(bjd.mask, ~has_bjd)
    # The BJD is for the middle of the field, so it can differ by a second.
    np.testing.assert_allclose(
        bjd[has_bjd].unmasked.jd, expected[has_bjd], rtol=0, atol=1 / 86400
    )


@pytest.mark.usefixtures("change_to_tmp_dir")
@pytest.mark.parametrize("bjd_already_present", [True, False])
def test_add_relative_flux_column(simple_photometry_data, bjd_already_present):
    # With bjd_already_present this is a regression test for #597 --
    # add_relative_flux_column used to raise a NameError when the input
    # photometry data already had a bjd column, because the grouped table was
    # only created when the column was missing. Without it, the bjd column
    # should be computed and added to the output.
    phot_data = simple_photometry_data

    # The test data already has a bjd column, which triggered #597.
    assert "bjd" in phot_data.colnames
    if not bjd_already_present:
        del phot_data["bjd"]

    output_data = _run_add_relative_flux_column(phot_data)

    assert "bjd" in output_data.colnames
    assert np.all(np.isfinite(output_data["bjd"].jd))
    assert "relative_flux" in output_data.colnames
    assert np.all(np.isfinite(output_data["relative_flux"]))
    assert np.all(output_data["relative_flux"] > 0)


@pytest.mark.usefixtures("change_to_tmp_dir")
def test_add_relative_flux_column_bjd_across_ra_zero(simple_photometry_data):
    # The BJD is computed at the center of the field. When the stars are on
    # both sides of RA 0 the plain mean of their RAs is on the other side of
    # the sky, which put the BJD off by minutes.
    phot_data = simple_photometry_data
    middle = (phot_data["ra"].min() + phot_data["ra"].max()) / 2
    phot_data["ra"] = (phot_data["ra"] - middle) % (360 * u.degree)
    assert phot_data["ra"].min() < 1 * u.degree
    assert phot_data["ra"].max() > 359 * u.degree

    # With no coordinates given, each star's own position is used.
    phot_data.add_bjd_col()
    expected = {row["star_id"]: row["bjd"].jd for row in phot_data}
    del phot_data["bjd"]

    output_data = _run_add_relative_flux_column(phot_data)

    expected_bjd = [expected[star_id] for star_id in output_data["star_id"]]
    # The stars are within half a degree of the center, so their own light
    # travel times are within a few seconds of the one for the center.
    np.testing.assert_allclose(
        (output_data["bjd"].jd - expected_bjd) * 86400, 0, atol=5
    )


@pytest.mark.usefixtures("change_to_tmp_dir")
def test_add_relative_flux_column_prints_left_out_stars(simple_photometry_data, capsys):
    # The notebook shows what is printed, so a comparison star that is left
    # out is printed, and is not only a warning.
    phot_data = simple_photometry_data
    phot_data["aperture_net_cnts"][phot_data["star_id"] == 12] = np.nan

    output_data = _run_add_relative_flux_column(phot_data)

    printed = capsys.readouterr().out
    assert "left out of the relative flux, in every image: 1 of the 3" in printed
    assert "star 12: counts are NaN in 1 of 1 images" in printed

    np.testing.assert_array_equal(
        output_data["used_as_comparison"], np.isin(output_data["star_id"], [6, 9])
    )


@pytest.mark.usefixtures("change_to_tmp_dir")
def test_add_relative_flux_column_records_marker_names(simple_photometry_data):
    # The source list label of each star is in the output file, and is empty
    # for a star that is not in the list. No TIC info file is needed.
    # Reading the file turns the empty label into a masked value.
    output_data = _run_add_relative_flux_column(simple_photometry_data, not_listed=[9])

    assert list(output_data["star_id"]) == [1, 6, 9, 12]
    assert list(np.ma.filled(output_data["marker name"], "")) == [
        "TESS Targets",
        "APASS comparison",
        "",
        "APASS comparison",
    ]
    assert not Path(TESS_REPORT_FOLDER).exists()


def _write_tic_info(toi):
    """Write TESS information to a TIC info file and return its path."""
    tic_info_file = Path("TIC-237205154-info.json")
    tic_info_file.write_text(toi.model_dump_json())
    return tic_info_file


@pytest.mark.usefixtures("change_to_tmp_dir")
def test_add_relative_flux_column_writes_tess_files(
    simple_photometry_data, capsys, make_toi
):
    # Start-to-finish check of tic_info_file: both TESS files are written beside
    # the relative flux file and named together on one line of the output, and the
    # measurements file has target and comparison columns.
    phot_data = simple_photometry_data
    # The input has no BJD, to show that the TESS files are written after the
    # function adds it; the last assert checks every BJD_TDB is a finite number.
    del phot_data["bjd"]
    tic_info_file = _write_tic_info(make_toi(star_coord(phot_data, 1)))

    _run_add_relative_flux_column(phot_data, tic_info_file=tic_info_file)

    written = sorted(path.name for path in Path(TESS_REPORT_FOLDER).iterdir())
    assert len(written) == 2
    assert written[0].endswith("_measurement_apertures.csv")
    assert written[1].endswith("_measurements.csv")
    printed = capsys.readouterr().out.splitlines()
    assert sum(all(name in line for name in written) for line in printed) == 1
    measurements = Table.read(Path(TESS_REPORT_FOLDER) / written[1])
    assert {"rel_flux_T1", "rel_flux_C6"} < set(measurements.colnames)
    assert np.all(np.isfinite(measurements["BJD_TDB"]))


@pytest.mark.usefixtures("change_to_tmp_dir")
@pytest.mark.parametrize(
    "problem, message",
    [
        ("not star 1", "is star 6, not star 1"),
        ("wrong file", "settings.json is not a TIC info file"),
    ],
)
def test_add_relative_flux_column_says_why_no_tess_files(
    simple_photometry_data, problem, message, capsys, make_toi
):
    # The relative flux file is written even if the TESS files cannot be;
    # _run_add_relative_flux_column checks that it is there.
    if problem == "wrong file":
        tic_info_file = Path("settings.json")
        tic_info_file.write_text('{"camera": "a camera"}')
    else:
        tic_info_file = _write_tic_info(make_toi(star_coord(simple_photometry_data, 6)))

    _run_add_relative_flux_column(simple_photometry_data, tic_info_file=tic_info_file)

    printed = capsys.readouterr().out
    assert "The TESS files were not written" in printed
    assert message in printed
    assert not Path(TESS_REPORT_FOLDER).exists()
