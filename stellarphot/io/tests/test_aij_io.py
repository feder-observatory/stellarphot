import numpy as np
from astropy.coordinates import SkyCoord
from astropy.table import Table
from astropy.utils.data import get_pkg_data_filename

from stellarphot import PhotometryData
from stellarphot.differential_photometry import calc_aij_relative_flux
from stellarphot.io.aij import ApertureAIJ, ApertureFileAIJ, generate_aij_table


def test_aperture_eq():
    ap1 = ApertureAIJ()
    ap2 = ApertureAIJ()
    ap3 = ApertureAIJ()
    ap3.rback1 = 27.0
    assert ap1 == ap2
    assert ap2 == ap3


def test_aperture_file_content():
    # Test that the format of the generated aperture file
    # matches the expected format
    ap = ApertureFileAIJ()
    ref_data = get_pkg_data_filename("data/apertures_as_table.csv")
    ref_table = Table.read(ref_data)

    ap.multiaperture.xapertures = ref_table["x"]

    # AIJ has origin in different place than the reference table.
    ap.multiaperture.yapertures = np.around((4096 - ref_table["y"]), decimals=4)

    ap.multiaperture.raapertures = ref_table["ra"]
    ap.multiaperture.decapertures = ref_table["dec"]

    ap.multiaperture.isrefstar = ref_table["isrefstar"]
    ap.multiaperture.centroidstar = ref_table["centroidstar"]
    ap.multiaperture.isalignstar = ref_table["isalignstar"]

    ap.multiaperture.absmagapertures = ref_table["absmag"]

    ref_aperture_file = get_pkg_data_filename("data/aij-sample-apertures.aperture")

    ref_apertures = ApertureFileAIJ.read(ref_aperture_file)

    assert ref_apertures == ap


def test_aperture_creation_from_table():
    # Check that generating an aperture object from an
    # aperture table gives the right result.

    ref_data = get_pkg_data_filename("data/apertures_as_table.csv")
    ref_table = Table.read(ref_data)

    # Need to create a coord column
    coordinates = SkyCoord(ra=ref_table["ra"], dec=ref_table["dec"], unit="degree")
    ref_table["coord"] = coordinates

    # Delete some columns that are not in the usual aperture table
    del (
        ref_table["ra"],
        ref_table["dec"],
        ref_table["isalignstar"],
        ref_table["centroidstar"],
    )

    # Generate marker names that match those in aperture file
    # Note that the csv reads in the True/False column as text,
    # not as bool.
    ref_table["marker name"] = [
        "APASS comparison" if v == "True" else "TESS Targets"
        for v in ref_table["isrefstar"]
    ]

    del ref_table["isrefstar"]

    ap_info = ApertureAIJ()
    ap_aij = ApertureFileAIJ.from_table(
        ref_table,
        aperture_rad=ap_info.radius,
        inner_annulus=ap_info.rback1,
        outer_annulus=ap_info.rback2,
    )
    ref_aperture_file = get_pkg_data_filename("data/aij-sample-apertures.aperture")

    ref_apertures = ApertureFileAIJ.read(ref_aperture_file)

    assert ref_apertures == ap_aij


def _photometry_with_relative_flux():
    # The package's sample photometry: stars 1, 2, 4, 6, 9, 12, 15 and 18 in
    # two images, with stars 6, 9 and 12 as the comparison stars.
    photometry = PhotometryData.read(
        get_pkg_data_filename(
            "tests/data/test_photometry_data.ecsv", package="stellarphot"
        )
    )
    first_image = photometry[photometry["file"] == photometry["file"][0]]
    comps = first_image[np.isin(first_image["star_id"], [6, 9, 12])]
    return calc_aij_relative_flux(photometry, comps, in_place=False)


# The name generate_aij_table gives to each column of the photometry.
IMAGE_COLUMNS = {
    "airmass": "AIRMASS",
    "bjd": "BJD_TDB",
    "exposure": "EXPOSURE",
    "passband": "FILTER",
    "aperture": "Source_Radius",
    "annulus_inner": "Sky_Rad(min)",
    "annulus_outer": "Sky_Rad(max)",
    "comparison counts": "tot_C_cnts",
    "comparison error": "tot_C_err",
}
STAR_COLUMNS = {
    "xcenter": "X(FITS)",
    "ycenter": "Y(FITS)",
    "aperture_net_cnts": "Source-Sky",
    "aperture_area": "N_Src_Pixels",
    "noise_cnts": "Source_Error",
    "snr": "Source_SNR",
    "sky_per_pix_avg": "Sky/Pixel",
    "annulus_area": "N_Sky_Pixels",
    "fwhm_x": "X-Width",
    "fwhm_y": "Y-Width",
    "width": "Width",
    "relative_flux": "rel_flux",
    "relative_flux_error": "rel_flux_err",
    "relative_flux_snr": "rel_flux_SNR",
}


def check_aij_columns(aij_table, photometry):
    """Compare every column for each image, star 1 and star 9 with the photometry."""
    # The values for an image come from its lowest-numbered star, star 1.
    for star, suffix, names in (
        (1, "", IMAGE_COLUMNS),
        (1, "_T1", STAR_COLUMNS),
        (9, "_C9", STAR_COLUMNS),
    ):
        rows = photometry[photometry["star_id"] == star]
        for old_name, new_name in names.items():
            expected = rows[old_name].jd if old_name == "bjd" else rows[old_name].value
            if old_name in ("xcenter", "ycenter"):
                # FITS pixel numbers start at 1 and stellarphot's at 0.
                expected = expected + 1
            np.testing.assert_array_equal(
                aij_table[new_name + suffix], expected, err_msg=new_name + suffix
            )


def test_generate_aij_table_from_photometry_data(tmp_path):
    # The table must be made from photometry as stellarphot writes it today,
    # whose columns are times, quantities and masked values.
    photometry = _photometry_with_relative_flux()

    aij_table = generate_aij_table(photometry)

    target = photometry[photometry["star_id"] == 1]
    # AstroImageJ cannot open a table with times in any column but this one,
    # which must be first.
    assert aij_table.colnames[0] == "Label"
    assert list(aij_table["Label"]) == list(target["date-obs"].isot)
    check_aij_columns(aij_table, photometry)
    # Only stars 6, 9 and 12 were used as comparison stars.
    star_ids = [1, 2, 4, 6, 9, 12, 15, 18]
    assert [name for name in aij_table.colnames if name.startswith("X(FITS)")] == [
        f"X(FITS)_{'C' if star in (6, 9, 12) else 'T'}{star}" for star in star_ids
    ]

    # The total counts of the comparison stars belong to the image, not a star.
    assert [name for name in aij_table.colnames if name.startswith("tot_C")] == [
        "tot_C_cnts",
        "tot_C_err",
    ]

    # It is written as a plain file of numbers, apart from the times and the
    # filter, with every missing value written as nan.
    aij_table.write(tmp_path / "measurements.csv")
    read_back = Table.read(tmp_path / "measurements.csv")
    text_columns = [n for n in read_back.colnames if read_back[n].dtype.kind != "f"]
    assert text_columns == ["Label", "FILTER"]
    assert not read_back.masked


def test_generate_aij_table_comparison_stars_are_the_recorded_ones():
    # The comparison stars are the ones the photometry says were used for the
    # relative flux, whatever a source list says about them.
    photometry = _photometry_with_relative_flux()
    photometry["used_as_comparison"] = np.isin(photometry["star_id"], [6, 9])

    aij_table = generate_aij_table(photometry)

    assert [name for name in aij_table.colnames if name.startswith("rel_flux_T")] == [
        f"rel_flux_T{star}" for star in (1, 2, 4, 12, 15, 18)
    ]
    assert [name for name in aij_table.colnames if name.startswith("rel_flux_C")] == [
        "rel_flux_C6",
        "rel_flux_C9",
    ]


def test_generate_aij_table_images_with_the_same_time():
    # Two images can carry the same time, for example stacks in two filters.
    # Each must still get its own row.
    photometry = _photometry_with_relative_flux()
    photometry["date-obs"] = photometry["date-obs"][0]

    aij_table = generate_aij_table(photometry)

    assert len(aij_table) == 2
    check_aij_columns(aij_table, photometry)


def test_generate_aij_table_star_missing_from_an_image():
    # A star with no row for an image has NaN there; the other stars and the
    # values that belong to the image are not disturbed.
    photometry = _photometry_with_relative_flux()
    complete = generate_aij_table(photometry)
    second_image = photometry["file"] == photometry["file"][-1]
    missing = second_image & np.isin(photometry["star_id"], [1, 9])

    aij_table = generate_aij_table(photometry[~missing])

    assert aij_table.colnames == complete.colnames
    for name in complete.colnames:
        if name.endswith(("_T1", "_C9")):
            np.testing.assert_array_equal(aij_table[name][0], complete[name][0])
            assert np.isnan(aij_table[name][1])
        elif name == "BJD_TDB":
            # Each star has its own BJD; with star 1 gone the image's comes
            # from star 2.
            star_2 = photometry[photometry["star_id"] == 2]
            np.testing.assert_array_equal(
                aij_table[name], [complete[name][0], star_2["bjd"].jd[1]]
            )
        else:
            np.testing.assert_array_equal(aij_table[name], complete[name])
