import warnings
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.table import Table
from astropy.time import Time
from pydantic import ValidationError

from stellarphot import PhotometryData, SourceListData
from stellarphot.utils.magnitude_transforms import _observed_field

__all__ = ["add_in_quadrature", "calc_aij_relative_flux", "add_relative_flux_column"]


def add_in_quadrature(array):
    """
    Add an array of numbers in quadrature.
    """
    return np.sqrt((array**2).sum())


# The most comparison stars that the warning about stars left out names.
MAX_STARS_NAMED = 10

# A star in the photometry and a star in a source list are the same star if
# they are closer than this.
SAME_STAR_LIMIT = 1.2 * u.arcsec


def _number_images(photometry):
    """
    Tell the images of a photometry table apart.

    Parameters
    ----------
    photometry : `stellarphot.PhotometryData`
        Photometry of one or more images.

    Returns
    -------
    first_row : `numpy.ndarray` of int
        The first row of each image, with the images in order of time.

    image : `numpy.ndarray` of int
        The image of each row of the photometry, as an index into
        ``first_row``.

    Notes
    -----
    The time alone is not enough: stacked images in different filters can
    carry the same time. Without a ``file`` column, the time alone is used.
    """
    time = Time(photometry["date-obs"])
    keys = [time.jd1, time.jd2]
    if "file" in photometry.colnames:
        keys.append(np.asarray(photometry["file"]).astype(str))
    _, first_row, image = np.unique(
        np.rec.fromarrays(keys), return_index=True, return_inverse=True
    )
    return first_row, image


def _left_out_message(star_ids, n_images, counts, matched, used, n_listed, n_absent):
    """
    Say which comparison stars of the list were left out, and why.

    Parameters
    ----------
    star_ids : `numpy.ndarray`
        The star of each row of the photometry.

    n_images : int
        Number of images in the photometry.

    counts : `numpy.ndarray`
        Net counts of each row.

    matched : `numpy.ndarray` of bool
        Whether each row is at the position of a comparison star of the list.

    used : `numpy.ndarray` of bool
        Whether each row is of a comparison star that was used.

    n_listed : int
        Number of comparison stars in the list.

    n_absent : int
        Number of comparison stars in the list that are not in the photometry.

    Returns
    -------
    str
        The message, or "" if no star was left out. It has a line for each
        star if there are `MAX_STARS_NAMED` or fewer to name, and otherwise a
        line for each reason, with the number of stars.

    Notes
    -----
    A list of every star in the field can lose dozens of them, and a line for
    each is of no use to the reader. A short list was chosen star by star, so
    there the name of the star is what the reader needs.
    """
    problems = {}
    for star in sorted(set(star_ids[matched]) - set(star_ids[used])):
        rows = star_ids == star
        no_counts = np.isnan(counts[rows])
        # A star with no counts usually has no position either.
        problems[star] = {
            "not measured in": n_images - rows.sum(),
            "counts are NaN in": no_counts.sum(),
            f"more than {SAME_STAR_LIMIT} from its position in the list in": np.sum(
                ~matched[rows] & ~no_counts
            ),
        }
    if not problems and not n_absent:
        return ""

    def stars(number):
        return f"  {number} star{'s' if number > 1 else ''}: "

    if len(problems) <= MAX_STARS_NAMED:
        lines = [
            f"  star {star}: "
            + "; ".join(
                f"{problem} {number} of {n_images} images"
                for problem, number in of_star.items()
                if number > 0
            )
            for star, of_star in problems.items()
        ]
    else:
        # A star with two things wrong is counted for both.
        n_stars = {
            problem: sum(of_star[problem] > 0 for of_star in problems.values())
            for problem in next(iter(problems.values()))
        }
        lines = [
            f"{stars(number)}{problem} some image"
            for problem, number in n_stars.items()
            if number > 0
        ]
    # A star of the list that is not in the photometry has no star_id here.
    if n_absent:
        lines.append(f"{stars(n_absent)}not in the photometry")
    return "\n".join(
        [
            "Comparison stars left out of the relative flux, in every image: "
            f"{len(problems) + n_absent} of the {n_listed} in the list",
            *lines,
        ]
    )


def calc_aij_relative_flux(
    star_data,
    comp_stars,
    in_place=True,
    coord_column=None,
    star_id_column="star_id",
    counts_column_name="aperture_net_cnts",
):
    """
    Calculate AstroImageJ-style flux ratios.

    Parameters
    ----------

    star_data : 'stellarphot.PhotometryData'
        Photometry data from one or more images.

    comp_stars : '~astropy.table.Table'
        Table of comparison stars in the field. Must contain a column
        called ``ra`` and a column called ``dec``. Not all of them are
        necessarily used; see Notes.

    in_place : bool,  optional
        If ``True``, add new columns to input table. Otherwise, return
        new table with those columns added.

    coord_column : str,  optional
        If provided, use this column to match comparison stars to coordinates.
        If not provided, the coordinates are generated with SkyCoord.

    counts_column_name : str,  optional
        If provided, use this column to find counts.

    star_id_column : str,  optional
        Name of the column that provides a unique identifier for each
        comparison star.

    Returns
    -------

    `stellarphot.PhotometryData` or None
        The return type depends on the value of ``in_place``. If it is
        ``False``, then the new columns are returned as a separate table,
        otherwise the columns are simply added to the input table. The
        column ``used_as_comparison`` is ``True`` in the rows of the
        comparison stars that were used.

    Raises
    ------
    TypeError
        If ``star_data`` is not a `stellarphot.PhotometryData`.

    Warns
    -----
    UserWarning
        If a comparison star in ``comp_stars`` is left out. The message names
        each star and says why, or gives the number of stars for each reason
        if there are more than 10 to name.

    Notes
    -----
    A comparison star is left out of every image if, in any one image, it
    is not measured, its net counts are ``NaN``, or its position is more than
    ``SAME_STAR_LIMIT`` from its position in ``comp_stars``. The comparison
    stars must be the same in every image, because the total of their counts
    would otherwise jump from one image to the next.

    Images are told apart by their ``date-obs`` and, if the photometry has a
    ``file`` column, their file name.

    The errors are computed from the ``noise_cnts`` column, which must be in
    the same units as the counts, so that ``relative_flux_error`` has no
    units.
    """
    if not isinstance(star_data, PhotometryData):
        raise TypeError(
            f"star_data must be a PhotometryData, not a {type(star_data).__name__}. "
            "Read the photometry file with PhotometryData.read."
        )

    # Match comparison star list to instrumental magnitude information
    if star_data["ra"].unit is None:
        unit = "degree"
    else:
        # Pulled this from the source code -- None is ok but need
        # to match the number of coordinates.
        unit = [None, None]

    star_data_coords = SkyCoord(ra=star_data["ra"], dec=star_data["dec"], unit=unit)

    if coord_column is not None:
        comp_coords = comp_stars[coord_column]
    else:
        if comp_stars["ra"].unit is None:
            unit = "degree"
        else:
            # Pulled this from the source code -- None is ok but need
            # to match the number of coordinates.
            unit = [None, None]
        comp_coords = SkyCoord(ra=comp_stars["ra"], dec=comp_stars["dec"], unit=unit)

    # Check for matches of stars in star data to the stars in comp_stars
    # and eliminate as comps any stars for which the separation is bigger
    # than SAME_STAR_LIMIT in any of the frames.
    index, d2d, _ = star_data_coords.match_to_catalog_sky(comp_coords)

    # Not sure this is really close enough for a good match...
    good = d2d < SAME_STAR_LIMIT
    # Before any comparison star is left out
    matched = good.copy()

    if not np.any(good):
        raise RuntimeError(
            "No comparison stars matched the positions in the photometry "
            "data, so relative flux cannot be calculated. Check that the "
            "comparison star coordinates are correct."
        )

    check_for_bad = Table(
        data=[star_data[star_id_column].data, good], names=["star_id", "good"]
    )
    check_for_bad = check_for_bad.group_by("star_id")
    is_all_good = check_for_bad.groups.aggregate(np.all)

    bad_comps = set(is_all_good["star_id"][~is_all_good["good"]])

    # Check for comps that are only in some of the images
    _, image = _number_images(star_data)
    ids = star_data[star_id_column]
    good_ids = set.intersection(*(set(ids[image == i]) for i in set(image)))
    bad_comps_missing = set(is_all_good["star_id"]) - good_ids
    bad_comps = bad_comps | bad_comps_missing

    # Check whether any of the comp stars have NaN values and,
    # if they do, exclude them from the comp set.
    check_for_nan = Table(
        data=[star_data[star_id_column].data, star_data[counts_column_name].data],
        names=["star_id", "net_counts"],
    )
    check_for_nan = check_for_nan.group_by("star_id")
    check_for_nan["good"] = ~np.isnan(check_for_nan["net_counts"])
    is_all_good = check_for_nan.groups.aggregate(np.all)

    bad_comps = bad_comps | set(is_all_good["star_id"][~is_all_good["good"]])

    for comp in bad_comps:
        this_comp = star_data[star_id_column] == comp
        good[this_comp] = False

    # Every time in the input data must have at least one comparison star;
    # otherwise the comparison counts at the times with no comparison stars
    # would silently be set to 1. Note that a comparison star that is bad at
    # any one time is excluded as a comparison star at every time, so this
    # also catches the case in which every comparison star has been
    # excluded.
    if set(image) - set(image[good]):
        raise RuntimeError(
            "There are one or more times in the photometry data at which "
            "none of the comparison stars has valid data, so relative flux "
            "cannot be calculated. A comparison star is excluded from every "
            "time if it is missing, has NaN counts, or has a mismatched "
            "position at even one time."
        )

    left_out = _left_out_message(
        np.asarray(star_data[star_id_column]),
        len(set(image)),
        np.asarray(star_data[counts_column_name].value),
        matched,
        good,
        len(comp_coords),
        len(comp_coords) - len(set(index[matched])),
    )
    if left_out:
        warnings.warn(left_out, stacklevel=2)

    # The noise must be in the same units as the counts so that the relative
    # flux error has no units. Photometry made by stellarphot has noise_cnts
    # in the same units as aperture_net_cnts; noise_electrons is larger by
    # the gain.
    error_column_name = "noise_cnts"
    # Calculate comp star counts for each time

    # Make a small table with just counts and errors for all of the comparison
    # stars.

    comp_fluxes = star_data[counts_column_name, error_column_name][good]
    # Convert comp_fluxes to a regular Table, not a QTable, to work around
    # https://github.com/astropy/astropy/issues/10944
    # in which it was reported that QTable columns with units cannot be aggregated.

    comp_fluxes = Table(comp_fluxes)

    # Check whether any of the columns are masked, but with no masked values,
    # and convert to regular column...eventually

    comp_fluxes = comp_fluxes.group_by(image[good])
    comp_totals = comp_fluxes.groups.aggregate(np.sum)[counts_column_name]
    # Count the comparison stars in each image by counting the rows in each
    # group. Counting nonzero fluxes would be wrong here -- exactly zero net
    # counts is a legitimate measured value (net counts can even be negative
    # after sky subtraction) and must not be mistaken for a missing star.
    comp_num_stars = np.diff(comp_fluxes.groups.indices)
    comp_errors = comp_fluxes.groups.aggregate(add_in_quadrature)[error_column_name]

    if len(set(comp_num_stars)) > 1:
        raise RuntimeError("Different number of stars in comparison sets")

    # Every image has a comparison star, so the groups are the images in the
    # order of their numbers, and the image of a row picks out its total.
    comp_total_vector = (
        np.asarray(comp_totals)[image] * star_data[counts_column_name].unit
    )
    comp_error_vector = (
        np.asarray(comp_errors)[image] * star_data[error_column_name].unit
    )

    # Calculate relative flux for every star

    # Have to remove the flux of the star if the star is a comparison
    # star.
    # Use the .value below so that we can set the array to 1 and multiply
    # by it without affecting units of the result.
    is_comp = np.zeros_like(star_data[counts_column_name]).value
    is_comp[good] = 1
    flux_offset = -star_data[counts_column_name] * is_comp

    # A comparison star is excluded from its own comparison ensemble: its
    # flux is removed from the comparison total (via flux_offset) and its
    # error is removed from the comparison error, so that the relative flux
    # and its error are computed against the same ensemble.
    comp_total_used = comp_total_vector + flux_offset
    # Clip protects against tiny negative values from floating point
    # roundoff when a single comparison star dominates the ensemble error.
    comp_error_used = np.sqrt(
        np.clip(
            comp_error_vector**2 - (star_data[error_column_name] * is_comp) ** 2,
            0,
            None,
        )
    )

    relative_flux = star_data[counts_column_name] / comp_total_used
    relative_flux = relative_flux.flatten()

    # This is the usual error propagation for a ratio, written to avoid
    # dividing by the star's counts so that a star with exactly zero counts
    # gets a finite error instead of NaN.
    rel_flux_error = np.sqrt(
        (star_data[error_column_name] / comp_total_used) ** 2
        + (star_data[counts_column_name] * comp_error_used / comp_total_used**2) ** 2
    )

    # Add these columns to table
    if not in_place:
        star_data = star_data.copy()

    star_data["relative_flux"] = relative_flux
    star_data["relative_flux_error"] = rel_flux_error
    star_data["relative_flux_snr"] = relative_flux / rel_flux_error
    star_data["used_as_comparison"] = good

    # AIJ records the total comparison counts even though that total is used
    # only for the targets, not the comparison.
    star_data["comparison counts"] = comp_total_vector  # + flux_offset
    star_data["comparison error"] = comp_error_vector

    return star_data


def _marker_names(photometry, source_list):
    """
    Find the source list label of each row of the photometry.

    Parameters
    ----------
    photometry : `stellarphot.PhotometryData`
        Photometry of one or more images.

    source_list : `stellarphot.SourceListData`
        The source list, with a ``coord`` column.

    Returns
    -------
    `numpy.ndarray` of str
        The ``marker name`` of the star of the list at the position of each
        row, or "" if there is none.
    """
    coords = SkyCoord(photometry["ra"], photometry["dec"])
    index, distance, _ = coords.match_to_catalog_sky(source_list["coord"])
    names = np.asarray(np.ma.filled(source_list["marker name"], "")).astype(str)[index]
    return np.where(distance < SAME_STAR_LIMIT, names, "")


def _write_tess_files(photometry, tic_info_file, relative_flux_file):
    """
    Write the TESS files, and print their names or why they were not written.

    Parameters
    ----------
    photometry : `stellarphot.PhotometryData`
        Photometry with the relative flux and marker name columns.

    tic_info_file : str or `pathlib.Path`
        Path to the TIC info file.

    relative_flux_file : str or `pathlib.Path`
        Path of the relative flux file. The TESS files go in a folder beside it.
    """
    # Imported here because stellarphot.io.aij imports this module.
    from stellarphot.io.tess import TOI, tess_report_folder
    from stellarphot.io.tess_tables import TessTablesError, write_tess_tables

    tic_info_file = Path(tic_info_file)
    try:
        toi = TOI.model_validate_json(tic_info_file.read_text())
    except ValidationError:
        print(
            f"The TESS files were not written. {tic_info_file.name} is not a TIC "
            "info file, which has a name like TIC-123456789-info.json."
        )
        return

    folder = tess_report_folder(relative_flux_file)
    try:
        paths = write_tess_tables(photometry, toi, folder)
    except TessTablesError as err:
        print(f"The TESS files were not written. {err}")
        return
    names = ", ".join(path.name for path in paths)
    print(f"Wrote these files in the folder {folder}: {names}")


def add_relative_flux_column(
    photometry_data_file,
    source_list_file,
    add_name="-relative-flux",
    verbose=False,
    tic_info_file=None,
):
    """
    Add AIJ-style relative flux columns to a photometry data file.

    Parameters
    ----------

    photometry_data_file : str
        Path to the photometry data file.

    source_list_file : str
        Path to the source list file.

    add_name : str,  optional
        String to add to the end of the new file name before the suffix.

    verbose : bool, optional
        If ``True``, print each step as it starts.

    tic_info_file : str or `pathlib.Path`, optional
        Path to the TIC info file of a TESS target, a
        `stellarphot.io.tess.TOI` saved as JSON.

    Returns
    -------

    None; writes a file with the relative flux columns added. Prints which
    comparison stars of the source list were left out, if any, and why.

    Notes
    -----
    The column ``marker name`` of the new file is the ``marker name`` in the
    source list of the star in each row, or an empty string for a star that is
    not in the source list. `stellarphot.PhotometryData.read` gives a masked
    value in place of the empty string.

    If ``tic_info_file`` is given, the measurements table and the aperture
    locations file of a TESS report are also written for each passband, in the
    folder ``TESS-report-files`` beside the new file. If they cannot be, the
    reason is printed and the relative flux file is still written.
    """
    if verbose:
        print("Reading photometry data and source list")
    photometry_data = PhotometryData.read(photometry_data_file)
    source_list = SourceListData.read(source_list_file)
    output_file = photometry_data_file.stem + add_name + photometry_data_file.suffix
    source_list["coord"] = SkyCoord(
        ra=source_list["ra"], dec=source_list["dec"], frame="icrs"
    )
    comp_bool = source_list["marker name"] == ["APASS comparison"]
    only_comp_stars = source_list[comp_bool]
    if verbose:
        print("Adding AIJ-style relative flux columns to photometry data")
    # Print the warning about comparison stars that are left out. A notebook
    # shows a warning with the same words only the first time.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        flux_table = calc_aij_relative_flux(photometry_data, only_comp_stars)
    for warning in caught:
        print(warning.message)
    flux_table["marker name"] = _marker_names(flux_table, source_list)

    flux_group = flux_table.group_by("file")

    # Add bjd if needed
    if "bjd" not in flux_group.colnames:
        if verbose:
            print("Adding BJD column to photometry data")
        # Accumulate the BJD here
        bjds = []

        for group in flux_group.groups:
            # A plain mean of the RAs is on the wrong side of the sky when the
            # field contains RA 0, which puts the BJD off by minutes.
            center, _ = _observed_field(group["ra"], group["dec"])
            group.add_bjd_col(bjd_coordinates=center)
            bjds.extend(group["bjd"].jd)

        # Each (ephemeral) group had a BJD, this adds the column to the
        # original table. Time ignores the mask of the values in a list, so stack
        # them first. A row without an exposure has a masked BJD.
        flux_group["bjd"] = Time(np.stack(bjds), scale="tdb", format="jd")

    if verbose:
        print("Writing photometry data with relative flux columns")
    flux_group.write(output_file, overwrite=True)

    if tic_info_file is not None:
        _write_tess_files(flux_group, tic_info_file, output_file)
