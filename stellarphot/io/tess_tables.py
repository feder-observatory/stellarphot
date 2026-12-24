"""
Write the two tables of a TESS transit report: the measurements and the
aperture locations.
"""

from pathlib import Path

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.table import Table

from stellarphot.differential_photometry.aij_rel_fluxes import _number_images
from stellarphot.io.aij import _plain_values, generate_aij_table
from stellarphot.io.tess import TessSubmission

__all__ = ["TessTablesError", "aperture_locations_table", "write_tess_tables"]

# The star nearest the TIC position must be closer than this to be the target.
TARGET_LIMIT = 3 * u.arcsec


class TessTablesError(Exception):
    """A reason the TESS tables cannot be written, explained in plain words."""


def _marker_names(photometry):
    """
    The source list label of each row of the photometry.

    Parameters
    ----------
    photometry : `stellarphot.PhotometryData`
        Photometry with a ``marker name`` column.

    Returns
    -------
    `numpy.ndarray` of str
        The labels, with "" for a star that is not in the source list.

    Notes
    -----
    An empty label comes back as a masked value when the photometry is read
    from an ECSV file, with other text behind the mask.
    """
    return np.asarray(np.ma.filled(photometry["marker name"], "")).astype(str)


def _target_coord(photometry, toi):
    """
    Find the target in the photometry and check that it is star 1.

    Parameters
    ----------
    photometry : `stellarphot.PhotometryData`
        Photometry of the stars of the source list.

    toi : `stellarphot.io.tess.TOI`
        TESS information about the target.

    Returns
    -------
    `astropy.coordinates.SkyCoord`
        The position of the target in the photometry.

    Raises
    ------
    TessTablesError
        If no star is at the position of the target or the target is not star 1.
    """
    coords = SkyCoord(photometry["ra"], photometry["dec"])
    index, distance, _ = toi.coord.match_to_catalog_sky(coords)
    if distance > TARGET_LIMIT:
        raise TessTablesError(
            "No star that is in both the photometry and the source list is within "
            f"{TARGET_LIMIT:g} of the position of TIC {toi.tic_id}. Check that the "
            "TIC info file, the photometry file and the source list are for the "
            "same target."
        )
    star_id = photometry["star_id"][index]
    if star_id != 1:
        raise TessTablesError(
            f"The target, TIC {toi.tic_id}, is star {star_id}, not star 1. The TESS "
            "upload expects the target to be star 1, so the photometry needs to be "
            "done with a source list that has the target first."
        )
    return coords[index]


def aperture_locations_table(photometry, target):
    """
    Make the table of aperture locations for a TESS report.

    Parameters
    ----------
    photometry : `stellarphot.PhotometryData`
        Photometry, in one passband, of the stars to put in the table. It must
        have the columns ``marker name`` and ``used_as_comparison`` added by
        `stellarphot.differential_photometry.add_relative_flux_column`.

    target : `astropy.coordinates.SkyCoord`
        The position of the target.

    Returns
    -------
    `astropy.table.Table`
        The ``star_id``, position, ``marker name``, distance from the target
        in degrees (``separation``) and ``sort`` order of each star.

    Notes
    -----
    The pixel positions ``xcenter`` and ``ycenter`` are the ones measured in
    the first image, by time, of the photometry. They are NaN for a star that
    was not measured in that image. Like all stellarphot positions they count
    pixels from 0.

    A comparison star that was left out of the relative flux has the marker
    name ``comparison not used``. The ``sort`` order puts the TESS targets
    first, nearest first, then the comparison stars and then the rest.
    """
    star_ids, first_row = np.unique(photometry["star_id"], return_index=True)
    # These are the same in every row of a star.
    stars = photometry[first_row]
    coords = SkyCoord(stars["ra"], stars["dec"])
    used = np.asarray(stars["used_as_comparison"], dtype=bool)
    names = _marker_names(stars).astype(object)
    names[(names == "APASS comparison") & ~used] = "comparison not used"

    _, image = _number_images(photometry)
    first_image = photometry[image == 0]
    in_first_image = np.searchsorted(star_ids, first_image["star_id"])
    pixels = {}
    for name in ("xcenter", "ycenter"):
        pixels[name] = np.full(len(star_ids), np.nan)
        pixels[name][in_first_image] = _plain_values(first_image[name])

    separation = target.separation(coords).degree
    tess = names == "TESS Targets"
    n_tess = tess.sum()
    sort = np.where(names == "APASS comparison", n_tess + 1, n_tess + 2)
    # The rank of each TESS target in order of distance
    sort[tess] = np.argsort(np.argsort(separation[tess]))

    return Table(
        {
            "star_id": star_ids,
            "ra": coords.ra.degree,
            "dec": coords.dec.degree,
            **pixels,
            "marker name": names.astype(str),
            "separation": separation,
            "sort": sort,
        }
    )


def write_tess_tables(photometry, toi, folder):
    """
    Write the measurements and aperture locations files of a TESS report.

    Parameters
    ----------
    photometry : `stellarphot.PhotometryData`
        Photometry with relative flux, including the columns ``marker name``
        and ``used_as_comparison`` added by
        `stellarphot.differential_photometry.add_relative_flux_column`.

    toi : `stellarphot.io.tess.TOI`
        TESS information about the target.

    folder : str or `pathlib.Path`
        Folder to write the files in. It is made if needed.

    Returns
    -------
    list of `pathlib.Path`
        The files written: for each passband, the measurements and then the
        aperture locations.

    Raises
    ------
    TessTablesError
        If no star is at the position of the target or the target is not star
        1. No file is written.

    Notes
    -----
    Only the stars of the source list, which are the ones with a ``marker
    name``, are written. The photometry usually has many more, because it is
    done before the list is cut down.
    """
    listed = photometry[_marker_names(photometry) != ""]
    target = _target_coord(listed, toi)

    folder = Path(folder)
    folder.mkdir(exist_ok=True)
    paths = []
    for passband in sorted({str(name) for name in listed["passband"]}):
        names = TessSubmission.from_photometry(
            photometry, toi.tic_id, passband=passband
        )
        in_passband = listed[listed["passband"] == passband]
        for name, table in (
            (names.measurements, generate_aij_table(in_passband)),
            (names.aperture_locations, aperture_locations_table(in_passband, target)),
        ):
            table.write(folder / name, format="ascii.csv", overwrite=True)
            paths.append(folder / name)
    return paths
