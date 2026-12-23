import numpy as np
import pandas as pd
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.table import Table

from stellarphot.catalogs import apass_dr9, refcat2, vsx_vizier
from stellarphot.core import coords_in_frame

__all__ = [
    "read_file",
    "set_up",
    "crossmatch_APASS2VSX",
    "mag_scale",
    "in_field",
    "brightest_pixel",
]

DESC_STYLE = {"description_width": "initial"}

# A variable or comparison star closer than this many pixels to an edge of
# the image is left out of a source list. See the Notes of `set_up`.
EDGE_PADDING = 100

# The brightest pixel of a star is looked for this many pixels either side of
# its catalog position. See the Notes of `brightest_pixel`.
PEAK_HALF_WIDTH = 10


def read_file(radec_file):
    """
    Read an AIJ radec file with target and/or comparison positions

    Parameters
    ----------

    radec_file : str
        Name of the file

    Returns
    -------

    `astropy.table.Table`
        Table with target information, including a
        `astropy.coordinates.SkyCoord` column.
    """
    df = pd.read_csv(radec_file, names=["RA", "Dec", "a", "b", "Mag"])
    target_table = Table.from_pandas(df)
    ra = target_table["RA"]
    dec = target_table["Dec"]
    target_table["coords"] = SkyCoord(ra=ra, dec=dec, unit=(u.hour, u.degree))
    return target_table


def set_up(ccd, magnitude_limit=None, padding=EDGE_PADDING):
    """
    Read in sample image and find known variables in the field of view.

    Parameters
    ----------

    ccd: `astropy.nddata.CCDData`
        Sample image.

    magnitude_limit : float, optional (Default: None)
        Faint magnitude limit applied to the VSX variable-star lookup. When
        ``None`` (the default) no limit is applied. Pass the same dim magnitude
        limit used for the comparison stars so that variable stars fainter than
        that limit are not included (see issue #43).

    padding : int, optional
        Number of pixels a variable must be in from every edge of the image
        to be included. Default is ``EDGE_PADDING``, 100 pixels.

    Returns
    -------

    vsx: `astropy.table.Table`
        Table with known variables in the field of view.

    Notes
    -----

    The photometry cannot measure a star that is closer to an edge than the
    outer radius of its sky annulus, and drops it from every image. A star
    like that in a source list keeps its ``star_id`` but has no photometry,
    which leaves a gap in the star numbers of everything made from the list
    (issue #800). The default padding is the one the catalog functions use
    when they clip to a frame. It is wider than the sky annulus of typical
    settings, with room for the pointing to drift during a night.
    """

    try:
        vsx = vsx_vizier(
            ccd.wcs, radius=0.5 * u.degree, magnitude_limit=magnitude_limit
        )
    except RuntimeError:
        vsx = []
    else:
        ra = vsx["ra"]
        dec = vsx["dec"]
        vsx["coords"] = SkyCoord(ra=ra, dec=dec, unit=u.degree)

    # Restrict to just the stars in the field of view
    if len(vsx):
        good_stars = np.ones(len(vsx), dtype=bool)
        vsx = in_field(vsx["coords"], ccd, vsx, good_stars, padding=padding)

    return vsx


def crossmatch_APASS2VSX(CCD, RD, vsx, catalog="APASS DR9", magnitude_limit=None):
    """
    Find catalog stars in FOV and match them to VSX and to input targets.

    Parameters
    ----------

    CCD : `astropy.nddata.CCDData`
        Sample image.

    RD : `astropy.table.Table`
        Table with target information, including a
        `astropy.coordinates.SkyCoord` column.

    vsx : `astropy.table.Table`
        Table with known variables in the field of view.

    catalog : str, optional
        Catalog to get the stars from, "APASS DR9" or "ATLAS refcat2".
        Defaults to "APASS DR9".

    magnitude_limit : float, optional
        Faintest SR magnitude to fetch from refcat2. Defaults to no limit.

    Returns
    -------

    apass : `stellarphot.CatalogData`
        Table with catalog stars in the field of view.

    v_angle : `astropy.units.Quantity`
        Angular separation between catalog stars and VSX stars.

    RD_angle : `astropy.units.Quantity`
        Angular separation between catalog stars and input targets.

    Notes
    -----
    The magnitude limit applies only to refcat2, to its native Pan-STARRS1 r,
    which is within 0.02 mag of the SR that `mag_scale` selects comparison
    stars in for nearly all stars. A query that returns no stars is
    an error, so the limit sent to refcat2 is never brighter than 12, which
    always returns some; `mag_scale` applies the actual limits afterwards.
    """
    if catalog == "ATLAS refcat2":
        if magnitude_limit is not None:
            magnitude_limit = max(magnitude_limit, 12)
        apass = refcat2(CCD.wcs, magnitude_limit=magnitude_limit)
    elif catalog == "APASS DR9":
        apass = apass_dr9(CCD.wcs)
    else:
        raise ValueError(f"Unknown comparison catalog {catalog!r}.")
    # Use the standard names we have introduced for ra and dec
    ra = apass["ra"]
    dec = apass["dec"]
    # Coordinate units are in degrees now
    apass["coords"] = SkyCoord(ra=ra, dec=dec, unit=u.degree)
    apass_coord = apass["coords"]

    if vsx:
        v_index, v_angle, v_dist = apass_coord.match_to_catalog_sky(vsx["coords"])
    else:
        v_angle = []

    if RD:
        RD_index, RD_angle, RD_dist = apass_coord.match_to_catalog_sky(RD["coords"])
    else:
        RD_angle = []

    return apass, v_angle, RD_angle


def mag_scale(
    cmag, apass, v_angle, RD_angle, brighter_dmag=0.44, dimmer_dmag=0.75, passband="SR"
):
    """
    Select comparison stars that are 1) not close the VSX stars or to other
    target stars and 2) fall within a particular magnitude range.

    Parameters
    ----------

    cmag : float
        Magnitude of the target star.

    apass : `astropy.table.Table`
        Table with APASS stars in the field of view.

    v_angle : `astropy.units.Quantity`
        Angular separation between APASS stars and VSX stars.

    RD_angle : `astropy.units.Quantity`
        Angular separation between APASS stars and input targets.

    brighter_dmag : float, optional
        Maximum difference in magnitude between the target and comparison stars.

    dimmer_dmag : float, optional
        Minimum difference in magnitude between the target and comparison stars.

    passband : str, optional
        Passband to use for selecting the comparison stars.

    Returns
    -------

    apass_good_coord : `astropy.coordinates.SkyCoord`
        Coordinates of the comparison stars.

    good_stars : `astropy.table.Table`
        Table with the comparison stars.
    """
    good_filter = apass["passband"] == passband
    high_mag = apass["mag"] < cmag + dimmer_dmag
    low_mag = apass["mag"] > cmag - brighter_dmag

    too_close = 2.0 * u.arcsec

    if len(v_angle) > 0:
        good_v_angle = v_angle > too_close
    else:
        good_v_angle = True

    if len(RD_angle) > 0:
        good_RD_angle = RD_angle > too_close
    else:
        good_RD_angle = True

    good_stars = good_filter & high_mag & low_mag & good_RD_angle & good_v_angle
    good_apass = apass[good_stars]
    apass_good_coord = good_apass["coords"]
    return apass_good_coord, good_stars


def in_field(apass_good_coord, ccd, apass, good_stars, padding=0):
    """
    Return APASS stars in the field of view.

    Parameters
    ----------

    apass_good_coord : `astropy.coordinates.SkyCoord`
        Coordinates of the comparison stars.

    ccd : `astropy.nddata.CCDData`
        Sample image.

    apass : `astropy.table.Table`
        Table with APASS stars in the field of view.

    good_stars : bool array
        Boolean array indicating which stars are good.

    padding : int, optional
        Number of pixels a star must be in from every edge of the image to
        count as in the field of view. Default is 0.

    Returns
    -------

    ent : `astropy.table.Table`
        Table with APASS stars in the field of view.
    """
    # numpy image shapes are (ny, nx); coords_in_frame expects (nx, ny), the
    # same axis order as wcs.pixel_shape.
    ccdy, ccdx = ccd.shape

    xy_in = coords_in_frame(apass_good_coord, ccd.wcs, (ccdx, ccdy), padding=padding)
    nt = apass[good_stars]
    ent = nt[xy_in]
    return ent


def brightest_pixel(coords, ccd):
    """
    Find the largest pixel value near each of a set of sky positions.

    Parameters
    ----------

    coords : `astropy.coordinates.SkyCoord`
        Positions to look near.

    ccd : `astropy.nddata.CCDData`
        Image to look in. Its WCS turns the positions into pixels.

    Returns
    -------

    `numpy.ndarray` of float
        The largest pixel value in the square around each position. It is
        NaN for a position whose square is off the image or holds a pixel
        that is not finite.

    Notes
    -----

    A star whose brightest pixel is at or near the largest value the camera
    can record has no usable photometry (issue #801). A square around the
    catalog position is used, not the single pixel at it, because the
    position of the star on the image can differ from the catalog position
    by a few pixels. The square reaches ``PEAK_HALF_WIDTH``, 10 pixels, to
    each side of the position. That number was chosen as comfortably more
    than a few pixels; it was not measured.

    A pixel that is not finite gives NaN, not the largest of the other
    pixels, because the photometry counts a star with such a pixel in its
    aperture as saturated.
    """
    x, y = ccd.wcs.all_world2pix(coords.ra, coords.dec, 0)
    x = np.atleast_1d(x)
    y = np.atleast_1d(y)

    peaks = np.full(len(x), np.nan)
    on_sky = np.isfinite(x) & np.isfinite(y)
    for i in np.flatnonzero(on_sky):
        x_center = int(np.rint(x[i]))
        y_center = int(np.rint(y[i]))
        box = ccd.data[
            max(y_center - PEAK_HALF_WIDTH, 0) : max(y_center + PEAK_HALF_WIDTH + 1, 0),
            max(x_center - PEAK_HALF_WIDTH, 0) : max(x_center + PEAK_HALF_WIDTH + 1, 0),
        ]
        if box.size and np.isfinite(box).all():
            peaks[i] = box.max()
    return peaks
