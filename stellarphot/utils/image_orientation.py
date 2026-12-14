from itertools import product

import numpy as np
from astropy import units as u
from astropy.nddata import CCDData
from astropy.wcs import Sip

__all__ = ["north_up_east_left", "sky_direction_on_image"]


def sky_direction_on_image(wcs, x, y, position_angle):
    """
    Find the direction on an image of a direction on the sky.

    Parameters
    ----------

    wcs : `astropy.wcs.WCS`
        The WCS of the image.

    x, y : float
        The pixel position on the image at which to find the direction.

    position_angle : `astropy.units.Quantity`
        The direction on the sky, as an angle east of north: 0 degrees is
        north and 90 degrees is east.

    Returns
    -------

    direction : `numpy.ndarray`
        The x and y parts of a step of length one pixel in that direction.
    """
    start = wcs.pixel_to_world(x, y)
    end = start.directional_offset_by(position_angle, 10 * u.arcsec)
    step = np.array(wcs.world_to_pixel(end)) - np.array([x, y])
    return step / np.hypot(*step)


def north_up_east_left(ccd):
    """
    Turn an image so that north is as close to up, and east as close to left,
    as quarter turns and a mirror flip allow.

    Parameters
    ----------

    ccd : `astropy.nddata.CCDData`
        The image to turn. It must have a WCS.

    Returns
    -------

    turned : `astropy.nddata.CCDData`
        A turned copy of the image whose WCS matches its new orientation. The
        mask and uncertainty, if there are any, are turned too.

    Notes
    -----
    Pixels are only moved, never resampled, so no pixel value changes and
    north can be left up to 45 degrees from straight up. The orientation is
    chosen from the directions of north and east at the center of the image.

    Of the distortions a WCS can hold only SIP polynomials are handled.
    """
    wcs = ccd.wcs
    if wcs is None:
        raise ValueError("The image needs a WCS to be turned north up, east left.")
    if any(
        table is not None
        for table in (wcs.cpdis1, wcs.cpdis2, wcs.det2im1, wcs.det2im2)
    ):
        raise ValueError(
            "The WCS of the image has a distortion lookup table, which cannot "
            "be turned."
        )

    n_y, n_x = ccd.data.shape
    center = ((n_x - 1) / 2, (n_y - 1) / 2)
    north = sky_direction_on_image(wcs, *center, 0 * u.deg)
    east = sky_direction_on_image(wcs, *center, 90 * u.deg)

    def north_up_east_left_score(turn):
        matrix = _turn_matrix(*turn)
        return (matrix @ north)[1] - (matrix @ east)[0]

    # A turn is: swap x and y or not, then reverse x or not, then reverse y or
    # not. That covers every quarter turn, with and without a mirror flip.
    turn = max(product([False, True], repeat=3), key=north_up_east_left_score)

    def turned(array):
        return None if array is None else _turn_array(array, *turn)

    uncertainty = ccd.uncertainty
    if uncertainty is not None:
        uncertainty = type(uncertainty)(
            turned(uncertainty.array), unit=uncertainty.unit
        )

    return CCDData(
        turned(ccd.data),
        unit=ccd.unit,
        wcs=_turn_wcs(wcs, ccd.data.shape, *turn),
        meta=ccd.meta.copy(),
        mask=turned(ccd.mask),
        uncertainty=uncertainty,
    )


def _turn_matrix(swap, reverse_x, reverse_y):
    """
    The matrix that takes a step in x, y on the original image to the same
    step on the turned image.
    """
    signs = np.diag([-1 if reverse_x else 1, -1 if reverse_y else 1])
    swap_matrix = np.array([[0, 1], [1, 0]]) if swap else np.eye(2, dtype=int)
    return signs @ swap_matrix


def _turn_array(array, swap, reverse_x, reverse_y):
    """
    Return a turned copy of ``array``, whose first index is y.
    """
    if swap:
        array = array.T
    if reverse_x:
        array = array[:, ::-1]
    if reverse_y:
        array = array[::-1, :]
    return array.copy()


def _turn_wcs(wcs, shape, swap, reverse_x, reverse_y):
    """
    Return the WCS of an image of ``shape``, (rows, columns), after the image
    is turned.
    """
    matrix = _turn_matrix(swap, reverse_x, reverse_y)
    n_x, n_y = shape if swap else shape[::-1]
    # Where pixel (0, 0) of the original ends up, with pixels counted from 0.
    offset = np.array([n_x - 1 if reverse_x else 0, n_y - 1 if reverse_y else 0])

    new_wcs = wcs.deepcopy()
    # CRPIX counts pixels from 1.
    new_wcs.wcs.crpix = matrix @ (wcs.wcs.crpix - 1) + offset + 1
    # A step on the turned image is turned back into a step on the original
    # before the original matrix is applied to it.
    if wcs.wcs.has_cd():
        new_wcs.wcs.cd = wcs.wcs.cd @ matrix.T
    else:
        new_wcs.wcs.pc = wcs.wcs.get_pc() @ matrix.T
    if wcs.sip is not None:
        sign_x, sign_y = matrix.sum(axis=1)
        new_wcs.sip = Sip(
            *_turn_distortion(wcs.sip.a, wcs.sip.b, swap, sign_x, sign_y),
            *_turn_distortion(wcs.sip.ap, wcs.sip.bp, swap, sign_x, sign_y),
            new_wcs.wcs.crpix,
        )
    new_wcs.pixel_shape = (n_x, n_y)
    return new_wcs


def _turn_distortion(x_terms, y_terms, swap, sign_x, sign_y):
    """
    Return the coefficients of a pair of SIP polynomials for the turned image.

    ``x_terms[p, q]`` is the coefficient of ``u**p * v**q`` in the shift in x,
    and ``y_terms`` is the same for the shift in y, where u and v are the
    distances in x and y from the reference pixel.
    """
    if x_terms is None:
        return None, None
    if swap:
        # The shift in x becomes the shift in y, and u and v trade places.
        x_terms, y_terms = y_terms.T, x_terms.T

    def reversed_signs(terms):
        # Reversing an axis changes the sign of the distance along it.
        u_power, v_power = np.indices(terms.shape)
        return sign_x**u_power * sign_y**v_power

    # The shift along a reversed axis changes sign as well.
    return (
        sign_x * reversed_signs(x_terms) * x_terms,
        sign_y * reversed_signs(y_terms) * y_terms,
    )
