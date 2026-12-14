import numpy as np
import pytest
from astropy import units as u
from astropy.nddata import CCDData, StdDevUncertainty
from astropy.wcs import WCS, DistortionLookupTable, Sip

from stellarphot.utils import north_up_east_left, sky_direction_on_image

N_X, N_Y = 60, 40
PIXEL_SCALE = 0.5 / 3600  # degrees


def _make_image(north_angle=0.0, mirrored=False, distortion=True):
    """
    An image whose pixel values are all different, with a WCS that has north
    at ``north_angle`` degrees counter-clockwise from up on the image.

    With ``mirrored`` False east is counter-clockwise from north on the image,
    as on the sky; with it True east is clockwise from north.
    """
    angle = np.radians(north_angle)
    north = np.array([-np.sin(angle), np.cos(angle)])
    east = np.array([-np.cos(angle), -np.sin(angle)])
    if mirrored:
        east = -east
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crval = [150.0, 20.0]
    wcs.wcs.crpix = [20.5, 12.25]
    # The rows of the inverse of the CD matrix are the directions of east and
    # north on the image.
    wcs.wcs.cd = PIXEL_SCALE * np.linalg.inv(np.array([east, north]).T)
    if distortion:
        wcs.wcs.ctype = ["RA---TAN-SIP", "DEC--TAN-SIP"]
        rng = np.random.default_rng(20261214)
        # Not symmetric, and each term moves a pixel 40 pixels from the
        # reference pixel by up to 0.3 pixels.
        u_power, v_power = np.indices((4, 4))
        size = 0.3 / 40.0 ** (u_power + v_power)
        # SIP polynomials have no constant or linear terms.
        size[u_power + v_power < 2] = 0
        a, b, ap, bp = rng.uniform(-1, 1, size=(4, 4, 4)) * size
        wcs.sip = Sip(a, b, ap, bp, wcs.wcs.crpix)
    wcs.pixel_shape = (N_X, N_Y)

    data = np.arange(N_X * N_Y, dtype=float).reshape(N_Y, N_X)
    return CCDData(data, unit="adu", wcs=wcs, meta={"object": "test"})


def _pixel_map(original, turned):
    """
    A function that takes x, y on ``original`` to x, y of the same pixel on
    ``turned``, found from where three of the original's pixel values ended up.
    """

    def where(image, x, y):
        row, column = np.argwhere(image.data == original.data[y, x])[0]
        return np.array([column, row], dtype=float)

    origin = where(turned, 0, 0)
    along_x = where(turned, 1, 0) - origin
    along_y = where(turned, 0, 1) - origin

    def pixel_map(x, y):
        new = origin[:, None] + np.outer(along_x, x) + np.outer(along_y, y)
        return new[0], new[1]

    return pixel_map


def _sample_pixels():
    rng = np.random.default_rng(1)
    return rng.integers(0, N_X, size=30), rng.integers(0, N_Y, size=30)


def _angle_from_up(direction):
    # Counter-clockwise from up on the image, in degrees, -180 to 180.
    return np.degrees(np.arctan2(-direction[0], direction[1]))


def _center(image):
    n_y, n_x = image.data.shape
    return (n_x - 1) / 2, (n_y - 1) / 2


ORIENTATIONS = [
    (north_angle, mirrored)
    for north_angle in (10.0, 100.0, -170.0, -80.0, 40.0, -130.0)
    for mirrored in (False, True)
]


@pytest.mark.parametrize("north_angle", [0.0, 14.0, 90.0, -166.0])
@pytest.mark.parametrize("mirrored", [False, True])
def test_sky_direction_on_image(north_angle, mirrored):
    # North and east come out where the image was built to have them.
    image = _make_image(north_angle=north_angle, mirrored=mirrored, distortion=False)
    x, y = _center(image)

    north = sky_direction_on_image(image.wcs, x, y, 0 * u.deg)
    east = sky_direction_on_image(image.wcs, x, y, 90 * u.deg)

    assert np.hypot(*north) == pytest.approx(1)
    assert _angle_from_up(north) == pytest.approx(north_angle, abs=0.01)
    east_from_north = (_angle_from_up(east) - _angle_from_up(north)) % 360
    assert east_from_north == pytest.approx(270 if mirrored else 90, abs=0.01)


@pytest.mark.parametrize("north_angle,mirrored", ORIENTATIONS)
def test_north_up_east_left_orientation(north_angle, mirrored):
    # Whichever way the image starts, north ends within 45 degrees of up and
    # east ends 90 degrees counter-clockwise from north, as on the sky.
    image = _make_image(north_angle=north_angle, mirrored=mirrored, distortion=False)

    turned = north_up_east_left(image)

    x, y = _center(turned)
    north = _angle_from_up(sky_direction_on_image(turned.wcs, x, y, 0 * u.deg))
    east = _angle_from_up(sky_direction_on_image(turned.wcs, x, y, 90 * u.deg))
    # Only quarter turns are made, so what is left over is how far north
    # started from the nearest quarter turn.
    leftover = (north_angle + 45) % 90 - 45
    assert abs(north) == pytest.approx(abs(leftover), abs=0.01)
    assert (east - north) % 360 == pytest.approx(90, abs=0.01)


@pytest.mark.parametrize("distortion", [True, False])
@pytest.mark.parametrize("north_angle,mirrored", ORIENTATIONS)
def test_north_up_east_left_keeps_pixels_on_the_sky(north_angle, mirrored, distortion):
    # Each pixel of the turned image is at the same place on the sky as the
    # pixel of the original that has the same value.
    image = _make_image(
        north_angle=north_angle, mirrored=mirrored, distortion=distortion
    )

    turned = north_up_east_left(image)

    assert sorted(turned.data.shape) == sorted(image.data.shape)
    assert turned.wcs.pixel_shape == turned.data.shape[::-1]
    x, y = _sample_pixels()
    new_x, new_y = _pixel_map(image, turned)(x, y)
    np.testing.assert_array_equal(
        turned.data[new_y.astype(int), new_x.astype(int)], image.data[y, x]
    )
    before = image.wcs.pixel_to_world(x, y)
    after = turned.wcs.pixel_to_world(new_x, new_y)
    assert before.separation(after).max() < 1e-6 * u.arcsec


@pytest.mark.parametrize("north_angle,mirrored", ORIENTATIONS)
def test_north_up_east_left_turns_inverse_distortion(north_angle, mirrored):
    # Applying the distortion and then its stored inverse moves a pixel of the
    # turned image exactly as it moves the same pixel of the original. The
    # inverse in these images is not a true inverse, so the move is not zero.
    image = _make_image(north_angle=north_angle, mirrored=mirrored)

    turned = north_up_east_left(image)

    def there_and_back(wcs, x, y):
        focal = wcs.sip_pix2foc(np.column_stack([x, y]), 0)
        return wcs.sip_foc2pix(focal, 0).T

    x, y = _sample_pixels()
    pixel_map = _pixel_map(image, turned)
    moved_x, moved_y = there_and_back(image.wcs, x, y)
    assert np.abs(moved_x - x).max() > 0.01
    expected = pixel_map(moved_x, moved_y)
    actual = there_and_back(turned.wcs, *pixel_map(x, y))
    np.testing.assert_allclose(actual, expected, atol=1e-9)


def test_north_up_east_left_leaves_good_orientation_alone():
    image = _make_image(north_angle=10.0, mirrored=False)

    turned = north_up_east_left(image)

    np.testing.assert_array_equal(turned.data, image.data)
    np.testing.assert_allclose(turned.wcs.wcs.cd, image.wcs.wcs.cd)
    np.testing.assert_allclose(turned.wcs.wcs.crpix, image.wcs.wcs.crpix)


def test_north_up_east_left_does_not_change_the_input():
    image = _make_image(north_angle=-166.0, mirrored=True)
    data = image.data.copy()
    cd = image.wcs.wcs.cd.copy()

    north_up_east_left(image)

    np.testing.assert_array_equal(image.data, data)
    np.testing.assert_array_equal(image.wcs.wcs.cd, cd)


def test_north_up_east_left_turns_mask_and_uncertainty():
    # The mask and uncertainty stay with their pixels, and the unit and header
    # are kept.
    image = _make_image(north_angle=-166.0, mirrored=True)
    image.mask = image.data % 7 == 0
    image.uncertainty = StdDevUncertainty(image.data / 10)

    turned = north_up_east_left(image)

    assert turned.unit == image.unit
    assert turned.meta["object"] == "test"
    np.testing.assert_array_equal(turned.mask, turned.data % 7 == 0)
    assert isinstance(turned.uncertainty, StdDevUncertainty)
    np.testing.assert_array_equal(turned.uncertainty.array, turned.data / 10)


def test_north_up_east_left_survives_a_file(tmp_path):
    # The turned image can be written to a FITS file and read back with its
    # positions on the sky intact, which is how it reaches the image viewer.
    image = _make_image(north_angle=-166.0, mirrored=True)
    turned = north_up_east_left(image)
    path = tmp_path / "turned.fits"

    turned.write(path)
    from_file = CCDData.read(path)

    np.testing.assert_array_equal(from_file.data, turned.data)
    x, y = _sample_pixels()
    new_x, new_y = _pixel_map(image, turned)(x, y)
    before = image.wcs.pixel_to_world(x, y)
    after = from_file.wcs.pixel_to_world(new_x, new_y)
    assert before.separation(after).max() < 1e-6 * u.arcsec


def test_north_up_east_left_refuses_distortion_lookup_table():
    # Only SIP distortion can be turned, so the other kind is refused instead
    # of being carried over unturned.
    image = _make_image()
    image.wcs.cpdis1 = DistortionLookupTable(
        np.zeros((2, 2), dtype=np.float32), (0, 0), (0, 0), (1, 1)
    )

    with pytest.raises(ValueError, match="lookup table"):
        north_up_east_left(image)


def test_north_up_east_left_needs_a_wcs():
    image = CCDData(np.zeros((4, 4)), unit="adu")

    with pytest.raises(ValueError, match="WCS"):
        north_up_east_left(image)
