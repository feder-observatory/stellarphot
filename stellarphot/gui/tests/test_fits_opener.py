import numpy as np
from astropy.io import fits
from astropy.utils.data import get_pkg_data_filename
from astrowidgets.bqplot import ImageWidget

from stellarphot.gui.fits_opener import FitsOpener


def test_fits_opener_title():
    opener = FitsOpener(title="Choose an image")
    assert opener.file_chooser.title == "Choose an image"


def test_fits_opener_set_value():
    opener = FitsOpener()
    file = get_pkg_data_filename(
        "tests/data/wasp-10-tiny.fit.bz2", package="stellarphot"
    )
    opener.file_chooser.value = file
    assert opener.path.name == "wasp-10-tiny.fit.bz2"


def test_fits_opener_reads_a_tile_compressed_image(tmp_path):
    # A tile-compressed image (.fits.fz), such as the copy of the image in a
    # TESS report folder, has its pixels and header in the second part of the
    # file, after an empty first part. The opener must read both from there,
    # and must be able to show the image.
    pixels = np.random.default_rng(1).normal(100, 10, size=(40, 50))
    header = fits.Header({"OBJECT": "wasp 10", "BUNIT": "adu"})
    fits.CompImageHDU(pixels, header).writeto(tmp_path / "image.fits.fz")
    opener = FitsOpener()

    opener.set_file("image.fits.fz", directory=tmp_path)

    assert opener.ccd.shape == (40, 50)
    assert opener.header["object"] == "wasp 10"
    assert opener.object == "wasp 10"
    opener.load_in_image_widget(ImageWidget())
