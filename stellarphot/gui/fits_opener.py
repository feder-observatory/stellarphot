import warnings
from pathlib import Path

from astropy.io import fits
from astropy.nddata import CCDData
from astropy.wcs.wcs import FITSFixedWarning
from ipyautoui.custom import FileChooser

__all__ = ["FitsOpener"]


class FitsOpener:
    """
    A class to open FITS files using a file chooser and display them
    in an `astrowidgets.bqplot.ImageWidget`.

    Parameters
    ----------

    title : str, optional
        The title of the FileChooser widget. The default is "Choose an image".

    filter_pattern : str, optional
        The filter pattern to use for the FileChooser widget. The default is None.

    Attributes
    ----------

    ccd : `astropy.nddata.CCDData`

    file_chooser : `ipyautoui.FileChooser`

    header : `astropy.io.fits.Header`

    object : str
        The object name from the FITS header.

    path : `pathlib.Path`
    """

    def __init__(self, title="Choose an image", filter_pattern=None, **kwargs):
        # ipyautoui.FileChooser doesn't have a title attribute, so we have to
        # add it after creating the widget
        self._fc = FileChooser(**kwargs)
        self._fc.title = title
        if not filter_pattern:
            self._fc.filter_pattern = ["*.fit*", "*.fit*.[bg]z"]
        else:
            self._fc.filter_pattern = filter_pattern

        self._header = {}
        self._selected_cache = self._fc.selected
        self.object = ""
        self._fc.observe(self._set_header, names="_value")

    @property
    def file_chooser(self):
        """
        The actual FileChooser widget.
        """
        return self._fc

    @property
    def header(self):
        """
        The header of the selected FITS file.
        """
        self._set_header()
        return self._header

    @property
    def ccd(self):
        """
        Return image stored in FITS file as CCDData object
        """

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=FITSFixedWarning)
            warnings.filterwarnings("ignore", category=fits.verify.VerifyWarning)
            ccd = CCDData.read(self.path, hdu=self._image_hdu())
        return ccd

    def _image_hdu(self):
        """
        The number of the HDU to read the image and its header from.

        Notes
        -----
        A tile-compressed image (``.fits.fz``) is in the second HDU of its
        file, after a first one with no pixels, and
        `astropy.nddata.CCDData.read` does not look for it there.
        """
        with fits.open(self.path) as hdus:
            compressed = len(hdus) > 1 and isinstance(hdus[1], fits.CompImageHDU)
            return 1 if compressed and hdus[0].header["NAXIS"] == 0 else 0

    @property
    def path(self):
        """
        The path to the selected FITS file.
        """
        return Path(self._fc._value)

    def _set_header(self, _=None):
        if not self._header or self._fc.selected != self._selected_cache:
            self._selected_cache = self._fc.selected
            try:
                self._header = fits.getheader(self.path, self._image_hdu())
            except OSError:
                return

        try:
            self.object = self._header["object"]
        except KeyError:
            pass

    def load_in_image_widget(self, image_widget):
        """
        Load the selected image into an `astrowidgets.bqplot.ImageWidget`, doing
        the best that can be done to suppress warnings.

        Parameters
        ----------

        image_widget : `astrowidgets.bqplot.ImageWidget`
            The widget into which to load the image.
        """
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=FITSFixedWarning)
            warnings.filterwarnings("ignore", category=fits.verify.VerifyWarning)
            image_widget.load_image(str(self.path))

    def set_file(self, file, directory=None):
        """
        Set the selected file of the `ipyfilechooser.FileChooser` to be the input file.

        Parameters
        ----------

        file : Path-like
            The file to be set as selected. Can be a string or a pathlib.Path.
            Cannot contain any directory information.

        directory : Path-like, optional
            Directory the file is in. The default value is the current directory of the
            `ipyfilechooser.FileChooser`.
        """
        if directory is None:
            directory = self._fc.selected_path

        self._fc.reset(directory, file)
        self._fc._apply_selection()
        self._fc._value = self._fc.selected
