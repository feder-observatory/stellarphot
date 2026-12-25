"""
The widgets for finishing the files of a TESS report.

The notebook ``tess-report-files.ipynb`` shows these. The parts of it that do
not need widgets are in `stellarphot.io.tess_report`.
"""

import html
from contextlib import chdir
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import ipywidgets as ipw
from astropy.coordinates import SkyCoord
from astropy.visualization import ZScaleInterval
from IPython.display import display

from stellarphot.gui.comparison_functions import ComparisonViewer

__all__ = ["FieldImages", "files_table", "problem"]


class FieldImages:
    """
    The comparison star viewer, with buttons to save the two field images.

    Parameters
    ----------
    report : `stellarphot.io.tess_report.TessReport`
        The report the images are for.

    Attributes
    ----------
    box : `ipywidgets.VBox`
        The viewer and the buttons.

    viewer : `stellarphot.gui.ComparisonViewer`
        The viewer.

    Notes
    -----
    The image is shown north up, with the stars of the source list that was
    given to Calculate relative flux. It starts on the whole field, so that
    view can be saved right away.
    """

    def __init__(self, report):
        self.report = report
        image_path = report.image_path.resolve()
        # The viewer reads the stars from a file, and writes its settings into
        # the working directory when it starts, so start it in a scratch folder.
        with TemporaryDirectory() as scratch, chdir(scratch):
            source_list_path = Path(scratch) / "source-list-of-report.ecsv"
            report.source_list().write(source_list_path)
            self.viewer = ComparisonViewer()
            self.viewer.show_source_list(image_path, source_list_path, north_up=True)
        # The viewer takes the first TESS target in the source list as the target.
        target = report.target_row
        self.viewer.target_coord = SkyCoord(target["ra"], target["dec"])
        self.viewer.iw.set_cuts(ZScaleInterval())
        # Scrolling down the page to the buttons with the mouse over the image
        # would zoom it and change the picture that is saved.
        self.viewer.iw._astro_im.set_scroll_zoom(False)
        self.viewer.iw._astro_im.set_pan(False)

        def button(description, action, **kwargs):
            b = ipw.Button(description=description, layout={"width": "auto"}, **kwargs)
            # Ignore a click sent before the browser saw the button go off.
            b.on_click(lambda b: None if b.disabled else action())
            return b

        self.whole_button = button("Show whole field", self.show_whole)
        self.zoom_button = button("Show zoomed-in view", self.show_zoom)
        self.save_button = button("Save this view", self.save, button_style="success")
        self.message = ipw.HTML()
        self._buttons = [self.whole_button, self.zoom_button, self.save_button]
        self.box = ipw.VBox([self.viewer.box, ipw.HBox(self._buttons), self.message])
        self.show_whole()

    def _showing(self, name):
        self._path = self.report.folder / name
        self.message.value = f"<b>Save this view</b> writes {name}."

    def _enable(self, enabled):
        for button in self._buttons:
            button.disabled = not enabled

    def show_whole(self):
        """Show the whole field, with the star names."""
        self.viewer.tess_field_view()
        self._showing(self.report.names.field_image)

    def show_zoom(self):
        """Show the zoomed-in view, with the aperture of the target."""
        self.viewer.tess_field_zoom_view(
            aperture_radius=self.report.target_row["aperture"]
        )
        self._showing(self.report.names.field_image_zoom)

    def save(self):
        """
        Write the picture on screen to the report folder.

        Notes
        -----
        The viewer's own save has the browser download the picture. This has
        the browser send it back here instead, so that it can go in the report
        folder. The file is written a moment after this returns. The buttons are
        off until then, so that a picture cannot end up in the file of the other
        view.
        """
        path = self._path

        def write_png(data):
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(data)
            self.message.value = f"Wrote <b>{path.name}</b>."
            self._enable(True)

        self._enable(False)
        self.message.value = (
            f"Saving {path.name}... If nothing has happened after a minute, "
            "run this cell again."
        )
        self.viewer.iw._astro_im._figure.get_png_data(write_png)


def files_table(report):
    """
    Make a table of which files of a report are in its folder.

    Parameters
    ----------
    report : `stellarphot.io.tess_report.TessReport`
        The report.

    Returns
    -------
    `ipywidgets.HTML`
        The table. For a missing file it names the notebook that makes it.
    """
    rows = ["<th>File</th><th>Name</th><th>Made?</th>"]
    for path, description, made_by in report.files():
        if path.exists():
            when = datetime.fromtimestamp(path.stat().st_mtime)
            state = f"in the folder, saved {when:%Y-%m-%d %H:%M}"
        else:
            state = f"<span style='color: #c00000'>missing. Made by: {made_by}</span>"
        rows.append(f"<td>{description}</td><td>{path.name}</td><td>{state}</td>")
    return ipw.HTML("<table>" + "".join(f"<tr>{row}</tr>" for row in rows) + "</table>")


def problem(text):
    """
    Show a message about a problem, in red.

    Parameters
    ----------
    text : str
        The message.
    """
    display(ipw.HTML(f"<p style='color: #c00000'>{html.escape(str(text))}</p>"))
