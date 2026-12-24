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

    showing : str
        The view on screen, "field" or "field-zoom".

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
        self.viewer.iw.set_cuts(ZScaleInterval())
        # Scrolling down the page to the buttons with the mouse over the image
        # would zoom it and change the picture that is saved.
        self.viewer.iw._astro_im.set_scroll_zoom(False)
        self.viewer.iw._astro_im.set_pan(False)

        def button(description, action, **kwargs):
            b = ipw.Button(description=description, layout={"width": "auto"}, **kwargs)
            b.on_click(lambda _: action())
            return b

        self.whole_button = button("Show whole field", self.show_whole)
        self.zoom_button = button("Show zoomed-in view", self.show_zoom)
        self.save_button = button("Save this view", self.save, button_style="success")
        self.message = ipw.HTML()
        buttons = ipw.HBox([self.whole_button, self.zoom_button, self.save_button])
        self.box = ipw.VBox([self.viewer.box, buttons, self.message])
        self.show_whole()

    @property
    def _path(self):
        """The file the view on screen is saved in."""
        names = self.report.names
        return self.report.folder / (
            names.field_image if self.showing == "field" else names.field_image_zoom
        )

    def _showing(self, view):
        self.showing = view
        self.message.value = f"<b>Save this view</b> writes {self._path.name}."

    def show_whole(self):
        """Show the whole field, with the star names."""
        self.viewer.tess_field_view()
        self._showing("field")

    def show_zoom(self):
        """Show the zoomed-in view, with the aperture of the target."""
        self.viewer.tess_field_zoom_view(
            aperture_radius=self.report.target_row["aperture"]
        )
        self._showing("field-zoom")

    def save(self):
        """
        Write the picture on screen to the report folder.

        Notes
        -----
        The viewer's own save has the browser download the picture. This has
        the browser send it back here instead, so that it can go in the report
        folder. The file is written a moment after this returns.
        """
        path = self._path

        def write_png(data):
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(data)
            self.message.value = f"Wrote <b>{path.name}</b>."

        self.message.value = f"Saving {path.name}..."
        figure = self.viewer.iw._astro_im._figure
        # A save that never finished blocks the next one, so clear it first.
        figure._upload_png_callback = None
        figure.get_png_data(write_png)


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
