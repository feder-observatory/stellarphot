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
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.visualization import ZScaleInterval
from IPython.display import display

from stellarphot.gui.comparison_functions import ComparisonViewer
from stellarphot.io.tess_report import minutes_late, observation_notes, short_bjd

__all__ = ["FieldImages", "ObservationNotes", "files_table", "problem"]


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


class ObservationNotes:
    """
    A form to fill in for the notes of a TESS report, the text of the email.

    Parameters
    ----------
    report : `stellarphot.io.tess_report.TessReport`
        The report the notes are for.

    Attributes
    ----------
    box : `ipywidgets.VBox`
        The form, its button and the message under it.

    Notes
    -----
    The aperture radius, star width and predicted mid-transit time, with its
    uncertainty, start with the values from the files of the report. TFOP SG1
    asks for the predicted time and uncertainty shown on the TESS Transit
    Finder, which can differ from those of the TIC info file. When the
    measured or the predicted mid-transit time is typed in, the minutes early
    or late are worked out from the two; they are taken away again if the
    measured time is replaced by text. The button writes the notes file,
    replacing one that is already there.
    """

    def __init__(self, report):
        self.report = report
        # Whether the minutes early or late were worked out from the two times.
        self._timing_from_times = False
        predicted, tc_error = report.predicted_transit()

        def box(widget, description, **kwargs):
            return widget(
                description=description,
                style={"description_width": "190px"},
                layout={"width": "640px"},
                **kwargs,
            )

        self.observers = box(
            ipw.Text,
            "Observers/observatory",
            placeholder="for example: Ann Lee and Matt Craig/Feder",
        )
        self.coverage = box(
            ipw.Combobox,
            "Observed",
            value="a full",
            options=["a full", "an ingress", "an egress"],
        )
        self.measured_tc = box(
            ipw.Text,
            "Measured Tc",
            placeholder="Tc from the legend of your light curve plot, or N/A and why",
            continuous_update=False,
        )
        self.direction = box(
            ipw.Dropdown,
            "The event was",
            value="late",
            options=["on-time", "early", "late"],
        )
        self.minutes = box(
            ipw.Text, "Minutes early or late", placeholder="not needed if on-time"
        )
        self.depth = box(ipw.Text, "Depth (ppt)", placeholder="for example: 18")
        self.event = box(
            ipw.Combobox,
            "What was detected",
            value="event",
            options=["event", "ingress", "egress"],
        )
        self.neighbor = box(
            ipw.Text,
            "Neighbor in the aperture",
            placeholder='empty if none, or for example: dT=3.1 neighbor 1" SW',
        )
        self.aperture = box(
            ipw.Text,
            "Aperture radius (arcsec)",
            value=f"{report.typical_aperture.to_value('arcsec'):.1f}",
        )
        self.fwhm = box(
            ipw.Text,
            "Typical FWHM (arcsec)",
            value=f"{report.typical_fwhm.to_value('arcsec'):.1f}",
        )
        self.predicted_tc = box(
            ipw.Text,
            "Predicted Tc",
            value=short_bjd(predicted.tdb.jd),
            continuous_update=False,
        )
        self.tc_error = box(
            ipw.Text,
            "Its uncertainty (minutes)",
            # Three significant digits, never with an exponent.
            value=np.format_float_positional(
                tc_error.to_value("min"), precision=3, fractional=False, trim="-"
            ),
        )
        prediction_note = ipw.HTML(
            "The predicted Tc and its uncertainty come from your TIC info file. "
            "Use the ones on the TESS Transit Finder (TTF) if they differ."
        )
        self.neb_check = box(ipw.Text, "NEB check", value="No NEBcheck performed")
        self.remarks = box(
            ipw.Textarea,
            "Anything else (optional)",
            placeholder="for example: clouds, data left out, how the fit was done",
        )
        self.toi_number = box(
            ipw.Text,
            "TOI number (for the subject)",
            placeholder="for example: 5338",
        )
        self.write_button = ipw.Button(
            description="Write the notes file",
            button_style="success",
            layout={"width": "auto"},
        )
        self.write_button.on_click(lambda _: self.write())
        self.message = ipw.HTML()
        for time in (self.measured_tc, self.predicted_tc):
            time.observe(self._time_changed, names="value")
        self.box = ipw.VBox(
            [
                self.observers,
                self.coverage,
                prediction_note,
                self.predicted_tc,
                self.tc_error,
                self.measured_tc,
                self.direction,
                self.minutes,
                self.depth,
                self.event,
                self.neighbor,
                self.aperture,
                self.fwhm,
                self.neb_check,
                self.remarks,
                self.toi_number,
                self.write_button,
                self.message,
            ]
        )

    def _time_changed(self, _=None):
        """Work out the minutes early or late from the two mid-transit times."""
        late = minutes_late(self.measured_tc.value, self.predicted_tc.value)
        if late is None:
            if self._timing_from_times:
                self.direction.value, self.minutes.value = "late", ""
            self._timing_from_times = False
            return
        self._timing_from_times = True
        if abs(late) < 0.5:
            self.direction.value, self.minutes.value = "on-time", ""
        else:
            self.direction.value = "late" if late > 0 else "early"
            # Whole minutes, or tenths of a minute under ten minutes.
            self.minutes.value = f"{abs(late):.{0 if abs(late) >= 10 else 1}f}"

    def write(self):
        """Write the notes file from what is in the form, and show the text."""
        report = self.report
        text = observation_notes(
            observers=self.observers.value,
            coverage=self.coverage.value,
            date=report.names.utc_start,
            passband=report.names.filter,
            direction=self.direction.value,
            minutes=self.minutes.value,
            tc_error=self.tc_error.value,
            depth=self.depth.value,
            event=self.event.value,
            neighbor=self.neighbor.value,
            aperture=self.aperture.value,
            fwhm=self.fwhm.value,
            predicted_tc=short_bjd(self.predicted_tc.value.strip()),
            measured_tc=short_bjd(self.measured_tc.value.strip()),
            neb_check=self.neb_check.value,
            remarks=self.remarks.value,
        )
        path = report.folder / report.names.notes
        path.parent.mkdir(exist_ok=True)
        path.write_text(text, encoding="utf-8")
        subject = report.email_subject(self.toi_number.value)
        self.message.value = (
            f"Wrote <b>{path.name}</b>. Read it over and edit it before you send "
            "it; anything in [square brackets] still has to be filled in."
            f"<p>Subject line of the email: <b>{html.escape(subject)}</b></p>"
            f"<pre>{html.escape(text)}</pre>"
        )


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
