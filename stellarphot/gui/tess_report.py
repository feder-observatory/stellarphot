"""
The widgets for finishing the files of a TESS report.

The notebook ``tess-report-files.ipynb`` shows these. The parts of it that do
not need widgets are in `stellarphot.io.tess_report`.
"""

import html
from contextlib import chdir
from datetime import datetime
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

import ipywidgets as ipw
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.visualization import ZScaleInterval
from ipyautoui import AutoUi
from IPython.display import display
from pydantic import BaseModel, Field

from stellarphot.gui.comparison_functions import ComparisonViewer
from stellarphot.io.tess_report import minutes_late, observation_notes, short_bjd

__all__ = [
    "ComparisonLightCurves",
    "FieldImages",
    "ObservationNotes",
    "files_table",
    "problem",
]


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


class ComparisonLightCurves:
    """
    A plot of the light curves of comparison stars, with a list to pick them from.

    Parameters
    ----------
    report : `stellarphot.io.tess_report.TessReport`
        The report the plot is for.

    Attributes
    ----------
    box : `ipywidgets.VBox`
        The list of stars, the offset slider, the plot and the save button.

    stars : `ipywidgets.SelectMultiple`
        The list of the comparison stars that the relative flux used.

    offset : `ipywidgets.FloatSlider`
        The vertical distance between the light curves of adjacent stars.

    plot : `ipywidgets.Image`
        The plot.

    Notes
    -----
    The stars selected to start with are those of
    `~stellarphot.io.tess_report.TessReport.default_comparison_stars`.
    """

    def __init__(self, report):
        self.report = report
        start = report.default_comparison_stars()
        self.stars = ipw.SelectMultiple(
            options=[(f"C{star}", star) for star in report.comparison_stars],
            value=start,
            rows=10,
            description="Stars",
        )
        # Redrawing takes a moment, so wait until the slider is let go.
        self.offset = ipw.FloatSlider(
            min=0,
            max=0.5,
            step=0.01,
            value=report.comparison_offset(start),
            description="Offset",
            continuous_update=False,
        )
        self.plot = ipw.Image(format="png", layout={"max_width": "100%"})
        self.save_button = ipw.Button(
            description="Save this plot",
            button_style="success",
            layout={"width": "auto"},
        )
        self.message = ipw.HTML()
        for control in (self.stars, self.offset):
            control.observe(self._draw, names="value")
        self.save_button.on_click(lambda _: self.save())
        self.box = ipw.VBox(
            [self.stars, self.offset, self.plot, self.save_button, self.message]
        )
        self._draw()

    def _draw(self, _=None):
        """Draw the plot of the selected stars, or ask for a star if none is."""
        if not self.stars.value:
            self.plot.layout.display = "none"
            self.message.value = "Select at least one star in the list."
            return
        figure = self.report.plot_comparison_lightcurves(
            self.stars.value, self.offset.value
        )
        png = BytesIO()
        figure.savefig(png, facecolor="w")
        self.plot.value = png.getvalue()
        self.plot.layout.display = None
        name = self.report.names.compstar_lightcurves
        self.message.value = f"<b>Save this plot</b> writes {name}."

    def save(self):
        """Write the plot of the selected stars to the report folder."""
        # With no star selected the message already says to select one.
        if self.stars.value:
            path = self.report.folder / self.report.names.compstar_lightcurves
            self.report.folder.mkdir(exist_ok=True)
            path.write_bytes(self.plot.value)
            self.message.value = f"Wrote <b>{path.name}</b>."


class _NotesFields(BaseModel):
    """The boxes of the notes form, in order; each ``tooltip`` is plain text."""

    observers: str = Field(
        "",
        title="Observers",
        json_schema_extra={
            "tooltip": (
                "First and last names of the observers. SG1 needs a named person to "
                'ask later, so not "we" or only a team name.'
            ),
            "placeholder": "for example: Ann Lee and Matt Craig",
        },
    )
    observatory: str = Field(
        "",
        title="Observatory",
        json_schema_extra={
            "tooltip": (
                "The observatory's short name, which goes after the observers and a "
                "slash. It starts as the name of the observatory saved with your "
                "photometry."
            ),
            "placeholder": "for example: Feder",
        },
    )
    coverage: Literal["full", "ingress", "egress"] = Field(
        "full",
        title="Observed",
        json_schema_extra={
            "tooltip": (
                "How much of the predicted transit the night covered: all of it, only"
                " its start (ingress) or only its end (egress)."
            ),
        },
    )
    gapped: bool = Field(
        False,
        title="Gapped",
        json_schema_extra={
            "tooltip": "Tick if there is any break in the data.",
            "indent": False,
        },
    )
    nominal: bool = Field(
        False,
        title="Nominal",
        json_schema_extra={
            "tooltip": (
                "Tick only if you saw a different part of the transit than was "
                "predicted, e.g. only a late ingress when a full was predicted. Leave"
                " Observed at what was predicted. Not for a full transit that is just"
                " early or late."
            ),
            "indent": False,
        },
    )
    predicted_tc: str = Field(
        "",
        title="Predicted Tc",
        description=(
            "This and its uncertainty come from your TIC info file. Use the "
            "ones on the TESS Transit Finder (TTF) if they differ."
        ),
        json_schema_extra={
            "tooltip": (
                "The predicted middle of the transit. If you have typed in a measured"
                " Tc, press Enter after changing this to redo the minutes early or "
                "late."
            ),
            "continuous_update": False,
        },
    )
    tc_error: str = Field(
        "",
        title="Its uncertainty (minutes)",
        json_schema_extra={
            "tooltip": (
                "The number of sigma is the minutes early or late divided by this."
            ),
        },
    )
    measured_tc: str = Field(
        "",
        title="Measured Tc",
        json_schema_extra={
            "tooltip": (
                "From the legend of your light curve plot; press Enter to work out "
                "the minutes early or late. A Tc in [square brackets] was not "
                "measured: run Second exoplanet model fit again with "
                "keep_transit_time_fixed=False, or type N/A and why."
            ),
            "placeholder": (
                "Tc from the legend of your light curve plot, or N/A and why"
            ),
            "continuous_update": False,
        },
    )
    direction: Literal["on-time", "early", "late"] = Field(
        "late",
        title="The event was",
        json_schema_extra={
            "tooltip": (
                "Compared with the predicted Tc. Filled in from the measured Tc; "
                "without one, choose it yourself."
            ),
        },
    )
    minutes: str = Field(
        "",
        title="Minutes early or late",
        json_schema_extra={
            "tooltip": (
                "Filled in from the measured Tc. Without one, measure on the plot "
                "from the predicted Tc to the middle of the dip (0.01 days is 14.4 "
                "minutes), or compare your ingress or egress time with the TTF."
            ),
            "placeholder": "not needed if on-time",
        },
    )
    depth: str = Field(
        "",
        title="Depth (ppt)",
        json_schema_extra={
            "tooltip": (
                "1000 times the (Rp/R*)^2 in the plot legend; at most one decimal "
                "place, usually none above 5 ppt. In [square brackets] there, the "
                "depth was held fixed, not measured."
            ),
            "placeholder": "for example: 18",
        },
    )
    event: str = Field(
        "event",
        title="What was detected",
        examples=["event", "ingress", "egress"],
        json_schema_extra={
            "tooltip": (
                "event, ingress or egress, or your own words (clear the box to see "
                "the choices). If the detection is not clear, edit the text afterward"
                ' to put "possibly", "likely" or "tentatively" before "detected".'
            ),
        },
    )
    neighbor: str = Field(
        "",
        title="Neighbor in the aperture",
        json_schema_extra={
            "tooltip": (
                "Leave empty only after checking no other star is in the aperture. "
                "Else give its dT (TESS magnitudes fainter), distance and direction, "
                "from the Aladin tool linked from the TTF."
            ),
            "placeholder": 'empty if none, or for example: dT=3.1 neighbor 1" SW',
        },
    )
    aperture: str = Field(
        "",
        title="Aperture radius (arcsec)",
        json_schema_extra={
            "tooltip": "The target's median over the night, from your photometry.",
        },
    )
    fwhm: str = Field(
        "",
        title="Typical FWHM (arcsec)",
        json_schema_extra={
            "tooltip": "The target's median over the night, from your photometry.",
        },
    )
    neb_check: str = Field(
        "No NEBcheck performed",
        title="NEB check",
        json_schema_extra={
            "tooltip": (
                "If you checked, name the stars NOT cleared, e.g. NEBcheck stars not "
                "cleared: TIC 123456789, or NEBcheck stars not cleared: none."
            ),
        },
    )
    remarks: str = Field(
        "",
        title="Anything else (optional)",
        json_schema_extra={
            "tooltip": "Added as a last paragraph, after the numbered items.",
            "placeholder": "for example: clouds, data left out, how the fit was done",
            "autoui": "ipywidgets.Textarea",
        },
    )
    toi_number: str = Field(
        "",
        title="TOI number (for the subject)",
        json_schema_extra={
            "tooltip": "Used only in the subject line. Type it in if the box is empty.",
            "placeholder": "for example: 5338",
        },
    )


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

    ui : `ipyautoui.AutoUi`
        The form. Its ``value`` is what is in the boxes, by name, and its
        ``di_widgets`` are the boxes.

    Notes
    -----
    The aperture radius, star width and predicted mid-transit time, with its
    uncertainty, start with the values from the files of the report, as do
    the name of the observatory, if the photometry has one, and the TOI
    number, if the TIC info file has it. TFOP SG1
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
        observatory = report.photometry.observatory
        start = dict(
            observatory=observatory.name if observatory else "",
            aperture=f"{report.typical_aperture.to_value('arcsec'):.1f}",
            fwhm=f"{report.typical_fwhm.to_value('arcsec'):.1f}",
            predicted_tc=short_bjd(predicted.tdb.jd),
            # Three significant digits, never with an exponent.
            tc_error=np.format_float_positional(
                tc_error.to_value("min"), precision=3, fractional=False, trim="-"
            ),
            toi_number=report.toi.toi_number,
        )
        # The form's own save buttons would not write the notes file, and its
        # mark for valid values says nothing when any text is valid.
        self.ui = AutoUi(
            _NotesFields,
            value=start,
            show_savebuttonbar=False,
            show_title=False,
            show_description=False,
        )
        self.ui.is_valid.layout.display = "none"
        # Wide enough for the hints in the empty boxes. The mark after a title
        # shows that the box has help.
        for name, box in self.ui.di_widgets.items():
            box.layout.width = "450px"
            mark = f' <span title="{html.escape(box.tooltip)}">&#9432;</span>'
            self.ui.di_boxes[name].title += mark
        for time in ("measured_tc", "predicted_tc"):
            self.ui.di_widgets[time].observe(self._time_changed, names="value")
        self.write_button = ipw.Button(
            description="Write the notes file",
            button_style="success",
            layout={"width": "auto"},
        )
        self.write_button.on_click(lambda _: self.write())
        self.message = ipw.HTML()
        self.box = ipw.VBox([self.ui, self.write_button, self.message])

    def _time_changed(self, _=None):
        """Work out the minutes early or late from the two mid-transit times."""
        boxes = self.ui.di_widgets
        late = minutes_late(boxes["measured_tc"].value, boxes["predicted_tc"].value)
        if late is None:
            if self._timing_from_times:
                boxes["direction"].value, boxes["minutes"].value = "late", ""
            self._timing_from_times = False
            return
        self._timing_from_times = True
        if abs(late) < 0.5:
            boxes["direction"].value, boxes["minutes"].value = "on-time", ""
        else:
            boxes["direction"].value = "late" if late > 0 else "early"
            # Whole minutes, or tenths of a minute under ten minutes.
            boxes["minutes"].value = f"{abs(late):.{0 if abs(late) >= 10 else 1}f}"

    def write(self):
        """Write the notes file from what is in the form, and show the text."""
        report = self.report
        typed = dict(self.ui.value)
        toi_number = typed.pop("toi_number")
        for time in ("predicted_tc", "measured_tc"):
            typed[time] = short_bjd(typed[time].strip())
        text = observation_notes(
            date=report.names.utc_start, passband=report.names.filter, **typed
        )
        path = report.folder / report.names.notes
        path.parent.mkdir(exist_ok=True)
        path.write_text(text, encoding="utf-8")
        subject = report.email_subject(toi_number)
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
