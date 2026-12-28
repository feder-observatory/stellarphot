import html
from contextlib import chdir
from pathlib import Path

import pytest

from stellarphot.gui.tess_report import (
    ComparisonLightCurves,
    FieldImages,
    ObservationNotes,
    files_table,
    problem,
)
from stellarphot.io.tess_report import TessReport
from stellarphot.io.tests.test_tess_report import (
    labeled_photometry,
    night_with_transit,
    photometry_with_seven_comparisons,
    star_coord,
    write_inputs,
    write_tic_info,
)


def photometry_on_image():
    """The sample photometry with every star on the image of `write_inputs`."""
    photometry = labeled_photometry()
    for name in ("ra", "dec"):
        photometry[name] = photometry[name][0] + (
            (photometry[name] - photometry[name][0]) / 50
        )
    return photometry


@pytest.fixture
def report(tmp_path):
    return TessReport.from_files(*write_inputs(photometry_on_image(), tmp_path))


@pytest.fixture
def field_images(report, tmp_path):
    # The working directory is not the folder of the files.
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    with chdir(elsewhere):
        yield FieldImages(report)


def test_problem(mocker):
    # The messages contain file names and error text. This checks that they are
    # shown in red, and that a "<" in one is shown rather than read as HTML.
    display = mocker.patch("stellarphot.gui.tess_report.display")
    problem("Not <fine>")
    shown = display.call_args.args[0].value
    assert "color: #c00000" in shown
    assert "Not &lt;fine&gt;" in shown


def test_field_images_shows_the_stars_of_the_source_list(field_images):
    # The field image should mark the stars the student chose, and making it
    # should not leave stray files next to the student's notebook.
    #
    # Star 18 was not in the source list. Star 2, a known variable, and star 4,
    # a comparison star that was not used, were.
    shown = field_images.viewer.generate_table()["star_id"]
    assert set(shown) == {1, 2, 4, 6, 9, 12, 15}
    # Nothing is written to the working directory.
    assert list(Path.cwd().iterdir()) == []


def test_field_images_of_the_copy_of_the_image(tmp_path):
    # On a later visit a student may choose the compressed copy of the image
    # in the report folder as the image. The field images must be drawn from
    # it just as they are from the image itself.
    paths = write_inputs(photometry_on_image(), tmp_path)
    copy = TessReport.from_files(*paths).copy_image()

    images = FieldImages(TessReport.from_files(copy, *paths[1:]))

    assert set(images.viewer.generate_table()["star_id"]) == {1, 2, 4, 6, 9, 12, 15}


def test_field_images_circles_the_target(tmp_path):
    # With two TESS targets in the source list, the report's images could mark
    # the wrong star as the target.
    #
    # Star 1 comes first in the source list but the TIC target is star 15.
    photometry = photometry_on_image()
    paths = write_inputs(photometry, tmp_path)
    target = star_coord(photometry, 15)
    write_tic_info(target, paths[1])

    field_images = FieldImages(TessReport.from_files(*paths))
    field_images.zoom_button.click()

    image_widget = field_images.viewer.iw
    x, y = image_widget.get_image().wcs.world_to_pixel(target)
    marks = image_widget._astro_im._scatter_marks
    circles = [mark for name, mark in marks.items() if name.startswith("__circle__")]
    # The 2.5 arcmin circle and the aperture
    assert len(circles) == 2
    for circle in circles:
        assert (circle.x.min() + circle.x.max()) / 2 == pytest.approx(x, abs=0.1)
        assert (circle.y.min() + circle.y.max()) / 2 == pytest.approx(y, abs=0.1)


def test_field_images_save(field_images, report, mocker):
    # Each picture must end up in the file named for its view, even if the
    # student clicks again before it is saved.
    #
    # The picture comes from the browser, which a test does not have. It
    # arrives some time after it is asked for.
    figure = field_images.viewer.iw._astro_im._figure
    ask = mocker.patch.object(type(figure), "get_png_data")
    field_path = report.folder / report.names.field_image
    zoom_path = report.folder / report.names.field_image_zoom
    buttons = [
        field_images.whole_button,
        field_images.zoom_button,
        field_images.save_button,
    ]

    # The whole field, with the star names, can be saved right away.
    assert field_images.viewer._show_labels_button.value
    assert not any(button.disabled for button in buttons)
    field_images.save_button.click()
    # Another view or save now could put this picture in the wrong file.
    assert all(button.disabled for button in buttons)
    assert "run this cell again" in field_images.message.value
    assert not field_path.exists()

    # Clicks already on their way when the buttons went off are ignored.
    message = field_images.message.value
    field_images.zoom_button.click()
    field_images.save_button.click()
    assert field_images.viewer._show_labels_button.value
    assert field_images.message.value == message
    ask.assert_called_once()

    write_png = ask.call_args.args[0]
    write_png(b"whole field")
    assert not any(button.disabled for button in buttons)
    assert f"Wrote <b>{field_path.name}</b>" in field_images.message.value

    field_images.zoom_button.click()
    assert not field_images.viewer._show_labels_button.value
    field_images.save_button.click()
    write_png = ask.call_args.args[0]
    write_png(b"zoomed in")
    assert field_path.read_bytes() == b"whole field"
    assert zoom_path.read_bytes() == b"zoomed in"

    field_images.whole_button.click()
    assert field_path.name in field_images.message.value


@pytest.fixture
def comparison_curves(tmp_path):
    photometry = photometry_with_seven_comparisons()
    return ComparisonLightCurves(night_with_transit(photometry, tmp_path))


def test_comparison_lightcurves_start(comparison_curves):
    # The list has every used comparison star, named as in the field image,
    # with the default stars selected, and a plot is already showing. The
    # largest scatter of a selected star is 0.009, so the offset starts at 0.04.
    stars = comparison_curves.stars
    assert [label for label, _ in stars.options] == [
        "C2",
        "C4",
        "C6",
        "C9",
        "C12",
        "C15",
        "C18",
    ]
    assert stars.value == (2, 4, 6, 9, 12)
    assert comparison_curves.offset.value == pytest.approx(0.04)
    assert bytes(comparison_curves.plot.value).startswith(b"\x89PNG")


def test_comparison_lightcurves_redraw_and_save(comparison_curves):
    # Changing the stars or the offset redraws the plot, and the button saves
    # the plot that is showing under its report name.
    report = comparison_curves.report
    path = report.folder / report.names.compstar_lightcurves
    first = comparison_curves.plot.value

    comparison_curves.stars.value = (6, 15)
    second = comparison_curves.plot.value
    assert second != first
    comparison_curves.offset.value = 0.2
    assert comparison_curves.plot.value not in (first, second)
    # Nothing is saved until the button is clicked.
    assert not path.exists()

    comparison_curves.save_button.click()

    assert path.read_bytes() == comparison_curves.plot.value
    assert f"Wrote <b>{path.name}</b>" in comparison_curves.message.value
    # After another change the plot showing is no longer the one saved.
    comparison_curves.offset.value = 0.1
    assert "Wrote" not in comparison_curves.message.value


def test_comparison_lightcurves_with_no_star_selected(comparison_curves):
    # With nothing selected there is nothing to plot, so the student is told
    # to select a star, no old plot stays on screen, and no file is written.
    comparison_curves.stars.value = ()
    assert comparison_curves.plot.layout.display == "none"
    comparison_curves.save_button.click()
    assert "Select at least one" in comparison_curves.message.value
    assert not comparison_curves.report.folder.exists()

    # The plot comes back when a star is selected.
    comparison_curves.stars.value = (6,)
    assert comparison_curves.plot.layout.display != "none"


def test_files_table(report):
    # The table is how a student sees what is left to do. With only the seeing
    # profile made, that file should be shown as made, and a missing file
    # should name the notebook that makes it.
    report.make_seeing_profile()

    rows = files_table(report).value.split("<tr>")[2:]

    assert len(rows) == 9
    made = [row for row in rows if "in the folder" in row]
    assert len(made) == 1
    assert report.names.seeing_profile in made[0]
    missing = next(row for row in rows if report.names.lightcurve in row)
    assert "Second exoplanet model fit" in missing


@pytest.fixture
def notes_form(tmp_path):
    return ObservationNotes(night_with_transit(labeled_photometry(), tmp_path))


def type_in(form, **typed):
    # Put text in boxes of the form, as a student typing it would.
    for name, text in typed.items():
        form.ui.di_widgets[name].value = text


def written_notes(form):
    # Click the button of the form and return the text of the notes file.
    form.write_button.click()
    path = form.report.folder / form.report.names.notes
    return path.read_text(encoding="utf-8")


def test_observation_notes_form(notes_form):
    # The form should start with what the files already say, and the button
    # should write the notes file from what is in the boxes and show the
    # subject line of the email. The notes are one sentence and five numbered
    # items in the layout TFOP SG1 asks for; the whole text is checked, since
    # it is sent as written.
    #
    # The target's aperture is 11 pixels and its width 7 pixels (medians over
    # the night), at 0.5 arcsec per pixel.
    report = notes_form.report
    start = notes_form.ui.value
    assert start["aperture"] == "5.5"
    assert start["fwhm"] == "3.5"
    assert start["predicted_tc"] == "8353.7500"
    assert start["tc_error"] == "14.5"
    # The TOI number is in the TIC info file, so it is not typed below.
    assert start["toi_number"] == "5338.01"
    # The observatory is the one saved with the photometry, so it is not typed
    # below either; it goes after the observers and a slash.
    assert start["observatory"] == "Feder Observatory"
    # Where the prediction came from is said beside its box.
    assert "TESS Transit Finder" in notes_form.ui.di_boxes["predicted_tc"].description

    # 0.01 days after the predicted time, which is uncertain by 14.5 minutes.
    type_in(
        notes_form,
        observers="Ann Lee and Sam Roe",
        depth="18",
        measured_tc="2458353.76",
    )
    text = written_notes(notes_form)
    assert text == (
        "Ann Lee and Sam Roe/Feder Observatory observed a full on 20180823 in SR "
        "and detected a 14 min (0.97σ) late 18 ppt event using an uncontaminated "
        '5.5" target aperture.\n'
        "\n"
        '1. Aperture radius = 5.5"\n'
        '2. Typical FWHM = 3.5"\n'
        "3. Predicted Tc = 8353.7500\n"
        "4. Measured Tc = 8353.7600\n"
        "5. No NEBcheck performed\n"
    )
    shown = notes_form.message.value
    assert f"Wrote <b>{report.names.notes}</b>" in shown
    assert "(TOI-5338.01) on UT2018.08.23" in shown
    assert "5. No NEBcheck performed" in shown


def test_coverage_and_what_was_detected(notes_form):
    # The coverage is one of three choices, and the two tick boxes add the words
    # TFOP SG1 allows before it. What was detected can be in the student's own
    # words, so that box must take text that is not one of its choices.
    assert notes_form.ui.di_widgets["coverage"].options == ("full", "ingress", "egress")
    type_in(notes_form, gapped=True, nominal=True, event="partial event")
    text = written_notes(notes_form)
    assert " observed a gapped nominal full on " in text
    assert " ppt partial event using " in text


def test_every_box_has_help(notes_form):
    # The help is only on the form, so each box needs hover text, and a mark
    # after its title, with the same text, to show that there is help.
    for name, box in notes_form.ui.di_widgets.items():
        assert box.tooltip, name
        mark = f'<span title="{html.escape(box.tooltip)}">&#9432;</span>'
        assert mark in notes_form.ui.di_boxes[name].html_title.value


@pytest.mark.parametrize(
    "measured,minutes,direction",
    [
        ("8353.76", "14", "late"),
        ("8353.74", "14", "early"),
        # Under ten minutes, tenths of a minute are kept.
        ("8353.7550", "7.2", "late"),
        ("8353.7502", "", "on-time"),
        # Not a time, so what the student chose is left alone.
        ("N/A, egress was 12 min early", "12", "early"),
    ],
)
def test_measured_time_fills_in_the_timing(notes_form, measured, minutes, direction):
    # How early or late the transit was is the main result of the report. When
    # the measured mid-transit time is typed in, the minutes and the direction
    # should be worked out from it rather than left to the student.
    type_in(notes_form, minutes="12", direction="early")

    type_in(notes_form, measured_tc=measured)

    assert notes_form.ui.value["minutes"] == minutes
    assert notes_form.ui.value["direction"] == direction


def test_uncertainty_of_the_prediction_can_be_changed(notes_form):
    # The number of sigma depends on the uncertainty of the predicted time. The
    # TIC info file may hold an older ephemeris than the one the observation
    # was planned with, so the uncertainty can be typed in.
    type_in(notes_form, minutes="28", tc_error="7")
    text = written_notes(notes_form)
    assert "a 28 min (4σ) late" in text


def test_neighbor_in_the_aperture_goes_in_the_sentence(notes_form):
    # The sentence is worded differently when another star is in the target
    # aperture: the star typed in the form is described after the aperture.
    type_in(notes_form, neighbor='dT=3.1 neighbor 1" SW')
    assert 'aperture that is contaminated with a dT=3.1 neighbor 1" SW.' in (
        written_notes(notes_form)
    )


def test_changing_the_predicted_time_fills_in_the_timing_again(notes_form):
    # The predicted time can be replaced by a newer prediction. The minutes
    # early or late must then follow it, or the sentence would disagree with
    # the two times under it; and both times are written the short way.
    type_in(notes_form, measured_tc="2458353.76")

    type_in(notes_form, predicted_tc="2458353.77")

    value = notes_form.ui.value
    assert (value["minutes"], value["direction"]) == ("14", "early")
    text = written_notes(notes_form)
    assert "3. Predicted Tc = 8353.7700\n4. Measured Tc = 8353.7600\n" in text


def test_timing_from_a_measured_time_goes_when_the_time_does(notes_form):
    # A student may type the time from the plot and then find that the fit did
    # not measure it, and replace it with "N/A". The minutes worked out from
    # the number must not stay behind in the sentence.
    type_in(notes_form, measured_tc="8353.7500")
    assert notes_form.ui.value["direction"] == "on-time"

    type_in(notes_form, measured_tc="N/A, the fit held Tc fixed")

    value = notes_form.ui.value
    assert (value["minutes"], value["direction"]) == ("", "late")
