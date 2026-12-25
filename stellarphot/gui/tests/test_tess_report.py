from contextlib import chdir
from pathlib import Path

import pytest

from stellarphot.gui.tess_report import FieldImages, files_table, problem
from stellarphot.io.tess_report import TessReport
from stellarphot.io.tests.test_tess_report import (
    labeled_photometry,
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


def test_files_table(report):
    # The table is how a student sees what is left to do. With only the seeing
    # profile made, that file should be shown as made, and a missing file
    # should name the notebook that makes it.
    report.make_seeing_profile()

    rows = files_table(report).value.split("<tr>")[2:]

    assert len(rows) == 6
    made = [row for row in rows if "in the folder" in row]
    assert len(made) == 1
    assert report.names.seeing_profile in made[0]
    missing = next(row for row in rows if report.names.lightcurve in row)
    assert "Second exoplanet model fit" in missing
