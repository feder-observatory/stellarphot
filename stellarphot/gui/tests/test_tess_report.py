from pathlib import Path

import pytest

from stellarphot.gui.tess_report import FieldImages, files_table, problem
from stellarphot.io.tess_report import TessReport
from stellarphot.io.tests.test_tess_report import labeled_photometry, write_inputs


@pytest.fixture
def report(tmp_path):
    photometry = labeled_photometry()
    # Move the stars toward the target, star 1, so that all are on the image.
    for name in ("ra", "dec"):
        photometry[name] = photometry[name][0] + (
            (photometry[name] - photometry[name][0]) / 50
        )
    return TessReport.from_files(*write_inputs(photometry, tmp_path))


@pytest.fixture
def field_images(report, tmp_path, monkeypatch):
    # The working directory is not the folder of the files.
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    return FieldImages(report)


def test_problem(mocker):
    display = mocker.patch("stellarphot.gui.tess_report.display")
    problem("Not <fine>")
    shown = display.call_args.args[0].value
    assert "color: #c00000" in shown
    assert "Not &lt;fine&gt;" in shown


def test_field_images_shows_the_stars_of_the_source_list(field_images):
    # Star 18, which was not in the source list, is not shown. Star 2, a known
    # variable, and star 4, a comparison star that was not used, are.
    stars = field_images.viewer.generate_table()
    assert dict(stars["star_id", "marker name"].iterrows()) == {
        1: "TESS Targets",
        2: "VSX",
        4: "APASS comparison",
        6: "APASS comparison",
        9: "APASS comparison",
        12: "APASS comparison",
        15: "TESS Targets",
    }
    # Nothing is written to the working directory.
    assert list(Path.cwd().iterdir()) == []


def test_field_images_starts_on_the_whole_field(field_images):
    # The whole field can be saved without clicking a view button first.
    assert field_images.showing == "field"
    assert not field_images.save_button.disabled
    # The star names are on.
    assert field_images.viewer._show_labels_button.value


def test_field_images_save(field_images, report, mocker):
    # The picture comes from the browser, which a test does not have.
    figure = field_images.viewer.iw._astro_im._figure
    mocker.patch.object(
        type(figure), "get_png_data", lambda _, write_png: write_png(b"a picture")
    )
    field_path = report.folder / report.names.field_image
    zoom_path = report.folder / report.names.field_image_zoom

    field_images.save_button.click()
    assert field_path.read_bytes() == b"a picture"
    assert field_path.name in field_images.message.value
    assert not zoom_path.exists()

    field_images.zoom_button.click()
    assert not field_images.viewer._show_labels_button.value
    field_images.save_button.click()
    assert zoom_path.read_bytes() == b"a picture"

    field_images.whole_button.click()
    assert field_images.showing == "field"
    assert field_images.viewer._show_labels_button.value


def test_files_table(report):
    report.make_seeing_profile()

    rows = files_table(report).value.split("<tr>")[2:]

    assert len(rows) == 6
    made = [row for row in rows if "in the folder" in row]
    assert len(made) == 1
    assert report.names.seeing_profile in made[0]
    missing = next(row for row in rows if report.names.lightcurve in row)
    assert "Second exoplanet model fit" in missing
