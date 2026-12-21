import base64
from copy import deepcopy

import ipywidgets as ipw
import matplotlib.pyplot as plt
import numpy as np
import pytest
from astropy.nddata import CCDData
from photutils.datasets import make_noise_image

from stellarphot.gui import (
    seeing_profile_functions as spf,
)
from stellarphot.gui.seeing_profile_functions import (
    AP_SETTING_NEEDS_SAVE,
    AP_SETTING_SAVED,
    NEEDS_STAR_CLICK_MESSAGE,
)
from stellarphot.photometry.tests.fake_image import make_gaussian_sources_image
from stellarphot.photometry.tests.test_profiles import RANDOM_SEED, SHAPE
from stellarphot.settings import (
    Camera,
    Observatory,
    PhotometryApertures,
    PhotometryWorkingDirSettings,
    settings_files,  # This import is needed for mocking
)
from stellarphot.settings.constants import (
    TEST_CAMERA_VALUES,
)

TEST_CAMERA_VALUES = deepcopy(TEST_CAMERA_VALUES)


# Every test in this module runs in a temporary directory because the widgets
# tested here save settings and source lists to the working directory.
pytestmark = pytest.mark.usefixtures("change_to_tmp_dir")


def make_profile_widget(tmp_path):
    """
    Make a seeing profile widget with the test camera.
    """
    return spf.SeeingProfileWidget(
        camera=Camera(**TEST_CAMERA_VALUES), _testing_path=tmp_path
    )


def graph_outputs(profile_widget):
    """
    The three ``Output`` widgets that hold the seeing profile, net counts
    and SNR graphs.
    """
    return [
        profile_widget.seeing_profile_plot,
        profile_widget.curve_growth_plot,
        profile_widget.snr_plot,
    ]


def make_click_event(x, y):
    """
    Make a bqplot mouse-click payload like the one the front end sends.
    """
    return {"event": "click", "domain": {"x": x, "y": y}}


def load_test_image(profile_widget, tmp_path, stars=None):
    """
    Write an image of ``stars`` (only noise if ``stars`` is None) to
    ``test.fits`` and load it into the widget.
    """
    if stars is None:
        image = make_noise_image(SHAPE, mean=10, stddev=1, seed=RANDOM_SEED)
    else:
        image = make_gaussian_sources_image(SHAPE, stars) + make_noise_image(
            SHAPE, mean=10, stddev=100, seed=RANDOM_SEED
        )
    ccd = CCDData(image, unit="adu")
    ccd.header["exposure"] = 30.0
    ccd.header["object"] = "test"
    ccd.write(tmp_path / "test.fits")

    profile_widget.fits_file.set_file("test.fits", tmp_path)
    profile_widget.load_fits()


def click(profile_widget, x, y):
    """
    Send the widget the message the bqplot front end sends for a click.
    """
    profile_widget._on_click_message(
        profile_widget.iw._astro_im.interaction, make_click_event(x, y), []
    )


def click_first_star(profile_widget, tmp_path, stars):
    """
    Load an image of ``stars`` and click the first one.
    """
    load_test_image(profile_widget, tmp_path, stars)
    click(profile_widget, stars["x_mean"][0], stars["y_mean"][0])


def test_seeing_profile_object_creation():
    # This test simply makes sure we can create the object
    profile_widget = spf.SeeingProfileWidget()
    assert isinstance(profile_widget.box, ipw.Box)


@pytest.fixture(autouse=True)
def fake_settings_dir(mocker, tmp_path):
    # See test_settings_files.py for more information on this fixture.
    # It makes a fake settings directory for each test to use.

    # stellarphot is added to the name of the directory to make sure we start
    # without a stellarphot directory for each test.
    mocker.patch.object(
        settings_files.PlatformDirs, "user_data_dir", tmp_path / "stellarphot"
    )


def test_seeing_profile_properties(tmp_path, profile_stars):
    # Here we make a seeing profile then load an image.
    profile_widget = make_profile_widget(tmp_path)

    # The widget starts in variable-aperture mode, with that mode's defaults,
    # and without claiming there are unsaved changes.
    variable_defaults = PhotometryApertures(variable_aperture=True).model_dump()
    assert profile_widget.aperture_settings.value == variable_defaults
    assert not profile_widget.aperture_settings.savebuttonbar.unsaved_changes
    assert AP_SETTING_NEEDS_SAVE not in profile_widget.ap_title.value

    click_first_star(profile_widget, tmp_path, profile_stars)

    # Check that a couple of properties are set correctly
    assert profile_widget.object_name == "test"
    assert profile_widget.exposure == 30.0

    # The FWHM should be close to 9.6
    ap_value = profile_widget.aperture_settings.value
    assert 9 < ap_value["fwhm_estimate"] < 10

    # The click keeps variable-aperture mode and its defaults (multiples of
    # the FWHM). See #654.
    assert ap_value["variable_aperture"] is True
    for name in ["radius", "gap", "annulus_width"]:
        assert ap_value[name] == variable_defaults[name]

    # The click also marks the star. The style must be set explicitly:
    # the astro-image-display-api default size is 5, half the size this
    # marker has always rendered at.
    aperture_style = profile_widget.iw.get_catalog_style(catalog_label="aperture")
    assert aperture_style["shape"] == "circle"
    assert aperture_style["color"] == "red"
    assert aperture_style["size"] == 10

    # Get a copy of the current aperture settings
    phot_aps = dict(profile_widget.aperture_settings.value)
    new_radius = phot_aps["radius"] + 0.5
    # Change the radius by directly setting the value of the widget that holds
    # the value. That ends up being nested fairly deeply...
    profile_widget.aperture_settings.di_widgets["radius"].value = new_radius

    # Make sure the settings are updated
    phot_aps["radius"] = new_radius
    assert profile_widget.aperture_settings.value == phot_aps


def test_seeing_profile_click_fixed_aperture(tmp_path, profile_stars):
    # When the variable_aperture box is unchecked before a star click, the
    # click should keep it unchecked and set the radius to 1.5 times the FWHM
    # in pixels, with the fixed-pixel gap and annulus width.
    profile_widget = make_profile_widget(tmp_path)

    # Uncheck the variable_aperture box, as a user would, before clicking.
    profile_widget.aperture_settings.di_widgets["variable_aperture"].value = False

    click_first_star(profile_widget, tmp_path, profile_stars)

    ap_value = profile_widget.aperture_settings.value
    fwhm = profile_widget.rad_prof.FWHM
    assert ap_value["variable_aperture"] is False
    assert ap_value["radius"] == np.round(1.5 * fwhm, 0)
    assert ap_value["gap"] == 5
    assert ap_value["annulus_width"] == 15
    assert ap_value["fwhm_estimate"] == fwhm


def test_load_fits_logs_matched_exposure_keyword(caplog, tmp_path):
    # load_fits searches the header for one of several candidate exposure
    # keywords (EXPOSURE, EXPTIME, ...). Once it finds one it should log
    # which keyword it used, so the source of the exposure time is
    # auditable. See #606.
    profile_widget = make_profile_widget(tmp_path)

    image = make_noise_image(SHAPE, mean=10, stddev=1, seed=RANDOM_SEED)
    ccd = CCDData(image, unit="adu")
    ccd.header["EXPTIME"] = 30.0
    ccd.header["object"] = "test"
    file_name = tmp_path / "test.fits"
    ccd.write(file_name)

    profile_widget.fits_file.set_file("test.fits", tmp_path)
    with caplog.at_level("INFO"):
        profile_widget.load_fits()

    matches = [
        record.message
        for record in caplog.records
        if "exposure keyword" in record.message
    ]
    assert matches, "No log message reporting the matched exposure keyword"
    assert any("EXPTIME" in message for message in matches)


def test_seeing_profile_save_apertures(tmp_path, profile_stars):
    # Make sure that saving partial photometery settings works
    phot_settings = PhotometryWorkingDirSettings()

    # There should be no saved settings...
    with pytest.raises(ValueError, match="does not exist"):
        phot_settings.load()

    profile_widget = make_profile_widget(tmp_path)
    click_first_star(profile_widget, tmp_path, profile_stars)

    profile_widget.save()
    assert not profile_widget.aperture_settings.savebuttonbar.unsaved_changes

    settings = phot_settings.load()
    assert settings.camera == Camera(**TEST_CAMERA_VALUES)
    assert settings.photometry_apertures == PhotometryApertures(
        **profile_widget.aperture_settings.value
    )


def test_seeing_profile_save_writes_widget_radius_to_settings_file(
    tmp_path, profile_stars
):
    # Combines test_seeing_profile_save_apertures (save() then load() the
    # settings file) with the radius-widget change in
    # test_seeing_profile_save_box_title (setting di_widgets["radius"].value
    # directly, the way the aperture-radius UI control does) to check the
    # full GUI -> pipeline value flow: a value entered in the radius widget
    # ends up in the saved PhotometryWorkingDirSettings.
    profile_widget = make_profile_widget(tmp_path)
    click_first_star(profile_widget, tmp_path, profile_stars)

    new_radius = profile_widget.aperture_settings.value["radius"] + 5
    profile_widget.aperture_settings.di_widgets["radius"].value = new_radius

    profile_widget.save()

    settings = PhotometryWorkingDirSettings().load()
    assert settings.photometry_apertures.radius == new_radius


def test_seeing_profile_save_box_title(tmp_path, profile_stars):
    # Save box title ends with different characters depending on whether values
    # need to be saved.
    profile_widget = make_profile_widget(tmp_path)
    click_first_star(profile_widget, tmp_path, profile_stars)
    profile_widget.aperture_settings.di_widgets["radius"].value = 3

    assert profile_widget.aperture_settings.savebuttonbar.unsaved_changes
    assert AP_SETTING_NEEDS_SAVE in profile_widget.ap_title.value

    profile_widget.save()
    assert AP_SETTING_SAVED in profile_widget.ap_title.value


def test_seeing_profile_save_disabled_until_star_clicked(tmp_path):
    # The width estimate can only be set by clicking a star, and its default
    # is far too small for real images, so saving waits for a click. Editing
    # a value or toggling the variable_aperture box must not enable saving.
    profile_widget = make_profile_widget(tmp_path)
    save_bar = profile_widget.aperture_settings.savebuttonbar
    assert save_bar.bn_save.disabled
    assert NEEDS_STAR_CLICK_MESSAGE in save_bar.message.value

    profile_widget.aperture_settings.di_widgets["radius"].value = 2.5
    profile_widget.aperture_settings.di_widgets["variable_aperture"].value = False
    assert save_bar.unsaved_changes
    assert save_bar.bn_save.disabled
    assert NEEDS_STAR_CLICK_MESSAGE in save_bar.message.value


def test_seeing_profile_save_before_star_click_writes_nothing(tmp_path):
    profile_widget = make_profile_widget(tmp_path)
    profile_widget.save()

    with pytest.raises(ValueError, match="does not exist"):
        PhotometryWorkingDirSettings().load()
    message = profile_widget.aperture_settings.savebuttonbar.message.value
    assert NEEDS_STAR_CLICK_MESSAGE in message


def test_seeing_profile_star_click_enables_save(tmp_path, profile_stars):
    profile_widget = make_profile_widget(tmp_path)
    # An edit before the click leaves unsaved_changes already set, so the
    # click itself does not change it.
    profile_widget.aperture_settings.di_widgets["radius"].value = 2.5

    click_first_star(profile_widget, tmp_path, profile_stars)

    save_bar = profile_widget.aperture_settings.savebuttonbar
    assert not save_bar.bn_save.disabled
    assert NEEDS_STAR_CLICK_MESSAGE not in save_bar.message.value


def test_seeing_profile_error_messages_no_star(tmp_path, capsys):
    # Make sure the appropriate error message is displayed when a click happens on
    # a region with no star, and that the message only appears once.
    profile_widget = make_profile_widget(tmp_path)
    # An image with no stars
    load_test_image(profile_widget, tmp_path)

    star_loc_x, star_loc_y = SHAPE[0] // 2, SHAPE[1] // 2
    assert len(profile_widget.error_console.outputs) == 0

    # Clicking once should generate an error...
    click(profile_widget, star_loc_x, star_loc_y)
    assert len(profile_widget.error_console.outputs) == 1
    assert (
        "No star found at this location"
        in profile_widget.error_console.outputs[0]["data"]["text/plain"]
    )

    # Clicking a second time should also just have one error
    click(profile_widget, star_loc_x, star_loc_y)
    assert len(profile_widget.error_console.outputs) == 1

    # With no star found there is still nothing to save.
    assert profile_widget.aperture_settings.savebuttonbar.bn_save.disabled

    # The message reaches the user through error_console only; it should
    # not also be printed to stdout. (Other widgets write terminal control
    # sequences to stdout, so only check for the message itself.)
    assert "No star found" not in capsys.readouterr().out


def test_seeing_profile_click_puts_one_image_in_each_graph(tmp_path, profile_stars):
    # Each of the three graph panels should hold exactly one PNG image after
    # a click, and a second click should replace it, not add another.
    profile_widget = make_profile_widget(tmp_path)
    load_test_image(profile_widget, tmp_path, profile_stars)

    for star in (0, 1):
        click(
            profile_widget,
            profile_stars["x_mean"][star],
            profile_stars["y_mean"][star],
        )
        for output in graph_outputs(profile_widget):
            assert len(output.outputs) == 1
            png = base64.b64decode(output.outputs[0]["data"]["image/png"])
            assert png.startswith(b"\x89PNG")


def test_seeing_profile_click_without_camera_shows_message(tmp_path, profile_stars):
    # The net counts and SNR graphs need a camera. With none chosen, a click
    # should still draw the seeing profile and put a message in the other
    # two panels, not raise part way through drawing.
    profile_widget = spf.SeeingProfileWidget(_testing_path=tmp_path)
    click_first_star(profile_widget, tmp_path, profile_stars)

    profile, *need_camera = graph_outputs(profile_widget)
    assert "image/png" in profile.outputs[0]["data"]
    for output in need_camera:
        assert len(output.outputs) == 1
        assert "camera" in output.outputs[0]["text"]


def test_seeing_profile_graphs_not_known_to_pyplot(tmp_path, profile_stars):
    # The graphs must not be pyplot figures. In a kernel that handles widget
    # messages on more than one thread, the inline backend shows and closes
    # every pyplot figure after each message, which can happen while the
    # graphs are being drawn (#805).
    plt.close("all")
    profile_widget = make_profile_widget(tmp_path)
    click_first_star(profile_widget, tmp_path, profile_stars)
    # Changing the settings redraws the graphs too.
    profile_widget.aperture_settings.di_widgets["radius"].value = 3

    assert plt.get_fignums() == []


def test_seeing_profile_graphs_drawn_once_per_change(tmp_path, profile_stars, mocker):
    # The first click used to draw the graphs twice: once because it
    # changes the aperture settings and once more at the end of the click.
    profile_widget = make_profile_widget(tmp_path)
    draw = mocker.spy(profile_widget, "_update_plots")

    click_first_star(profile_widget, tmp_path, profile_stars)
    assert draw.call_count == 1

    # A click on another star changes the settings again...
    click(profile_widget, profile_stars["x_mean"][1], profile_stars["y_mean"][1])
    assert draw.call_count == 2

    # ...and a click on the same star leaves them as they are, but the
    # graphs are still redrawn.
    click(profile_widget, profile_stars["x_mean"][1], profile_stars["y_mean"][1])
    assert draw.call_count == 3

    # Changing a setting without a click redraws as well.
    profile_widget.aperture_settings.di_widgets["radius"].value = 3
    assert draw.call_count == 4


def test_click_dispatcher_ignores_non_click_events(tmp_path, profile_stars):
    # Mouse messages other than clicks should not trigger the profile
    # calculation.
    profile_widget = make_profile_widget(tmp_path)
    load_test_image(profile_widget, tmp_path, profile_stars)

    star_loc_x, star_loc_y = profile_stars["x_mean"][0], profile_stars["y_mean"][0]
    profile_widget._on_click_message(
        profile_widget.iw._astro_im.interaction,
        {"event": "mousemove", "domain": {"x": star_loc_x, "y": star_loc_y}},
        [],
    )

    # No profile should have been computed
    assert profile_widget.rad_prof is None


def test_seeing_profile_no_observatory():
    # This test checks that with no observatory set, there is no TESS
    # related box displayed.
    profile_widget = spf.SeeingProfileWidget()
    assert profile_widget.save_toggle is None
    assert profile_widget.tess_box.layout.visibility == "hidden"


@pytest.mark.parametrize("tess_code", [None, "dummy"])
def test_seeing_profile_with_observatory(tess_code):
    # Test two cases here:
    #  1. The observatory has TESS_telescope_code set to a string
    #  2. The observatory has TESS_telescope_code set to None
    observatory = Observatory(
        name="test",
        latitude=0.0,
        longitude=0.0,
        elevation="0.0 m",
        TESS_telescope_code=tess_code,
    )
    profile_widget = spf.SeeingProfileWidget(observatory=observatory)
    if tess_code is None:
        assert profile_widget.save_toggle is None
    else:
        assert isinstance(profile_widget.save_toggle, ipw.ToggleButton)
