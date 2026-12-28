import re
from types import SimpleNamespace

import matplotlib
import numpy as np
import pytest
from astropy import units as u
from astropy.table import QTable, vstack
from astropy.time import Time
from astropy.timeseries import TimeSeries, aggregate_downsample

from stellarphot.plotting import (
    plot_comparison_lightcurves,
    plot_transit_lightcurve,
)

pytest.importorskip("pytransit")
pytest.importorskip("lmfit")

from stellarphot.transit_fitting import (  # noqa: E402
    TransitModelFit,
    TransitModelOptions,
)

# The night used by these tests: three hours of 1-minute points, with a
# 5 ppt transit in the middle, binned into 10-minute bins for the fit.
_START_BJD = 2460000.6
_N_POINTS = 180
_DURATION = 0.06 * u.day
_BIN_SIZE = 10 * u.min
_NOISE = 0.01
_DEPTH = 0.005
# The error of each comparison star's flux, as a fraction of the flux. It
# falls steadily through the night.
_COMPARISON_ERROR = np.linspace(0.004, 0.002, _N_POINTS)
# The name the plot of this night is saved under when no path is given.
_DEFAULT_PLOT_NAME = "TIC123456789-01_2023-02-25_Paul-P-Feder-0.4m_rp_lightcurve.png"


def _make_night(seed=20261213):
    # The unbinned photometry the plot draws in its top row, and the binned
    # copy of it the model is fit to, built as the model-fit notebooks build
    # them. The scatter of the 1-minute points is more than twice the
    # scatter of the 10-minute bins.
    rng = np.random.default_rng(seed)
    bjd = Time(_START_BJD + np.arange(_N_POINTS) / 1440, format="jd", scale="tdb")
    midpoint = bjd[_N_POINTS // 2]

    in_transit = np.abs((bjd - midpoint).to_value(u.day)) < _DURATION.value / 2
    flux = 1 - _DEPTH * in_transit + rng.normal(0, _NOISE, _N_POINTS)

    photometry = QTable(
        {
            "bjd": bjd,
            "normalized_flux": flux,
            "normalized_flux_error": np.full(_N_POINTS, _NOISE),
            "airmass": np.linspace(1.5, 1.2, _N_POINTS),
            "xcenter": 500 + rng.normal(0, 0.5, _N_POINTS),
            "ycenter": 500 + rng.normal(0, 0.5, _N_POINTS),
            "comparison counts": 1e5 + rng.normal(0, 100, _N_POINTS),
            "sky_per_pix_avg": 100 + rng.normal(0, 1, _N_POINTS),
            "width": 4 + rng.normal(0, 0.1, _N_POINTS),
            "date-obs": ["2023-02-25"] * _N_POINTS,
            "passband": ["rp"] * _N_POINTS,
            "exposure": np.full(_N_POINTS, 60.0) * u.s,
            "aperture": np.full(_N_POINTS, 10.0) * u.pixel,
            "annulus_inner": np.full(_N_POINTS, 20.0) * u.pixel,
            "annulus_outer": np.full(_N_POINTS, 30.0) * u.pixel,
        }
    )

    series = TimeSeries(
        [
            photometry[name]
            for name in [
                "normalized_flux",
                "normalized_flux_error",
                "airmass",
                "width",
                "sky_per_pix_avg",
            ]
        ],
        time=bjd,
    )
    binned = aggregate_downsample(series, time_bin_size=_BIN_SIZE)
    binned = binned[~np.isnan(binned["normalized_flux"])]

    tess_info = SimpleNamespace(
        tic_id=123456789,
        duration=_DURATION,
        transit_time_for_observation=lambda _obs_times: midpoint,
    )

    return photometry, binned, tess_info, midpoint


def _make_model(binned, midpoint, model_options=None):
    # A transit model set up on the binned night; it does not need to be fit
    # for the plot to be drawn. The options say which parameters are held
    # fixed.
    mod = TransitModelFit()
    mod.setup_model(
        binned_data=binned,
        t0=midpoint.jd - 2400000,
        depth=1000 * _DEPTH,
        duration=_DURATION.to_value(u.day),
        period=3.0,
        model_options=model_options,
    )
    return mod


def _plot_night(model_options=None, **kwargs):
    # Draw the transit plot of the test night and return the axes, the
    # photometry and the model.
    photometry, binned, tess_info, midpoint = _make_night()
    mod = _make_model(binned, midpoint, model_options=model_options)
    plot_transit_lightcurve(photometry, mod, tess_info, _BIN_SIZE, **kwargs)
    ax = matplotlib.pyplot.gcf().axes[0]
    return ax, photometry, mod


def _predicted_ingress_and_egress():
    # The predicted start and end of the transit of the test night, in the
    # units of the plot's time axis (BJD - 2400000).
    half_duration = _DURATION.to_value(u.day) / 2
    middle = _START_BJD + (_N_POINTS // 2) / 1440 - 2400000
    return middle - half_duration, middle + half_duration


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    matplotlib.pyplot.close("all")


@pytest.fixture(autouse=True)
def saved_plot(mocker):
    # Stand in for savefig, so that no test here writes a plot file.
    return mocker.patch("stellarphot.plotting.transit_plots.plt.savefig")


def _legend_rms(label):
    return float(re.search(r"RMS=([0-9.]+)", label).group(1))


def _model_legend(ax):
    # The legend entry of the transit model line, the fourth line drawn.
    return ax.get_lines()[3].get_label()


def _assert_error_bars(ax, curves, errors):
    # Each curve has its own set of bars, centered on its points and reaching
    # one error above and below them.
    for bars, points, error in zip(ax.containers, curves, errors, strict=True):
        x, y = points.get_data()
        np.testing.assert_allclose(
            bars.lines[2][0].get_segments(),
            np.stack([np.c_[x, y - error], np.c_[x, y + error]], axis=1),
            rtol=0,
            atol=1e-6,
        )


def test_blue_row_rms_is_scatter_of_plotted_points():
    # The RMS shown for the top row must describe the points drawn in it.
    ax, photometry, mod = _plot_night()
    blue = ax.get_lines()[0]

    # The blue row is the unbinned flux...
    np.testing.assert_allclose(blue.get_ydata(), photometry["normalized_flux"])

    # ...and the RMS in its legend entry is the scatter of those points,
    # not of the binned points the model was fit to.
    unbinned_rms = np.std(photometry["normalized_flux"])
    binned_rms = np.std(mod.data)
    assert unbinned_rms > 2 * binned_rms
    assert _legend_rms(blue.get_label()) == pytest.approx(unbinned_rms, abs=1e-5)


@pytest.mark.parametrize("row_spacing", [None, 0.01])
def test_rows_are_spaced_by_row_spacing(row_spacing):
    # The lower rows are drawn row_spacing apart, whether it is given or not.
    kwargs = {} if row_spacing is None else {"row_spacing": row_spacing}
    ax, _, mod = _plot_night(**kwargs)
    # The default spacing is the one the plot has always used.
    spacing = 0.04 if row_spacing is None else row_spacing

    detrended_outside_transit = mod.data_detrended_outside_transit(
        *_predicted_ingress_and_egress()
    )
    detrended = mod.data_light_curve(detrend_by="all")
    detrended_model = mod.model_light_curve(detrend_by="all")
    _, red, green, green_model = ax.get_lines()[:4]

    # The red row is one spacing below the blue row, the green row two.
    np.testing.assert_allclose(red.get_ydata(), detrended_outside_transit - spacing)
    np.testing.assert_allclose(green.get_ydata(), detrended - 2 * spacing)
    np.testing.assert_allclose(green_model.get_ydata(), detrended_model - 2 * spacing)


def test_binned_rows_have_error_bars():
    # The two rows of binned points have error bars, which are the errors the
    # model was fit with. The unbinned top row has none: its points are too
    # close together for bars to be read.
    ax, _, mod = _plot_night()
    _, red, green = ax.get_lines()[:3]

    _assert_error_bars(ax, [red, green], [1 / mod.weights] * 2)


def test_red_row_is_detrended_with_out_of_transit_points_only():
    # Issue #795: the red row is detrended with a trend fitted to the points
    # outside the predicted transit, with no transit model; it used to be a
    # copy of the green row, which uses the trend from the transit fit.
    ax, _, mod = _plot_night(model_options=TransitModelOptions(fit_airmass=True))
    red = ax.get_lines()[1]

    expected = mod.data_detrended_outside_transit(*_predicted_ingress_and_egress())
    np.testing.assert_allclose(red.get_ydata(), expected - 0.04)

    # The RMS in the legend entry is the scatter of the points drawn.
    assert _legend_rms(red.get_label()) == pytest.approx(np.std(expected), abs=1e-5)


def test_ingress_and_egress_set_the_out_of_transit_points(mocker):
    # When ingress and egress are given they replace the predicted start
    # and end of the transit as the limits of the red row's out-of-transit
    # points.
    detrend = mocker.spy(TransitModelFit, "data_detrended_outside_transit")

    _plot_night(ingress=60000.62, egress=60000.70)

    assert detrend.call_args.args[1:] == (60000.62, 60000.70)


@pytest.mark.parametrize(
    "option, quantity",
    [
        ("keep_radius_orbit_fixed", "a/R*"),
        ("keep_transit_time_fixed", "Tc"),
        ("keep_radius_planet_fixed", "(Rp/R*)^2"),
    ],
)
@pytest.mark.parametrize("held_fixed", [True, False])
def test_model_legend_brackets_only_fixed_parameters(option, quantity, held_fixed):
    # Brackets in the model's legend entry mark a parameter that was held
    # fixed in the fit, so each one must follow the fit options.
    options = TransitModelOptions(**{option: held_fixed})
    ax, _, _ = _plot_night(model_options=options)
    label = _model_legend(ax)

    assert f"{quantity}=" in label
    assert (f"[{quantity}=" in label) == held_fixed


def test_model_legend_period_limb_darkening_and_inclination():
    # The period and the limb darkening coefficients are never fit, so each
    # is in its own brackets. The inclination is fit, so it is shown without
    # brackets, after a/R*.
    ax, _, _ = _plot_night()
    label = _model_legend(ax)

    assert label.startswith("rel_flux_T1 Transit Model ([P=3.0000], ")
    assert label.endswith("[u1=0.3], [u2=0.3])")
    assert re.search(r"a/R\*=[0-9.]+, i=90\.0, ", label)


@pytest.mark.parametrize(
    "trends, red_words, green_words",
    [
        (
            dict(fit_airmass=True, fit_spp=True),
            "(Airmass, SPP detrended)",
            "(Airmass, SPP detrended with transit fit)",
        ),
        (dict(), "(no detrending)", "(no detrending, with transit fit)"),
    ],
)
def test_legend_names_the_trends_in_words(trends, red_words, green_words):
    # The legend entries of the two binned rows name the trends that were
    # removed in plain words; they used to show a Python list, which was
    # "[]" when nothing was removed.
    ax, _, _ = _plot_night(model_options=TransitModelOptions(**trends))
    _, red, green = ax.get_lines()[:3]

    assert red.get_label().startswith(f"rel_flux_T1 {red_words} (RMS=")
    assert green.get_label().startswith(f"rel_flux_T1 {green_words} (RMS=")


def test_plot_is_saved_in_working_directory_by_default(saved_plot):
    # Without save_as, the plot is saved under its old name in the current
    # directory, so existing callers see no change.
    _plot_night()

    saved_plot.assert_called_once_with(_DEFAULT_PLOT_NAME, facecolor="w")


def test_save_as_saves_plot_only_at_that_path(tmp_path, saved_plot):
    # With save_as, the plot is saved at that path and nowhere else, and a
    # folder that does not exist yet is created for it.
    save_as = tmp_path / "report" / "files" / "lightcurve.png"

    _plot_night(save_as=str(save_as))

    assert save_as.parent.is_dir()
    saved_plot.assert_called_once_with(str(save_as), facecolor="w")


def _make_comparison_night():
    # The test night with three stars, whose fluxes have different sizes and
    # scatters. The rows are grouped by star, with the times of each star
    # running backward. Each star's flux has a trend with airmass, and noise
    # that repeats +, -, -, +, which has no trend with airmass of its own. The
    # error of each flux is _COMPARISON_ERROR times the size of the star's flux.
    photometry, _, tess_info, midpoint = _make_night()
    stars = []
    for star_id, level in [(12, 0.5), (3, 2.0), (7, 1.0)]:
        star = photometry[::-1]
        star["star_id"] = star_id
        noise = star_id / 1000 * np.resize([1, -1, -1, 1], _N_POINTS)
        trend = 0.2 * (star["airmass"] - np.mean(star["airmass"]))
        star["relative_flux"] = level * (1 + noise + trend)
        star["relative_flux_error"] = level * _COMPARISON_ERROR[::-1]
        stars.append(star)
    return vstack(stars), tess_info, midpoint


def test_comparison_lightcurves_are_scaled_and_offset():
    # Each chosen star is scaled to 1 and shifted up by one more offset than
    # the star before it, in order of star number, whatever order they are
    # given in. The trend with airmass is removed, as the TESS guidelines ask,
    # and the legend says so. It also has the star's name in the field image
    # and the scatter of its curve. No figure is left open in pyplot, since the
    # plot is redrawn many times while the stars are being chosen.
    photometry, tess_info, _ = _make_comparison_night()

    fig = plot_comparison_lightcurves(photometry, [12, 3], tess_info, offset=0.1)

    assert matplotlib.pyplot.get_fignums() == []
    title = fig.axes[0].get_legend().get_title().get_text()
    assert title == "Detrended with airmass"
    curves = fig.axes[0].get_lines()
    assert len(curves) == 2
    for i, (curve, star_id) in enumerate(zip(curves, [3, 12], strict=True)):
        scatter = star_id / 1000
        assert curve.get_label().startswith(f"C{star_id} ")
        assert _legend_rms(curve.get_label()) == pytest.approx(scatter, abs=1e-5)
        assert np.median(curve.get_ydata()) == pytest.approx(1 + 0.1 * i)
        assert np.std(curve.get_ydata()) == pytest.approx(scatter)
        assert curve.get_xdata().min() == pytest.approx(_START_BJD - 2400000)


def test_comparison_lightcurves_have_error_bars():
    # Each point has an error bar, which is the error of that image's relative
    # flux scaled the same way as the flux.
    photometry, tess_info, _ = _make_comparison_night()

    fig = plot_comparison_lightcurves(photometry, [12, 3], tess_info, offset=0.1)

    ax = fig.axes[0]
    _assert_error_bars(ax, ax.get_lines(), [_COMPARISON_ERROR] * 2)


def test_comparison_lightcurves_match_the_transit_plot():
    # The two plots go in the same report, so the title, the time axis and the
    # predicted ingress and egress must be the same in both.
    photometry, tess_info, midpoint = _make_comparison_night()
    main_ax, _, _ = _plot_night()

    ax = plot_comparison_lightcurves(photometry, [3, 7], tess_info).axes[0]

    assert ax.get_title() == main_ax.get_title()
    assert ax.get_xlabel() == main_ax.get_xlabel()
    assert [t.get_text() for t in ax.texts] == [t.get_text() for t in main_ax.texts]
    # The dashed lines are drawn last, after the error bars.
    lines = [line.get_segments()[0][0, 0] for line in ax.collections[-2:]]
    half = _DURATION.value / 2
    np.testing.assert_allclose(
        lines, midpoint.jd - 2400000 + np.array([-half, half]), rtol=0, atol=1e-6
    )
