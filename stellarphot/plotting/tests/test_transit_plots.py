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

    detrended = mod.data_light_curve(detrend_by="all")
    detrended_model = mod.model_light_curve(detrend_by="all")
    _, red, green, green_model = ax.get_lines()[:4]

    # The red row is one spacing below the blue row, the green row two.
    np.testing.assert_allclose(red.get_ydata(), detrended - spacing)
    np.testing.assert_allclose(green.get_ydata(), detrended - 2 * spacing)
    np.testing.assert_allclose(green_model.get_ydata(), detrended_model - 2 * spacing)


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


def _make_comparison_night(airmass_trend=0.0):
    # The test night with three stars, whose fluxes have different sizes and
    # scatters. The rows are grouped by star, with the times of each star
    # running backward. The trend is the change in each star's flux, as a
    # fraction of its size, for a change of 1 in airmass.
    photometry, _, tess_info, midpoint = _make_night()
    stars = []
    for star_id, level in [(12, 0.5), (3, 2.0), (7, 1.0)]:
        star = photometry[::-1]
        star["star_id"] = star_id
        noise = star_id / 1000 * (-1.0) ** np.arange(_N_POINTS)
        trend = airmass_trend * (star["airmass"] - np.mean(star["airmass"]))
        star["relative_flux"] = level * (1 + noise + trend)
        stars.append(star)
    return vstack(stars), tess_info, midpoint


def test_comparison_lightcurves_are_scaled_and_offset():
    # Each chosen star is scaled to 1 and shifted up by one more offset than
    # the star before it, in order of star number, whatever order they are
    # given in. The legend has the star's name in the field image and the
    # scatter of its scaled curve. No figure is left open in pyplot, since the
    # plot is redrawn many times while the stars are being chosen.
    photometry, tess_info, _ = _make_comparison_night()

    fig = plot_comparison_lightcurves(photometry, [12, 3], tess_info, offset=0.1)

    assert matplotlib.pyplot.get_fignums() == []
    curves = fig.axes[0].get_lines()
    assert len(curves) == 2
    for i, (curve, star_id) in enumerate(zip(curves, [3, 12], strict=True)):
        scatter = star_id / 1000
        assert curve.get_label().startswith(f"C{star_id} ")
        assert _legend_rms(curve.get_label()) == pytest.approx(scatter, abs=1e-5)
        assert np.median(curve.get_ydata()) == pytest.approx(1 + 0.1 * i)
        # Removing the trend with airmass takes out a little of the scatter.
        assert np.std(curve.get_ydata()) == pytest.approx(scatter, rel=1e-3)
        assert curve.get_xdata().min() == pytest.approx(_START_BJD - 2400000)


def test_comparison_lightcurves_are_airmass_detrended():
    # The TESS guidelines ask for the light curves of the comparison stars
    # detrended with airmass. A trend with airmass added to every star must
    # leave the plot as it was without the trend, the scatter in the legend
    # must not include the trend, and the legend must say what was done.
    stars = [3, 7, 12]
    photometry, tess_info, _ = _make_comparison_night()
    with_trend, _, _ = _make_comparison_night(airmass_trend=0.2)

    expected = plot_comparison_lightcurves(photometry, stars, tess_info).axes[0]
    ax = plot_comparison_lightcurves(with_trend, stars, tess_info).axes[0]

    assert ax.get_legend().get_title().get_text() == "Detrended with airmass"
    for curve, flat, star_id in zip(
        ax.get_lines(), expected.get_lines(), stars, strict=True
    ):
        np.testing.assert_allclose(curve.get_ydata(), flat.get_ydata(), rtol=1e-9)
        assert _legend_rms(curve.get_label()) == pytest.approx(star_id / 1000, abs=1e-5)


def test_comparison_lightcurves_match_the_transit_plot():
    # The two plots go in the same report, so the title, the time axis and the
    # predicted ingress and egress must be the same in both.
    photometry, tess_info, midpoint = _make_comparison_night()
    main_ax, _, _ = _plot_night()

    ax = plot_comparison_lightcurves(photometry, [3, 7], tess_info).axes[0]

    assert ax.get_title() == main_ax.get_title()
    assert ax.get_xlabel() == main_ax.get_xlabel()
    assert [t.get_text() for t in ax.texts] == [t.get_text() for t in main_ax.texts]
    lines = [line.get_segments()[0][0, 0] for line in ax.collections]
    half = _DURATION.value / 2
    np.testing.assert_allclose(
        lines, midpoint.jd - 2400000 + np.array([-half, half]), rtol=0, atol=1e-6
    )
