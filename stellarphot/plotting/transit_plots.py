from pathlib import Path

import numpy as np
from astropy import units as u
from matplotlib import pyplot as plt
from matplotlib.figure import Figure

__all__ = [
    "plot_many_factors",
    "bin_data",
    "scale_and_shift",
    "plot_transit_lightcurve",
    "plot_comparison_lightcurves",
]


def plot_many_factors(photometry, shift, scale, ax=None):
    """Plots many factors of photometry against each other.

    Parameters
    ----------

    photometry : `stellarphot.PhotometryData`
        The photometry table to plot.

    shift : float
        The amount to shift the data by.

    scale : float
        The amount to scale the data by.

    ax : `matplotlib.axes.Axes`, optional
        The axes to plot on.

    Returns
    -------

    None
        Added features to the plot directly.
    """
    airmass = photometry["airmass"] / np.mean(photometry["airmass"])
    x = photometry["xcenter"] / np.mean(photometry["xcenter"])
    y = photometry["ycenter"] / np.mean(photometry["ycenter"])
    comp_counts = photometry["comparison counts"] / np.mean(
        photometry["comparison counts"]
    )
    sky_per_pix = photometry["sky_per_pix_avg"] / np.mean(photometry["sky_per_pix_avg"])
    width = photometry["width"] / np.mean(photometry["width"])

    scale_airmass = scale_and_shift(airmass, scale, 0.75 * shift, pos=False)
    scale_x = scale_and_shift(x, scale, shift, pos=True)
    scale_y = scale_and_shift(y, scale, shift, pos=True)
    scale_sky_pix = scale_and_shift(sky_per_pix, scale, shift, pos=True)
    scale_counts = scale_and_shift(comp_counts, scale, shift, pos=True)
    scale_width = scale_and_shift(width, scale, shift, pos=True)

    x_times = (photometry["bjd"] - 2400000 * u.day).jd

    if ax is None:
        ax = plt.gca()

    ax.plot(
        x_times,
        scale_counts,
        ".",
        c="brown",
        label="tot_C_cnts (arbitrarily scaled and shifted)",
        alpha=0.5,
        ms=4,
    )
    ax.plot(
        x_times,
        scale_airmass,
        "c-",
        label="AIRMASS (arbitrarily scaled and shifted)",
        ms=4,
    )
    ax.plot(
        x_times,
        scale_sky_pix,
        c="gold",
        label="Sky/Pixel_T1 (arbitrarily scaled and shifted)",
        ms=4,
    )
    ax.plot(
        x_times,
        scale_width,
        "-",
        c="gray",
        label="Width_T1 (arbitrarily scaled and shifted)",
        ms=4,
    )
    ax.plot(
        x_times,
        scale_x,
        "-",
        c="pink",
        label="X(FITS)_T1 (arbitrarily scaled and shifted)",
        ms=4,
    )
    ax.plot(
        x_times,
        scale_y,
        "-",
        c="lightblue",
        label="Y(FITS)_T1 (arbitrarily scaled and shifted)",
        ms=4,
    )


def bin_data(data_set, num=3, error_set=None):
    """Bins data into groups of num.

    Parameters
    ----------

    data_set : array-like
        The data to bin.

    num : int, optional
        The number of data points to bin together. Default is 3.

    error_set : array-like
        The error on the data set. Default is None.

    Returns
    -------

    binned_set : array-like
        The binned data set.

    error : array-like, optional
        The error on the binned data set.
    """
    binned_set = []
    error = []
    for i in range(0, len(data_set), num):
        binned_set.append(data_set[i : i + num].mean())
        if error_set is not None:
            error_bin = error_set[i : i + num] ** 2
            error.append(error_bin.sum() / num)
    return np.array(binned_set), np.array(error)


def scale_and_shift(data_set, scale, shift, pos=True):
    """Scales and shifts data set passed in.

    Parameters
    ----------

    data_set : array-like
        The data to scale and shift.

    scale : float
        The amount to scale the data by.

    shift : float
        The amount to shift the data by (in scaled units).

    pos : bool, optional
        Is data displayed in positive or negative direction? Default is True.

    Returns
    -------

    data_set : array-like
        The scaled and shifted data.
    """
    if not pos:
        data_set = 1 - scale * (data_set - data_set.min()) / (
            data_set.max() - data_set.min()
        )
    else:
        data_set = 1 + scale * (data_set - data_set.min()) / (
            data_set.max() - data_set.min()
        )

    data_set += shift

    return data_set


def _model_legend_label(params):
    """
    Legend entry for the transit model line.

    Parameters
    ----------
    params : `lmfit.Parameters`
        The parameters of the transit model.

    Returns
    -------
    str
        The model's parameter values, each in square brackets if it was
        held fixed.

    Notes
    -----
    Brackets around a held parameter are the AstroImageJ convention. They are
    taken from each parameter's ``vary`` flag so that the legend cannot
    disagree with the fit.
    """
    values = {
        "period": f"P={params['period'].value:.4f}",
        "rp": f"(Rp/R*)^2={params['rp'].value ** 2:.4f}",
        "a": f"a/R*={params['a'].value:.4f}",
        "inclination": f"i={params['inclination'].value:.1f}",
        "t0": f"Tc={params['t0'].value + 2400000:.4f}",
        "limb_u1": f"u1={params['limb_u1'].value:.1f}",
        "limb_u2": f"u2={params['limb_u2'].value:.1f}",
    }
    period, depth, *rest = (
        text if params[name].vary else f"[{text}]" for name, text in values.items()
    )
    return f"rel_flux_T1 Transit Model ({period}, {depth}, \n" + ", ".join(rest) + ")"


def _predicted_ingress_egress(photometry, tess_info):
    """The predicted start and end of the transit nearest the first row."""
    midpoint = tess_info.transit_time_for_observation(photometry["bjd"])
    return midpoint - 0.5 * tess_info.duration, midpoint + 0.5 * tess_info.duration


def _mark_ingress_egress(ax, start, end, bottom, top):
    """Draw labeled dashed lines at the predicted start and end of the transit."""
    for time, name in ((start, "Ingress"), (end, "Egress")):
        x = time.jd - 2400000
        ax.vlines(x, bottom, top, colors="r", linestyle="--", alpha=0.5)
        ax.text(
            x,
            bottom + 0.0005,
            f"Predicted\n{name}\n{x - int(x):.3f}",
            horizontalalignment="center",
            c="r",
        )


def _add_error_bars(ax, points, errors):
    """Draw error bars, in the color of the points, on points already plotted."""
    ax.errorbar(
        points.get_xdata(),
        points.get_ydata(),
        yerr=errors,
        fmt="none",
        ecolor=points.get_color(),
        elinewidth=0.5,
        alpha=0.5,
    )


def _label_plot(ax, photometry, tess_info):
    """Add the title and axis labels of a light curve plot for a TESS report."""
    first = photometry[0]
    ax.set_xlabel("Barycentric Julian Date (TDB)", fontname="Arial")
    ax.set_ylabel("Relative Flux (normalized)", fontname="Arial")
    ax.set_title(
        f"TIC {tess_info.tic_id}.01   UT{first['date-obs']}\n"
        f"Paul P. Feder Observatory 0.4m "
        f"({first['passband']} filter, {first['exposure']} exp, "
        f"fap {first['aperture'].value:.0f}"
        f"-{first['annulus_inner'].value:.0f}"
        f"-{first['annulus_outer'].value:.0f})\n",
        fontsize=14,
        fontname="Arial",
    )


def plot_transit_lightcurve(
    photometry,
    mod,
    tess_info,
    bin_size,
    low=0.82,
    high=1.06,
    row_spacing=0.04,
    save_as=None,
    ingress=None,
    egress=None,
):
    """Plot a transit light curve in the layout TFOP SG1 asks for.

    Parameters
    ----------

    photometry : `stellarphot.PhotometryData`
        The unbinned photometry of the night, with a ``normalized_flux`` column.

    mod : `stellarphot.transit_fitting.TransitModelFit`
        The transit model, set up on the binned photometry. The error bars
        of the binned points come from its ``weights``.

    tess_info : `stellarphot.io.TOI`
        The TESS information about the target.

    bin_size : `astropy.units.Quantity`
        The size of the bins the model was fit to, shown in the legend.

    low : float, optional
        The bottom of the vertical range of the plot.

    high : float, optional
        The top of the vertical range of the plot.

    row_spacing : float, optional
        The vertical distance between adjacent rows of the light curve, in
        normalized flux. The detrended row is drawn one spacing below the
        unbinned row and the row with the transit fit two spacings below.

    save_as : str or `pathlib.Path`, optional
        The path of the file to save the plot to. By default the plot is saved
        in the current directory under a name made from the target, date,
        telescope and filter.

    ingress, egress : float, optional
        The times, as BJD - 2400000, before and after which points count as
        out of transit when detrending the red row. By default the predicted
        start and end of the transit.

    Returns
    -------

    None
        The plot is drawn on a new figure and saved to a file.

    Notes
    -----
    The RMS in the legend entry of the top row is the scatter of the
    unbinned points drawn in that row, as the TFOP SG1 guidelines ask.

    Only the two rows of binned points have error bars, since the unbinned
    points are too close together for bars to be read.

    The red row is detrended with trends fitted to the out-of-transit points
    only; see
    `~stellarphot.transit_fitting.TransitModelFit.data_detrended_outside_transit`.
    Set ``ingress`` and ``egress`` if the transit is not where predicted. The
    dashed lines stay at the predicted times.

    Any missing folders in ``save_as`` are created.

    For a shallow transit, narrowing ``low`` and ``high`` without also
    reducing ``row_spacing`` can push the lower rows off the plot.
    """
    # These affect spacing of lines on final plot
    scale = 0.15 * (high - low)
    shift = -0.72 * (high - low)
    # (RMS={rel_flux_rms:.5f})
    grid_y_ticks = np.arange(low, high, 0.02)

    date_obs = photometry["date-obs"][0]
    phot_filter = photometry["passband"][0]

    start, end = _predicted_ingress_egress(photometry, tess_info)

    detrended_by = []
    if mod.params["airmass_trend"].vary:
        detrended_by.append("Airmass")
    if mod.params["spp_trend"].vary:
        detrended_by.append("SPP")
    if mod.params["width_trend"].vary:
        detrended_by.append("Width")
    # What the legend says was removed from the two binned rows.
    if detrended_by:
        detrending = ", ".join(detrended_by) + " detrended"
        detrending_with_fit = detrending + " with transit fit"
    else:
        detrending = "no detrending"
        detrending_with_fit = "no detrending, with transit fit"

    # The red row: trends fitted to the out-of-transit points alone.
    flux_oot_detrend = mod.data_detrended_outside_transit(
        start.jd - 2400000 if ingress is None else ingress,
        end.jd - 2400000 if egress is None else egress,
    )
    rel_detrended_flux_rms = np.std(flux_oot_detrend)

    # The green row: trends from the fit of the transit and trends together.
    flux_full_detrend = mod.data_light_curve(detrend_by="all")
    flux_full_detrend_model = mod.model_light_curve(detrend_by="all")
    rel_model_rms = np.std(
        flux_full_detrend_model - flux_full_detrend / np.mean(flux_full_detrend)
    )

    # The scatter of the unbinned points drawn in the top row; NaN points are
    # not drawn, so they are left out of it.
    rel_flux_rms = np.nanstd(photometry["normalized_flux"])

    fig, ax = plt.subplots(1, 1, figsize=(8, 11))

    plt.plot(
        (photometry["bjd"] - 2400000 * u.day).jd,
        photometry["normalized_flux"],
        "b.",
        label=f"rel_flux_T1 (RMS={rel_flux_rms:.5f})",
        ms=4,
    )

    (red_row,) = plt.plot(
        mod.times,
        flux_oot_detrend - row_spacing,
        ".",
        c="r",
        ms=4,
        label=f"rel_flux_T1 ({detrending}) (RMS={rel_detrended_flux_rms:.5f}), "
        f"(bin size={bin_size})",
    )

    (green_row,) = plt.plot(
        mod.times,
        flux_full_detrend - 2 * row_spacing,
        ".",
        c="g",
        ms=4,
        label=f"rel_flux_T1 ({detrending_with_fit}) (RMS={rel_model_rms:.5f}), "
        f"(bin size={bin_size})",
    )
    plt.plot(
        mod.times,
        flux_full_detrend_model - 2 * row_spacing,
        c="g",
        ms=4,
        label=_model_legend_label(mod.params),
    )
    if mod.weights is not None:
        for row in (red_row, green_row):
            _add_error_bars(ax, row, 1 / mod.weights)

    plot_many_factors(photometry, shift, scale)

    _mark_ingress_egress(ax, start, end, low, 1.025)

    plt.ylim(low, high)
    _label_plot(ax, photometry, tess_info)
    plt.legend(loc="upper center", frameon=False, fontsize=8, bbox_to_anchor=(0.6, 1.0))
    ax.set_yticks(grid_y_ticks)
    plt.grid()

    if save_as is None:
        save_as = (
            f"TIC{tess_info.tic_id}-01_{date_obs}_Paul-P-Feder-0.4m_"
            f"{phot_filter}_lightcurve.png"
        )
    else:
        Path(save_as).parent.mkdir(parents=True, exist_ok=True)

    plt.savefig(save_as, facecolor="w")


def _detrended_flux(photometry, star_id):
    """
    Relative flux of a star, airmass-detrended and divided by its median, and
    the error of the relative flux divided by the same median.
    """
    rows = photometry["star_id"] == star_id
    flux = np.asarray(photometry["relative_flux"][rows])
    error = np.asarray(photometry["relative_flux_error"][rows])
    airmass = np.asarray(photometry["airmass"][rows])
    slope = np.polyfit(airmass, flux, 1)[0]
    flux = flux - slope * (airmass - np.mean(airmass))
    return flux / np.median(flux), error / np.median(flux)


def plot_comparison_lightcurves(photometry, star_ids, tess_info, offset=0.05):
    """Plot the light curves of comparison stars, one above the other.

    Parameters
    ----------

    photometry : `stellarphot.PhotometryData`
        The photometry of the night in one passband, with ``relative_flux``,
        ``relative_flux_error`` and ``airmass`` columns.

    star_ids : iterable of int
        The ``star_id`` of each star to plot.

    tess_info : `stellarphot.io.TOI`
        The TESS information about the target.

    offset : float, optional
        The vertical distance between the light curves of adjacent stars, in
        normalized flux.

    Returns
    -------

    `matplotlib.figure.Figure`
        The figure with the plot.

    Notes
    -----
    Each star's relative flux has its trend with airmass removed, which is how
    the TFOP SG1 guidelines ask for the light curves of comparison stars, and
    is then divided by its median. The trend is the slope of a straight line
    fit to the flux as a function of airmass. The star with the lowest number
    is at the bottom, and the legend is in the same order as the light curves.
    The RMS in the legend is the scatter of the detrended, scaled flux. The
    error bars are the errors of the relative flux, scaled like the flux.

    The figure is not made with pyplot, so it does not have to be closed.
    """
    # The title and the predicted times are those of the first image.
    photometry = photometry[np.argsort(photometry["bjd"])]

    fig = Figure(figsize=(11, 8), layout="constrained")
    ax = fig.add_subplot()
    for i, star_id in enumerate(sorted(star_ids)):
        flux, error = _detrended_flux(photometry, star_id)
        times = photometry["bjd"][photometry["star_id"] == star_id]
        (points,) = ax.plot(
            (times - 2400000 * u.day).jd,
            flux + i * offset,
            ".",
            ms=4,
            label=f"C{star_id} (RMS={np.std(flux):.5f})",
        )
        _add_error_bars(ax, points, error)

    # Read the range of the data before the dashed lines are added to it.
    lowest, highest = ax.dataLim.intervaly
    # Leave room under the light curves for the labels of the dashed lines.
    height = highest - lowest
    bottom, top = lowest - 0.2 * height, highest + 0.05 * height
    start, end = _predicted_ingress_egress(photometry, tess_info)
    _mark_ingress_egress(ax, start, end, bottom, top)
    ax.set_ylim(bottom, top)

    _label_plot(ax, photometry, tess_info)
    ax.legend(
        reverse=True,
        loc="upper left",
        bbox_to_anchor=(1, 1),
        frameon=False,
        title="Detrended with airmass",
    )
    ax.grid()
    return fig
