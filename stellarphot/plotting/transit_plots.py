from pathlib import Path

import numpy as np
from astropy import units as u
from matplotlib import pyplot as plt

__all__ = [
    "plot_many_factors",
    "bin_data",
    "scale_and_shift",
    "plot_transit_lightcurve",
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


def plot_transit_lightcurve(
    photometry,
    mod,
    tess_info,
    bin_size,
    low=0.82,
    high=1.06,
    row_spacing=0.04,
    save_as=None,
    observatory=None,
):
    """Plot a transit light curve in the layout TFOP SG1 asks for.

    Parameters
    ----------

    photometry : `stellarphot.PhotometryData`
        The unbinned photometry of the night, with a ``normalized_flux`` column.

    mod : `stellarphot.transit_fitting.TransitModelFit`
        The transit model, set up on the binned photometry.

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

    observatory : `stellarphot.settings.Observatory`, optional
        The observatory the observations were made at. Its
        ``TESS_telescope_code`` (or its name, if it has no code) is used in
        the plot title and the default file name. Without it, the Feder
        observatory text the plot has always used is kept.

    Returns
    -------

    None
        The plot is drawn on a new figure and saved to a file.

    Notes
    -----
    The RMS in the legend entry of the top row is the scatter of the
    unbinned points drawn in that row, as the TFOP SG1 guidelines ask.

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
    exposure_time = photometry["exposure"][0]

    midpoint = tess_info.transit_time_for_observation(photometry["bjd"])
    start = midpoint - 0.5 * tess_info.duration
    end = midpoint + 0.5 * tess_info.duration

    detrended_by = []
    if mod.params["airmass_trend"].vary:
        detrended_by.append("Airmass")
    if mod.params["spp_trend"].vary:
        detrended_by.append("SPP")
    if mod.params["width_trend"].vary:
        detrended_by.append("Width")

    flux_full_detrend = mod.data_light_curve(detrend_by="all")
    flux_full_detrend_model = mod.model_light_curve(detrend_by="all")
    rel_detrended_flux = flux_full_detrend / np.mean(flux_full_detrend)

    rel_detrended_flux_rms = np.std(rel_detrended_flux)
    rel_model_rms = np.std(flux_full_detrend_model - rel_detrended_flux)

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

    plt.plot(
        mod.times,
        flux_full_detrend - row_spacing,
        ".",
        c="r",
        ms=4,
        label=f"rel_flux_T1 ({detrended_by})(RMS={rel_detrended_flux_rms:.5f}), "
        f"(bin size={bin_size})",
    )

    plt.plot(
        mod.times,
        flux_full_detrend - 2 * row_spacing,
        ".",
        c="g",
        ms=4,
        label=f"rel_flux_T1 ({detrended_by} with transit fit)(RMS={rel_model_rms:.5f}),"
        f" (bin size={bin_size})",
    )
    plt.plot(
        mod.times,
        flux_full_detrend_model - 2 * row_spacing,
        c="g",
        ms=4,
        label=_model_legend_label(mod.params),
    )

    plot_many_factors(photometry, shift, scale)

    plt.vlines(start.jd - 2400000, low, 1.025, colors="r", linestyle="--", alpha=0.5)
    plt.vlines(end.jd - 2400000, low, 1.025, colors="r", linestyle="--", alpha=0.5)
    plt.text(
        start.jd - 2400000,
        low + 0.0005,
        f"Predicted\nIngress\n{start.jd - 2400000 - int(start.jd - 2400000):.3f}",
        horizontalalignment="center",
        c="r",
    )
    plt.text(
        end.jd - 2400000,
        low + 0.0005,
        f"Predicted\nEgress\n{end.jd - 2400000 - int(end.jd - 2400000):.3f}",
        horizontalalignment="center",
        c="r",
    )

    # The planet number and observatory used to be hard-coded as ".01" and
    # the Feder observatory, whatever was observed and wherever (#818).
    # TOI objects from before planet_number existed, and callers that pass
    # no observatory, keep the old text.
    planet_number = getattr(tess_info, "planet_number", 1)
    if observatory is None:
        observatory_title = "Paul P. Feder Observatory 0.4m"
        observatory_file = "Paul-P-Feder-0.4m"
    else:
        observatory_title = observatory.TESS_telescope_code or observatory.name
        observatory_file = observatory_title.strip().replace(" ", "-")

    plt.ylim(low, high)
    plt.xlabel("Barycentric Julian Date (TDB)", fontname="Arial")
    plt.ylabel("Relative Flux (normalized)", fontname="Arial")
    plt.title(
        f"TIC {tess_info.tic_id}.{planet_number:02d}   UT{date_obs}\n"
        f"{observatory_title} "
        f"({phot_filter} filter, {exposure_time} exp, "
        f"fap {photometry['aperture'][0].value:.0f}"
        f"-{photometry['annulus_inner'][0].value:.0f}"
        f"-{photometry['annulus_outer'][0].value:.0f})\n",
        fontsize=14,
        fontname="Arial",
    )
    plt.legend(loc="upper center", frameon=False, fontsize=8, bbox_to_anchor=(0.6, 1.0))
    ax.set_yticks(grid_y_ticks)
    plt.grid()

    if save_as is None:
        save_as = (
            f"TIC{tess_info.tic_id}-{planet_number:02d}_{date_obs}_"
            f"{observatory_file}_{phot_filter}_lightcurve.png"
        )
    else:
        Path(save_as).parent.mkdir(parents=True, exist_ok=True)

    plt.savefig(save_as, facecolor="w")
