import matplotlib.pyplot as plt

from ..settings import PhotometryApertures

__all__ = ["seeing_plot"]


def seeing_plot(
    raw_radius,
    raw_counts,
    binned_radius,
    binned_counts,
    HWHM,
    plot_title="",
    file_name="",
    photometry_settings=None,
    figsize=(20, 10),
    figure=None,
):
    """
    Show a seeing plot for data from an image with radius on the x axis and
    counts (ADU) on the y axis.

    Parameters
    ----------
    raw_radius : array
        the distance of each pixel from the object of interest

    raw_counts : array
        the counts of each pixel

    binned_radius : array
        pixels grouped by distance from object of interest

    binned_counts : array
        average counts of each group of pixels

    HWHM : number
        half width half max, 1/2 * FWHM

    plot_title : optional, string
        title of plot

    file_name : optional, string
        if entered, file will save as png with this name

    photometry_settings : optional, `stellarphot.settings.PhotometryApertures`
        The aperture settings used to create the plot. If not provided, a
        fixed (i.e. not variable) aperture is used with radius 4 * HWHM,
        ``gap`` 10 pixels and ``annulus_width`` 15 pixels, so that the inner
        annulus is at radius + 10 and the outer annulus at radius + 25, with
        the FWHM estimate set to 2 * HWHM.

    figsize : tuple of int, optional
        Size of figure. Ignored if ``figure`` is given.

    figure : `matplotlib.figure.Figure`, optional
        Figure to draw the plot on. If not given, a new figure is made with
        `matplotlib.pyplot.figure`.

    Returns
    -------

    `matplotlib.figure.Figure`
        The figure object containing the seeing plot.

    Notes
    -----
    Passing in a figure that pyplot does not know about, such as one made
    with ``matplotlib.figure.Figure()``, keeps the plot out of pyplot's list
    of open figures. In Jupyter the inline backend shows and closes every
    figure in that list after each message the kernel handles, which can
    happen while the plot is being drawn if the kernel handles messages on
    more than one thread.
    """
    if photometry_settings is None:
        radius = 4 * HWHM
        # inner_annulus and outer_annulus are read-only properties of
        # PhotometryApertures, so the annulus defaults have to be expressed
        # with the gap and annulus_width fields: gap=10 puts the inner
        # annulus at radius + 10 and annulus_width=15 puts the outer annulus
        # at radius + 25.
        photometry_settings = PhotometryApertures(
            radius=radius,
            gap=10,
            annulus_width=15,
            fwhm_estimate=2 * HWHM,
            variable_aperture=False,
        )

    radius = photometry_settings.radius_pixels(2 * HWHM)
    inner_annulus = photometry_settings.inner_annulus
    outer_annulus = photometry_settings.outer_annulus

    fig = plt.figure(figsize=figsize) if figure is None else figure
    ax = fig.add_subplot()
    ax.grid(True)

    # plot the raw radius and raw counts
    ax.plot(
        raw_radius,
        raw_counts,
        linestyle="none",
        marker="s",
        markerfacecolor="none",
        color="blue",
    )

    # plot the binned radius and binned counts
    ax.plot(binned_radius, binned_counts, color="magenta", linewidth="1.0")

    # draw vertical line at HWHM and label it
    ax.vlines(HWHM, -0.2, 1.2, linestyle=(0, (5, 10)), color="#00cc00")
    ax.annotate(
        f"HWHM {HWHM:2.1f}",
        (HWHM, -0.25),
        color="#00cc00",
        horizontalalignment="center",
    )

    # label axis
    ax.set_xlabel("Radius (pixels)")
    ax.set_ylabel("ADU")

    # draw vertical line at the radius and label it
    ax.vlines(radius, -0.2, binned_counts[0], color="red")
    ax.annotate(
        f"Radius {radius:2.1f}",
        (radius, -0.25),
        color="red",
        horizontalalignment="center",
    )
    ax.hlines(binned_counts[0], binned_counts[0], radius, color="red")

    # label the source
    ax.annotate(
        "SOURCE",
        (radius, binned_counts[0] + 0.02),
        color="red",
        horizontalalignment="center",
    )

    # draw vertical lines at the background and label it
    ax.vlines(inner_annulus, -0.2, binned_counts[0], color="red")
    ax.vlines(outer_annulus, -0.2, binned_counts[0], color="red")
    ax.hlines(binned_counts[0], inner_annulus, outer_annulus, color="red")
    ax.annotate("BACKGROUND", (inner_annulus, binned_counts[0] + 0.02), color="red")
    ax.annotate(
        f"Back> {inner_annulus:2.1f}",
        (inner_annulus, -0.25),
        color="red",
        horizontalalignment="center",
    )
    ax.annotate(
        f"<Back {outer_annulus:2.1f}",
        (outer_annulus, -0.25),
        color="red",
        horizontalalignment="center",
    )

    # title the plot
    title_string = [f"{plot_title}", f"FWHM:{HWHM*2:.1f} pixels"]
    ax.set_title("\n".join(title_string))

    # save plot as png
    if file_name:
        safe_name = file_name.replace(" ", "-")
        fig.savefig(f"{safe_name + '-seeing-profile'}.png")
    return fig
