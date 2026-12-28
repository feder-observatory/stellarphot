import itertools
import warnings

import numpy as np
from astropy import units as u
from astropy.table import Table
from astropy.utils import minversion
from astropy.utils.exceptions import AstropyUserWarning
from pydantic import BaseModel

from ..utils.fit_diagnostics import excess_scatter, quoted_redchi

try:
    from pytransit import RoadRunnerModel
except ImportError:  # pragma: no cover
    # pytransit is an optional dependency (the ``exoplanet`` extra). Importing
    # this module must still succeed without it so the rest of stellarphot can
    # be imported; instantiating TransitModelFit without pytransit raises a
    # clear error (see __init__).
    RoadRunnerModel = None

try:
    import lmfit
except ImportError:  # pragma: no cover
    # lmfit is an optional dependency (the ``exoplanet`` extra), guarded the
    # same way as pytransit.
    lmfit = None

_PYTRANSIT_INSTALL_MESSAGE = (
    "You must install pytransit to use TransitModelFit. Try:\n"
    "  conda install -c conda-forge pytransit\n"
    "or\n"
    "  pip install pytransit"
)

_LMFIT_INSTALL_MESSAGE = (
    "You must install lmfit to use TransitModelFit. Try:\n"
    "  conda install -c conda-forge lmfit\n"
    "or\n"
    "  pip install lmfit"
)

__all__ = ["TransitModelOptions", "TransitModelFit"]

# pytransit 2.9.2 stopped precomputing a radius-ratio weight table (the limb
# darkening weights are now computed exactly for each radius ratio) and
# deprecated ``klims``: passing it raises a FutureWarning, and the workaround
# in _roadrunner_kwargs is unnecessary there.
_PYTRANSIT_EXACT_WEIGHTS_VERSION = "2.9.2"


def _roadrunner_kwargs():
    """
    Keyword arguments for ``RoadRunnerModel`` that depend on the pytransit version.
    """
    if minversion("pytransit", _PYTRANSIT_EXACT_WEIGHTS_VERSION):
        return {}

    # Older pytransit precomputes a radius-ratio interpolation table bounded by
    # ``klims``. Its upper end must stay strictly above ``rp``'s allowed
    # maximum (0.5 in ``_default_params``): RoadRunner's native evaluator reads
    # one element past the table when ``k`` lands exactly on the upper limit
    # (an off-by-one in pytransit's boundary handling), which crashes with a
    # segfault/access violation on some platforms and silently returns a flat
    # light curve on others. Widening the upper limit keeps the whole fittable
    # ``rp`` range safely inside the table.
    return {"klims": (0.005, 0.6)}


def _default_params():
    """
    Default parameter set for a transit fit.

    Trend fitting is opt-in: the trend coefficients start with
    ``vary=False`` and are only fit if the user (or
    `~stellarphot.transit_fitting.TransitModelOptions`) turns them on. The
    baseline level is the other way around: it is fit unless the user fixes
    it.
    """
    params = lmfit.Parameters()
    params.add("t0", value=0.0, vary=True)
    params.add("period", value=1.0, vary=False)
    params.add("rp", value=0.1, vary=True, min=0.01, max=0.5)
    params.add("a", value=10.0, vary=True, min=1.0)
    params.add("inclination", value=90.0, vary=True, min=50, max=90)
    params.add("limb_u1", value=0.3, vary=False)
    params.add("limb_u2", value=0.3, vary=False)
    params.add("baseline", value=1.0, vary=True)
    params.add("airmass_trend", value=0.0, vary=False)
    params.add("width_trend", value=0.0, vary=False)
    params.add("spp_trend", value=0.0, vary=False)
    return params


# How close to one of its limits a fitted parameter has to end to count as
# being at that limit, as a fraction of the limit's size (or of the allowed
# range, if that is smaller).
_LIMIT_TOLERANCE = 0.1

# The same for a limit of exactly zero, which has no size to take a fraction
# of. Measured: the fitter leaves a parameter it has pushed against a limit
# of zero within 1e-17 of it or closer, while a real trend coefficient is
# rarely below 1e-8 (flux per count of sky).
_ZERO_LIMIT_TOLERANCE = 1e-12

# A fitted baseline further than this from one, or a fitted ``a`` below
# _MIN_PLAUSIBLE_A, marks a fit that has explained a drift in the data as
# part of a long, deep transit and not as a trend.
_BASELINE_TOLERANCE = 0.02
_MIN_PLAUSIBLE_A = 2.0


def _fit_problems(params):
    """
    Find the signs that a transit fit cannot be trusted.

    Parameters
    ----------
    params : `lmfit.Parameters`
        The parameters as a fit left them: values, uncertainties, limits and
        which of them were fit.

    Returns
    -------
    at_limit : list of str
        Names of the fitted parameters that ended at one of their limits.

    large_uncertainty : list of str
        ``["rp"]`` if ``rp`` was fit and its uncertainty is larger than its
        value or is missing, otherwise empty.

    implausible : list of str
        ``"baseline"`` if it was fit and ended more than 2% from one, and
        ``"a"`` if it was fit and ended below 2.

    reasons : list of str
        One phrase per problem found, saying what it is in plain words.

    Notes
    -----
    The rule, and the reasons for it, are in the Notes of
    `TransitModelFit.compare_detrend_options`.
    """
    at_limit = []
    large_uncertainty = []
    implausible = []
    reasons = []

    for name, param in params.items():
        if not param.vary:
            continue

        for which, limit in (("lower", param.min), ("upper", param.max)):
            if not np.isfinite(limit):
                continue
            if name == "inclination" and limit == 90:
                # A planet that crosses the middle of the star.
                continue
            if limit == 0:
                tolerance = _ZERO_LIMIT_TOLERANCE
            else:
                tolerance = _LIMIT_TOLERANCE * min(param.max - param.min, abs(limit))
            if abs(param.value - limit) <= tolerance:
                at_limit.append(name)
                reasons.append(
                    f"{name} ended at its {which} limit "
                    f"({param.value:.4g}, limit {limit:.4g})"
                )
                break

    rp = params["rp"]
    if rp.vary:
        if rp.stderr is None or not np.isfinite(rp.stderr):
            large_uncertainty.append("rp")
            reasons.append("the fit could not give an uncertainty for rp")
        elif rp.stderr > abs(rp.value):
            large_uncertainty.append("rp")
            reasons.append(
                f"the uncertainty of rp ({rp.stderr:.4g}) is larger than its "
                f"value ({rp.value:.4g})"
            )

    baseline = params["baseline"]
    if baseline.vary and abs(baseline.value - 1) > _BASELINE_TOLERANCE:
        implausible.append("baseline")
        reasons.append(
            f"the baseline ({baseline.value:.4g}) is more than "
            f"{_BASELINE_TOLERANCE:.0%} from one, the level the light curve "
            "was normalized to outside transit"
        )
    a = params["a"]
    if a.vary and a.value < _MIN_PLAUSIBLE_A:
        implausible.append("a")
        reasons.append(
            f"a ({a.value:.4g}) is below {_MIN_PLAUSIBLE_A:g}, an orbit "
            "almost touching the star"
        )

    return at_limit, large_uncertainty, implausible, reasons


def _describe_trends(trends):
    """
    Name a combination of trends in words, e.g. ``"airmass + width"``.
    """
    return " + ".join(trends) if trends else "no trends"


class TransitModelOptions(BaseModel):
    bin_size: float = 5.0
    keep_transit_time_fixed: bool = True
    transit_time_range: float = 60.0
    keep_radius_planet_fixed: bool = False
    keep_radius_orbit_fixed: bool = False
    fit_airmass: bool = False
    fit_width: bool = False
    fit_spp: bool = False


class TransitModelFit:
    """
    Transit model fits to observed light curves.

    The underlying transit light curve is computed with pytransit's
    `RoadRunnerModel
    <https://pytransit.readthedocs.io/en/latest/notebooks/models/roadrunner/roadrunner_model_example_1.html>`_
    using a quadratic limb-darkening law and a circular orbit. The fit is
    performed with `lmfit <https://lmfit.github.io/lmfit-py/>`_.

    Attributes
    ----------
    params : `lmfit.Parameters`
        The transit model parameters: ``t0``, ``period``, ``rp`` (planet
        radius in stellar radii), ``a`` (orbital radius in stellar radii),
        ``inclination`` (degrees), ``limb_u1``/``limb_u2`` (quadratic
        limb-darkening coefficients), ``baseline`` (the flux level outside
        transit) and the linear trend coefficients ``airmass_trend``,
        ``width_trend`` and ``spp_trend``. Read or set
        values, bounds and whether a parameter is fit through the standard
        lmfit attributes, e.g. ``mod.params["rp"].value``,
        ``mod.params["t0"].vary``, ``mod.params["a"].min`` and, after a
        fit, ``mod.params["rp"].stderr``.

    fit_result : `lmfit.minimizer.MinimizerResult` or None
        Result of the most recent call to ``fit``, including fit statistics
        like ``bic`` and ``nvarys``. ``None`` until ``fit`` has been run.

    fit_redchi : float or None
        Reduced chi-square of the most recent fit: the summed squared
        residuals per degree of freedom, in units of the quoted errors when
        ``weights`` are set and in flux units squared otherwise. ``None``
        until ``fit`` has been run.

    fit_excess_scatter : float or None
        Scatter, in the units of ``data``, that would have to be added in
        quadrature to every point's quoted error to bring ``fit_redchi`` to
        one; zero when the residuals are already no larger than the errors
        claim, and NaN for an unweighted fit. ``None`` until ``fit`` has
        been run.

        Both attributes describe the most recent call to ``fit``.
        ``compare_detrend_options()`` alone does not update them, since it
        fits each candidate combination directly; called with
        ``apply_best=True`` it does, because it finishes by calling ``fit``
        on the combination it applies (it applies none, and calls nothing,
        when the lowest-BIC fit is flagged as untrustworthy).

    times, airmass, width, spp, data, weights : array-like or None
        Independent variables and data for the fit; see the property
        docstrings.

    Notes
    -----
    The orbit is always circular; there is no eccentricity parameter.

    Trend fitting is opt-in: the trend coefficients default to
    ``vary=False`` even when a covariate (airmass, width, sky per pixel) is
    set. Enable them via `TransitModelOptions`, directly (e.g.
    ``mod.params["airmass_trend"].vary = True``) or with
    ``compare_detrend_options(apply_best=True)``.

    The model flux is::

        baseline * transit + airmass_trend * (airmass - mean(airmass))
                           + width_trend * (width - mean(width))
                           + spp_trend * (spp - mean(spp))

    where ``transit`` is one outside transit and each mean is over the
    finite, unmasked values of that covariate for the whole night.
    ``baseline`` is the flux level outside transit. It starts at one and is
    fit by default; fix it with ``mod.params["baseline"].vary = False``.
    Because it multiplies the transit, ``rp`` squared is the depth as a
    fraction of the star's light whatever the level, while a trend
    coefficient is the change in flux, in the units of ``data``, per unit
    change in the covariate.

    Both the baseline and the means are there so that the level of the
    light curve cannot be mistaken for a transit (issue #781). A trend in a
    covariate as measured (airmass between 1.2 and 1.4, say) would raise or
    lower the whole model by the coefficient times the covariate's mean,
    and a fit with no level of its own made up the difference with a
    deeper, longer transit. Subtracting the means removes most of that but
    not all of it: data are usually normalized over the points outside
    transit, the means are over every point, and the two differ unless the
    transit sits in the middle of the night. The free baseline takes up the
    rest. The means are still needed with it: they keep ``baseline`` at the
    level of the light curve itself, which is the level the depth is a
    fraction of, and not at the level extrapolated to where each covariate
    would be zero.

    The parameter uncertainties of a weighted fit are measured against the
    flux errors as quoted (``weights = 1 / error``): lmfit's default of
    rescaling the covariance so that the reduced chi-square comes out one
    is turned off, as it is in
    `~stellarphot.utils.magnitude_transforms.transform_to_catalog` (issues
    #690 and #699). Errors quoted ten times too small therefore give
    ``stderr`` values ten times too small -- and a ``fit_redchi`` near 100
    and a ``fit_excess_scatter`` near the real noise to say so. An
    unweighted fit keeps the rescaling, since it has no quoted errors and
    the residuals are then its only estimate of the noise.

    Examples
    --------
    Fit a transit, detrending against airmass::

        mod = TransitModelFit()
        mod.setup_model(t0=2455001.5, depth=12.1, duration=0.15, period=3.5)
        mod.times = times
        mod.data = fluxes
        mod.weights = 1 / flux_errors
        mod.airmass = airmass
        mod.params["airmass_trend"].vary = True

        result = mod.fit()

        print(mod.params["rp"].value, mod.params["rp"].stderr)
        print(result.bic)

        # Do the flux errors describe the data? A reduced chi-square well
        # above one, and an excess scatter comparable to the errors, say
        # they are too small -- and so are the stderr values above.
        print(mod.fit_redchi, mod.fit_excess_scatter)

        # Which detrending parameters does the BIC favor?
        bic_table = mod.compare_detrend_options()
    """

    def __init__(self):
        if RoadRunnerModel is None:
            raise ImportError(_PYTRANSIT_INSTALL_MESSAGE)
        if lmfit is None:
            raise ImportError(_LMFIT_INSTALL_MESSAGE)

        # pytransit's RoadRunnerModel with the quadratic limb-darkening law is
        # parameterized at evaluation time via ``evaluate(...)``, so no separate
        # parameter container is needed. The time array is supplied later via
        # ``set_data`` (see the ``times`` setter). The remaining keyword
        # arguments depend on the pytransit version; see _roadrunner_kwargs.
        self._transit_model = RoadRunnerModel("quadratic", **_roadrunner_kwargs())
        self._times = None
        self._airmass = None
        self._spp = None
        self._width = None
        self._data = None
        self.weights = None
        self.params = _default_params()
        self.fit_result = None
        self.fit_redchi = None
        self.fit_excess_scatter = None
        self._detrend_parameters = set()
        self._all_detrend_params = ["airmass", "width", "spp"]

    def _check_consistent_lengths(self, proposed_value):
        """
        Check that the proposed value has a length consistent with the
        other independent variables. Consistent means same length as others
        or the others are ``None``.
        """
        if proposed_value is None:
            return True

        new_length = len(proposed_value)
        for independent_var in [self._times, self._airmass, self._spp, self._width]:
            if independent_var is None:
                continue
            elif len(independent_var) != new_length:
                return False
        else:
            # All the lengths were good
            return True

    @property
    def times(self):
        """
        times : array-like
            Times at which the light curve is observed. Must be set before
            fitting.
        """
        return self._times

    @times.setter
    def times(self, value):
        if not self._check_consistent_lengths(value):
            raise ValueError(
                "Length of times not consistent with other independent variables."
            )
        self._times = value

        if value is not None:
            self._transit_model.set_data(np.asarray(value, dtype=float))

    @property
    def airmass(self):
        """
        airmass : array-like
            Airmass at each time. Must be set before fitting.
        """
        return self._airmass

    @airmass.setter
    def airmass(self, value):
        if not self._check_consistent_lengths(value):
            raise ValueError(
                "Length of airmass not consistent with other independent variables."
            )
        self._airmass = value

        if value is not None:
            self._detrend_parameters.add("airmass")
        else:
            self._detrend_parameters.discard("airmass")

    @property
    def width(self):
        """
        weights : array-like
            Weights to use for fitting. If not provided, all weights are
            set to 1.
        """
        return self._width

    @width.setter
    def width(self, value):
        if not self._check_consistent_lengths(value):
            raise ValueError(
                "Length of width not consistent with other independent variables."
            )
        self._width = value

        if value is not None:
            self._detrend_parameters.add("width")
        else:
            self._detrend_parameters.discard("width")

    @property
    def spp(self):
        """
        spp : array-like
            Sky per pixel at each time. Must be set before fitting.
        """
        return self._spp

    @spp.setter
    def spp(self, value):
        if not self._check_consistent_lengths(value):
            raise ValueError(
                "Length of spp not consistent with other independent variables."
            )
        self._spp = value

        if value is not None:
            self._detrend_parameters.add("spp")
        else:
            self._detrend_parameters.discard("spp")

    @property
    def data(self):
        """
        data : array-like
            Observed fluxes. Must be set before fitting.
        """
        return self._data

    @data.setter
    def data(self, value):
        if not self._check_consistent_lengths(value):
            raise ValueError(
                "Length of data not consistent with independent variables."
            )
        self._data = value

    def _centered_covariate(self, name):
        """
        A trend covariate measured from its own mean.

        Parameters
        ----------
        name : str
            Which covariate: ``"airmass"``, ``"width"`` or ``"spp"``.

        Returns
        -------
        `numpy.ndarray` or None
            The covariate minus the mean of its finite, unmasked values, or
            ``None`` if the covariate is not set.

        Notes
        -----
        Every use of a covariate (fitting, the model light curve and
        detrending) goes through this method, so they all subtract the same
        mean; see the class Notes for why it is subtracted at all (issue
        #781).

        The mean is computed from the covariate as it is at the time of the
        call rather than stored, so a covariate set or replaced after
        ``setup_model`` is handled the same way as one set before it. Values
        that are not finite are left out of the mean: one missing value then
        makes the model NaN at that point only, rather than at every point.
        Masked values of a masked array are left out of the mean as well.
        The number under a mask is otherwise used as it is, as it always
        has been.
        """
        value = getattr(self, name)
        if value is None:
            return None

        masked = np.ma.getmaskarray(value)
        value = np.asarray(value, dtype=float)
        usable = np.isfinite(value) & ~masked
        if not usable.any():
            # No mean to subtract; every point of the trend is undefined.
            return value
        return value - value[usable].mean()

    def _trend_covariates(self):
        """
        The centered covariates in the order ``_model_flux`` takes them
        (airmass, width, spp), with zeros standing in for any that is not
        set so that its trend contributes nothing.
        """
        centered = []
        for name in self._all_detrend_params:
            covariate = self._centered_covariate(name)
            if covariate is None:
                covariate = np.zeros(len(self.times))
            centered.append(covariate)
        return centered

    def _model_flux(self, params, airmass, width, spp):
        """
        Evaluate the model flux (the transit times the baseline level, plus
        additive linear trends) for the given parameters at the times
        currently set on the pytransit model.

        ``airmass``, ``width`` and ``spp`` are the centered covariates, as
        returned by ``_trend_covariates``.
        """
        p = params.valuesdict()
        flux = p["baseline"] * self._transit_model.evaluate(
            k=p["rp"],
            ldc=[p["limb_u1"], p["limb_u2"]],
            t0=p["t0"],
            p=p["period"],
            a=p["a"],
            i=np.radians(p["inclination"]),
        )
        flux += p["airmass_trend"] * airmass
        flux += p["width_trend"] * width
        flux += p["spp_trend"] * spp
        return flux

    def _residual(self, params, airmass, width, spp, weights):
        return (self._model_flux(params, airmass, width, spp) - self.data) * weights

    def _run_fit(self, params):
        """
        Run an lmfit minimization with the given parameters, returning the
        `lmfit.minimizer.MinimizerResult`.

        The fit runs on a copy of ``params``, so neither the input nor any
        instance state is modified. For each covariate that is not set, the
        corresponding trend parameter is forced to zero (and not varied) on
        that copy and an all-zero covariate is substituted. The covariates
        that are set are centered on their means; see ``_centered_covariate``.
        """
        params = params.copy()

        for name in self._all_detrend_params:
            if getattr(self, name) is None:
                params[f"{name}_trend"].set(value=0.0, vary=False)

        weights = self.weights if self.weights is not None else 1.0

        # method="least_squares" is scipy's Trust Region Reflective, which
        # handles a starting value that sits exactly on a bound (the default
        # inclination of 90 degrees is on its upper bound); MINPACK leastsq
        # does not.
        #
        # scale_covar is off for a weighted fit so that stderr believes the
        # quoted errors; see the class Notes (issues #690 and #699).
        return lmfit.minimize(
            self._residual,
            params,
            method="least_squares",
            scale_covar=self.weights is None,
            args=(*self._trend_covariates(), weights),
        )

    def setup_model(
        self,
        *,
        binned_data=None,
        t0=0,
        depth=0,
        duration=0,
        period=1,
        inclination=90,
        airmass_trend=0.0,
        width_trend=0.0,
        spp_trend=0.0,
        model_options=None,
    ):
        """
        Configure a transit model for fitting. The ``duration`` and ``depth``
        are used to estimate underlying fit parameters; they are not
        themselves fit parameters. Any previous parameter settings are reset
        to their defaults before the new values are applied.

        All arguments are keyword-only.

        Parameters
        ----------
        binned_data : `astropy.timeseries.BinnedTimeSeries`, optional
            Binned time series to load the times, data, weights and
            covariates from.

        t0 : float
            Time of the center of the transit. Can be in any units
            but should be consistent with the units for the ``period``
            and for the times used for fitting.

        depth : float
            Depth of the transit in parts per thousand. If zero (the
            default), the planet radius ``rp`` is left at its default
            starting value instead of being estimated.

        duration : float
            Duration of the transit, in the same units as ``t0`` and
            ``period``. If zero (the default), the orbital radius ``a`` is
            left at its default starting value instead of being estimated.
            Must be smaller than the ``period``.

        period : float
            Period of the planet. Should be in the same units as ``t0``
            and times used for fitting.

        inclination : float
            Inclination of the orbit, in degrees.

        airmass_trend : float, optional
            Coefficient for a linear trend in airmass.

        width_trend : float
            Coefficient for a linear trend in stellar width.

        spp_trend : float
            Coefficient for a linear trend in sky per pixel.

        model_options : TransitModelOptions, optional
            Options for the transit model fit, mapped onto the ``vary``
            flags (and, for ``t0``, the bounds) of the parameters.

        Returns
        -------
        None
            Sets values for the model parameters.

        Raises
        ------
        ValueError
            If ``duration`` is not smaller than ``period``.
        """
        if duration >= period:
            raise ValueError(
                f"The transit duration ({duration}) must be smaller than "
                f"the period ({period})."
            )

        if binned_data:
            self.times = (
                np.array(
                    (
                        binned_data["time_bin_start"] + binned_data["time_bin_size"] / 2
                    ).value
                )
                - 2400000
            )
            self.data = binned_data["normalized_flux"].value
            self.weights = 1 / (binned_data["normalized_flux_error"].value)
            self.airmass = np.array(binned_data["airmass"])
            self.width = np.array(binned_data["width"])
            self.spp = np.array(binned_data["sky_per_pix_avg"])

        self.params = _default_params()

        # rp is related to depth in a straightforward way; a nonpositive
        # depth means "no estimate," leaving rp at its default. Seeding rp
        # at zero would in any case start the fit below rp's lower bound.
        if depth > 0:
            self.params["rp"].value = np.sqrt(depth / 1000)

        # The estimate below assumes a circular orbit and inclination of
        # 90 degrees (edge on). This should be fine as a starting point
        # for the fit. A nonpositive duration means "no estimate," leaving
        # a at its default.
        #
        # See Kipping, eq. 16 at
        # https://doi.org/10.1111/j.1365-2966.2010.16894.x
        if duration > 0:
            self.params["a"].value = 1 / np.sin(duration * np.pi / period)

        self.params["period"].value = period
        self.params["inclination"].value = inclination
        self.params["t0"].value = t0
        self.params["airmass_trend"].value = airmass_trend
        self.params["width_trend"].value = width_trend
        self.params["spp_trend"].value = spp_trend

        if model_options is not None:
            half_range = (model_options.transit_time_range * u.min).to("day").value / 2
            self.params["t0"].min = t0 - half_range
            self.params["t0"].max = t0 + half_range
            self.params["t0"].vary = not model_options.keep_transit_time_fixed

            self.params["a"].vary = not model_options.keep_radius_orbit_fixed
            self.params["rp"].vary = not model_options.keep_radius_planet_fixed

            self.params["airmass_trend"].vary = model_options.fit_airmass
            self.params["width_trend"].vary = model_options.fit_width
            self.params["spp_trend"].vary = model_options.fit_spp

    def fit(self):
        """
        Fit the model to the data and update ``params`` with the best-fit
        values and uncertainties.

        Returns
        -------
        `lmfit.minimizer.MinimizerResult`
            The full fit result, also stored as ``fit_result``. Includes
            fit statistics like ``bic``.

        Raises
        ------
        ValueError
            If the times or the data have not been set. If the fit itself
            raises, ``params``, ``fit_result``, ``fit_redchi`` and
            ``fit_excess_scatter`` are left untouched.
        """
        if self.times is None:
            raise ValueError("The times must be set before trying to fit.")
        if self.data is None:
            raise ValueError("The data must be set before trying to fit.")

        result = self._run_fit(self.params)

        # Every diagnostic is computed before any state is assigned, so a
        # fit that raises leaves the instance exactly as it was.
        if self.weights is None:
            sigma = None
        else:
            # A weight of zero -- lmfit's idiom for excluding a point -- maps
            # to an infinite sigma here; quoted_redchi and excess_scatter
            # both drop such points rather than dividing by that weight.
            with np.errstate(divide="ignore"):
                sigma = 1 / np.asarray(self.weights, dtype=float)
        redchi = quoted_redchi(result, sigma, self.weights)
        excess = excess_scatter(result, sigma, self.weights)

        self.fit_result = result
        self.fit_redchi = redchi
        self.fit_excess_scatter = excess

        # Copy the best-fit values and uncertainties back into the user's
        # parameters without touching vary/min/max, so user choices (e.g. a
        # trend enabled while its covariate is unset) survive the fit.
        for name, param in result.params.items():
            self.params[name].value = param.value
            self.params[name].stderr = param.stderr

        return result

    def compare_detrend_options(self, apply_best=False):
        """
        Compare fits with every combination of trends by their BIC.

        A fit is run for every on/off combination of the trend parameters
        whose covariate is set, ranked by the Bayesian Information
        Criterion, and flagged if it cannot be trusted. Each candidate fit
        runs on a copy of ``params`` — with the trends in the combination
        varying, and the others fixed at zero — so this method does not
        change the state of the model unless ``apply_best`` is set.

        Parameters
        ----------
        apply_best : bool, optional
            If True, apply the lowest-BIC combination to ``params`` (each
            trend in it is varied, the others are zeroed and fixed) and run
            ``fit`` -- unless that combination's fit is flagged, in which
            case nothing is applied.

        Returns
        -------
        `astropy.table.Table`
            One row per combination, sorted by ascending BIC (lowest
            first), with a bool column per available trend (``airmass``,
            ``width``, ``spp``), a ``BIC`` column and three string columns
            that flag a fit. ``at_limit`` names the parameters that ended at
            one of their limits, separated by commas. ``large_uncertainty``
            is ``"rp"`` if the uncertainty of ``rp`` is larger than its
            value, or missing. ``implausible`` names ``baseline`` if it
            ended more than 2% from one and ``a`` if it ended below 2. All
            three columns are empty for a fit with none of these problems.

        Warns
        -----
        `~astropy.utils.exceptions.AstropyUserWarning`
            If ``apply_best`` is True and the lowest-BIC combination's fit
            is flagged. The message names the combination and says what is
            wrong with its fit.

        Notes
        -----
        A low BIC says only that a combination follows the data closely. It
        can do that with a transit that is not believable -- typically by
        running the planet's radius up to the largest value allowed -- so
        each fit is also checked in three ways (issue #781).

        At a limit: a parameter that was fit is flagged when it ends within
        a tenth of the limit's own size from that limit, or within a tenth
        of the allowed range if that is smaller. With the default limits
        that is ``rp`` of 0.451 or more, or 0.011 or less; ``a`` of 1.1 or
        less; and ``inclination`` of 54 degrees or less. Near counts, not
        only exactly on, because the fitter closes in on a limit without
        always reaching it. The tolerance scales with the limit so that a
        real, shallow transit (``rp`` of 0.05, say) is not taken to be at
        the lower limit of 0.01, and falls back on the range for a
        parameter like ``t0``, whose size depends on where the calendar
        starts. A limit of exactly zero has no size, so there the parameter
        must end within 1e-12 of it; the fitter stops much closer than that
        when it has pushed a parameter against zero. An ``inclination`` at
        an upper limit of 90 degrees is never flagged: that is a planet
        crossing the middle of the star, and angles beyond 90 only repeat
        the ones below it. Parameters that are held fixed, or that have no
        limits (``baseline``, unless it is given some), are not checked.

        Uncertainty larger than the value: checked for ``rp`` only, when it
        is fit. Zero there means no planet, so an uncertainty larger than
        the value means the data did not measure one. A missing uncertainty
        is flagged in the same way; lmfit gives none when, for example, the
        fit ends on an orbit that misses the star. The comparison is not
        made for the other parameters. For ``t0`` and the trend
        coefficients it says nothing: one is a date, and zero is a proper
        value for a trend. A good fit with ``inclination`` at 90 degrees
        usually comes with an uncertainty of thousands of degrees or more,
        because tipping the orbit slightly away from edge-on barely changes
        the light curve. And ``a``, which is tied to the inclination, is
        often less certain than its own value in a fit of a shallow transit
        that has the depth right.

        Implausible values: with the baseline free, a fit can explain a
        slow drift in the data without any trend, by raising the baseline
        and stretching the transit until it covers most of the night. That
        fit has one parameter fewer than the right one, so on a shallow
        transit, or one with only ingress or egress observed, it can have
        the lowest BIC. It shows up as a ``baseline`` well away from one
        and a small ``a`` (a long transit needs an orbit close to the
        star). A fitted ``baseline`` more than 2% from one is flagged, and
        so is a fitted ``a`` below 2. In simulated nights these caught
        most such fits and none of the good ones. The baseline check
        assumes the light curve was normalized to one outside transit.

        When the lowest-BIC fit is flagged, ``apply_best`` applies nothing:
        ``params``, ``fit_result``, ``fit_redchi`` and
        ``fit_excess_scatter`` are left exactly as they were. It does not
        fall back on the next combination in the table, because a
        combination that fits the data worse and passes the checks is not
        thereby right; in trials it often left out a trend that was really
        there and gave a transit of the wrong depth. The table lists every
        combination with its flags. To use one of them, turn its trends on
        by hand (``params["airmass_trend"].vary = True``, and so on) and
        call ``fit``.
        """
        if self.times is None:
            raise ValueError("The times must be set before trying to fit.")
        if self.data is None:
            raise ValueError("The data must be set before trying to fit.")

        available = [
            name
            for name in self._all_detrend_params
            if name in self._detrend_parameters
        ]

        # One (table row, reasons not to trust the fit) pair per combination.
        candidates = []
        for combo in itertools.product([False, True], repeat=len(available)):
            params = self.params.copy()
            for name, enabled in zip(available, combo, strict=True):
                if enabled:
                    params[f"{name}_trend"].vary = True
                else:
                    params[f"{name}_trend"].set(value=0.0, vary=False)

            result = self._run_fit(params)
            at_limit, large_uncertainty, implausible, reasons = _fit_problems(
                result.params
            )

            row = dict(zip(available, combo, strict=True))
            row["BIC"] = result.bic
            row["at_limit"] = ", ".join(at_limit)
            row["large_uncertainty"] = ", ".join(large_uncertainty)
            row["implausible"] = ", ".join(implausible)
            candidates.append((row, reasons))

        candidates.sort(key=lambda candidate: candidate[0]["BIC"])
        comparison = Table(rows=[row for row, _ in candidates])

        if apply_best:
            best, reasons = candidates[0]
            if reasons:
                trends = _describe_trends([name for name in available if best[name]])
                warnings.warn(
                    "Nothing was applied. The combination of trends with the "
                    f"lowest BIC ({trends}) gave a fit that cannot be trusted: "
                    f"{'; '.join(reasons)}. The parameters and any earlier fit "
                    "are as they were. The table that is returned lists every "
                    "combination and flags the fits that have a problem; to "
                    "use one of them, turn its trends on by hand and call "
                    "fit().",
                    AstropyUserWarning,
                    stacklevel=2,
                )
            else:
                for name in available:
                    if best[name]:
                        self.params[f"{name}_trend"].vary = True
                    else:
                        self.params[f"{name}_trend"].set(value=0.0, vary=False)
                self.fit()

        return comparison

    def _detrend(self, model, detrend_by):
        if detrend_by == "all":
            detrend_by = [
                p for p in self._all_detrend_params if p in self._detrend_parameters
            ]
        elif isinstance(detrend_by, str):
            detrend_by = [detrend_by]

        # The same centered covariate the model was built with, so that
        # detrending removes exactly the trend the model added.
        detrended = model.copy()
        for trend in detrend_by:
            detrended = detrended - (
                self.params[f"{trend}_trend"].value * self._centered_covariate(trend)
            )

        return detrended

    def data_light_curve(self, data=None, detrend_by=None):
        """
        Function to return data light curve, optionally detrended by one or
        more parameters.

        Parameters
        ----------

        data : array-like, optional
            Data to use for calculating the light curve. If not provided,
            the data used for fitting will be used.

        detrend_by : str or list of str
            Parameter(s) to detrend by. If ``None``, no detrending is
            done. If ``'all'``, all parameters that are set will be
            used for detrending.

        Returns
        -------

        data : array-like
            Data light curve, detrended if requested.

        Notes
        -----
        Detrending subtracts the fitted trends and nothing else. The
        detrended data therefore sit at the fitted ``baseline`` outside
        transit, as the detrended model does, and not at one; divide both by
        ``params["baseline"].value`` for a light curve normalized to one.
        """
        data = data if data is not None else self.data

        if detrend_by is not None:
            data = self._detrend(data, detrend_by)

        return data

    def data_detrended_outside_transit(self, ingress, egress):
        """
        The data with the trends removed that the out-of-transit points
        alone give, on a scale where the out-of-transit level is one.

        Parameters
        ----------
        ingress : float
            Time at which the transit starts, in the units of ``times``.
            Points earlier than this are out of transit.

        egress : float
            Time at which the transit ends, in the units of ``times``.
            Points later than this are out of transit.

        Returns
        -------
        `numpy.ma.MaskedArray`
            The data, at every time, minus the trends and divided by the
            fitted out-of-transit level. Points whose data are masked or not
            finite are masked.

        Raises
        ------
        ValueError
            If ``ingress`` is not before ``egress``, or if there are fewer
            usable out-of-transit points than quantities to fit (the level
            and one coefficient for each trend being fit).

        Warns
        -----
        `~astropy.utils.exceptions.AstropyUserWarning`
            If the out-of-transit points are all on one side of the
            transit. The trends are fitted to that side alone.

        Notes
        -----
        A level and a linear trend in each covariate whose trend is set to
        vary are fitted by weighted linear least squares (with ``weights``)
        to the out-of-transit points, with no transit model; a trend that is
        not set to vary is subtracted with the coefficient it is held at.
        ``fit`` need not have been run, and ``params`` is not changed.

        The TFOP SG1 guidelines ask for this beside the data detrended with
        the transit fit, as a check on that fit that assumes no transit
        shape (issue #795).

        Points whose data are masked, whose data, weight or covariates are
        not finite, or whose weight is zero, are left out of the fit.
        """
        if not ingress < egress:
            raise ValueError(
                f"The ingress must be before the egress, but they are {ingress} "
                f"and {egress}."
            )

        times = np.asarray(self.times, dtype=float)
        # A masked point is not a measurement, whatever number is under the
        # mask: binning a night that has a gap leaves a flux of zero there.
        data = np.ma.filled(np.ma.asarray(self.data, dtype=float), np.nan)
        weights = np.broadcast_to(
            np.asarray(1.0 if self.weights is None else self.weights, dtype=float),
            data.shape,
        )

        available = [
            name
            for name in self._all_detrend_params
            if name in self._detrend_parameters
        ]
        fitted = [name for name in available if self.params[f"{name}_trend"].vary]

        # A trend held at a fixed coefficient comes off as it is.
        data = self._detrend(data, [name for name in available if name not in fitted])

        # The same centered covariates as the transit fit uses, so the level
        # fitted here means what ``baseline`` means there.
        design = np.column_stack(
            [np.ones(len(data))] + [self._centered_covariate(name) for name in fitted]
        )

        usable = (
            np.isfinite(data)
            & np.isfinite(design).all(axis=1)
            & np.isfinite(weights)
            & (weights > 0)
        )
        before = usable & (times < ingress)
        after = usable & (times > egress)
        outside = before | after

        n_fitted = design.shape[1]
        if outside.sum() < n_fitted:
            raise ValueError(
                f"Detrending needs at least {n_fitted} usable out-of-transit "
                f"points to fit the level and {n_fitted - 1} trend(s), but "
                f"only {outside.sum()} of the times are before {ingress} or "
                f"after {egress}."
            )

        if not before.any() or not after.any():
            warnings.warn(
                "There are out-of-transit points on only one side of the "
                "transit, so the trends removed from the out-of-transit "
                "detrended light curve were fitted to that side alone and "
                "may not hold across the transit.",
                AstropyUserWarning,
                stacklevel=2,
            )

        row_weights = weights[outside]
        coefficients, *_ = np.linalg.lstsq(
            design[outside] * row_weights[:, np.newaxis],
            data[outside] * row_weights,
            rcond=None,
        )
        level = coefficients[0]
        trend = design[:, 1:] @ coefficients[1:]

        return np.ma.masked_invalid((data - trend) / level)

    def model_light_curve(self, at_times=None, detrend_by=None):
        """
        Calculate the light curve corresponding to the model, optionally
        detrended by one or more parameters.

        Parameters
        ----------
        at_times : array-like
            Times at which to calculate the model. If not provided, the
            times used for fitting will be used. The trends are calculated
            from the airmass, width and sky covariates set on the model,
            which belong to the model's own times, so ``at_times`` must have
            the same length as those times; a mismatched length raises
            ``ValueError``.

        detrend_by : str or list of str
            Parameter(s) to detrend by. If ``None``, no detrending is
            done. If ``'all'``, all parameters that are set will be
            used for detrending.

        Returns
        -------
        model : array-like
            Model light curve: ``baseline`` times the transit, plus the
            trends that were not removed.
        """
        if self.times is None:
            raise ValueError(
                "The times must be set before computing a model light curve."
            )

        airmass, width, spp = self._trend_covariates()

        if at_times is not None:
            at_times = np.asarray(at_times, dtype=float)
            # The trend covariates (airmass/width/spp) are the ones supplied for
            # the model's own times, so at_times must line up with them. Check
            # before repointing the pytransit model so a bad call cannot leave
            # the instance in a corrupted state.
            if len(at_times) != len(self.times):
                raise ValueError(
                    "at_times must have the same length as the model times "
                    f"({len(self.times)}) so the airmass/width/spp trend "
                    f"covariates line up; got length {len(at_times)}."
                )
            # Temporarily point the transit model at the new times, restoring
            # the original times even if evaluation fails.
            self._transit_model.set_data(at_times)
            try:
                model = self._model_flux(self.params, airmass, width, spp)
            finally:
                self._transit_model.set_data(np.asarray(self.times, dtype=float))
        else:
            model = self._model_flux(self.params, airmass, width, spp)

        if detrend_by is not None:
            model = self._detrend(model, detrend_by)

        return model
