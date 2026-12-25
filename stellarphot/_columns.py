"""Read numbers from table columns that may have no unit or have missing values."""

import numpy as np
from astropy import units as u
from astropy.time import TimeDelta

__all__ = ["exposure_in_seconds", "is_missing"]


def is_missing(column):
    """Return a boolean array, ``True`` where a value is masked or not finite."""
    values = np.asarray(getattr(column, "unmasked", column), dtype=float)
    return ~np.isfinite(values) | np.asarray(getattr(column, "mask", False))


def exposure_in_seconds(exposure):
    """
    Return exposure times that can safely be added to a `~astropy.time.Time`.

    An exposure without a unit, such as one read from a CSV file, is in seconds, the
    unit that `~stellarphot.PhotometryData` requires. Astropy would take it as days.
    Astropy also takes a column of seconds as days if any of its values is masked, so
    missing values are NaN in the result, never masked.
    """
    if isinstance(exposure, TimeDelta):
        exposure = exposure.to(u.second)
    seconds = u.Quantity(getattr(exposure, "unmasked", exposure), u.second)
    seconds[is_missing(exposure)] = np.nan
    return seconds
