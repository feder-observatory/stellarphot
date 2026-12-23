# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Catalog-fetcher factory functions.

These build a :class:`stellarphot.CatalogData` table from an online catalog
(Vizier/astroquery). They live here, separate from :mod:`stellarphot.core`,
because they are data *retrieval* helpers rather than data-structure
definitions. ``core.py`` holds the table classes only.
"""

from decimal import ROUND_DOWN, Decimal

import numpy as np
from astropy import units as u

from .core import CatalogData
from .settings import PassbandMap

__all__ = [
    "apass_dr9",
    "vsx_vizier",
    "refcat2",
]


def _iau_designation_ids(acronym, ra_deg, dec_deg, precision=4):
    """
    Build coordinate-based identifiers based on the guidelines in the
    `IAU designation specification <https://cds.unistra.fr/Dic/iau-spec.html>`_.

    Parameters
    ----------
    acronym : str
        Acronym the designations start with, e.g. ``"APASSSP"``.

    ra_deg, dec_deg : array-like of float
        Right ascension and declination in degrees. Must be finite.

    precision : int, optional
        Number of digits after the decimal point. The IAU spec says the
        precision should be commensurate with the positional accuracy of the
        catalog; the default of 4 (0.36 arcsec bins) suits APASS DR9.

    Returns
    -------
    list of str
        One designation per coordinate, e.g. ``"APASSSP J359.9896+00.0121"``.

    Notes
    -----
    As the IAU spec requires, coordinates are truncated (not rounded), so a
    designation names the small field on the sky that actually contains the
    source, there is a space between the acronym and the coordinates, RA is
    unsigned while Dec always carries a sign, and each coordinate is
    zero-padded to fixed width (RA to three digits before the decimal, Dec
    to two). RA is reduced modulo 360 so it stays in [0, 360).
    """
    ra_deg = np.asarray(ra_deg, dtype=float)
    dec_deg = np.asarray(dec_deg, dtype=float)
    if not (np.isfinite(ra_deg).all() and np.isfinite(dec_deg).all()):
        raise ValueError(
            "Coordinates must be finite to generate IAU designations; "
            "input contains NaN, inf, or masked values."
        )

    # Truncation via arithmetic (trunc(x * 10**p) / 10**p) or via formatting
    # with an extra digit both misbehave at float bin edges; Decimal on the
    # float's repr truncates the printed digits exactly.
    quantum = Decimal(1).scaleb(-precision)
    ra_fmt = f"0{precision + 4}.{precision}f"
    dec_fmt = f"+0{precision + 4}.{precision}f"

    def _trunc(value):
        return Decimal(repr(float(value))).quantize(quantum, rounding=ROUND_DOWN)

    return [
        f"{acronym} J{format(_trunc(ra % 360), ra_fmt)}{format(_trunc(dec), dec_fmt)}"
        for ra, dec in zip(ra_deg, dec_deg, strict=True)
    ]


def _process_refcat2(catalog):
    """
    Prepare a raw Vizier refcat2 table:

    1. Filter out galaxies from the catalog.
    2. Only keep stars that are in the Gaia DR2 catalog.
    3. Add a coordinate-based designation to the catalog as the ID column.
    """
    # 1.
    # The refcat2 paper says that "Virtually all galaxies can be rejected by
    # selecting objects for which Gaia provides a nonzero proper-motion
    # uncertainty," which in the Vizier download are called e_pmRA and e_pmDE,
    # "at the cost of about 0.7% of all real stars." Seems like a reasonable
    # trade-off. Vizier omits the zero entries and astroquery returns a mask for the
    # zero entries, so galaxies are the masked ones.
    galaxies = catalog["e_pmRA"].mask & catalog["e_pmDE"].mask
    catalog = catalog[~galaxies]

    # 2.
    # Also from the paper, "A non-Gaia star may be identified in Refcat2 because it
    # will always have dGaia = 0." In the Vizier version of refcat2, this column is
    # called e_Gmag and instead of being zero, the value is masked.
    catalog = catalog[~catalog["e_Gmag"].mask]

    # 3.
    # Refcat2 has no ID column, so generate an IAU-style designation from the
    # coordinates, as apass_dr9 does. Nothing downstream needs the ID to be a
    # Gaia ID, and generating it locally avoids a crossmatch against a service
    # (CDS XMatch) that has no mirrors, unlike the Vizier queries.
    # precision=5 (0.036 arcsec bins) matches Gaia DR2's sub-milliarcsecond
    # positions and guarantees unique ids: Gaia DR2 resolves nothing closer
    # than ~0.4 arcsec, so no two refcat2 stars can share a bin.
    catalog["id"] = _iau_designation_ids(
        "REFCAT2SP",
        np.asarray(catalog["RA_ICRS"]),
        np.asarray(catalog["DE_ICRS"]),
        precision=5,
    )

    return catalog


def _refcat2_griz_to_sloan_primed(catalog):
    """
    Replace the g, r, i and z columns of a raw refcat2 table with primed Sloan
    magnitudes, keeping the native Pan-STARRS1 values as ``gp1mag``,
    ``e_gp1mag`` and so on.
    """
    # Imported here because stellarphot.utils imports this module.
    from .utils.magnitude_system_transforms import panstarrs1_to_usno_prime

    # to_pandas turns masked values into NaN.
    native = [
        catalog[[f"{prefix}{band}mag" for band in "griz"]].to_pandas().to_numpy(float)
        for prefix in ("", "e_")
    ]
    primed = panstarrs1_to_usno_prime(*native)
    for prefix, values in zip(("", "e_"), primed, strict=True):
        for index, band in enumerate("griz"):
            name = f"{prefix}{band}mag"
            catalog.rename_column(name, f"{prefix}{band}p1mag")
            catalog[name] = values[:, index]
    return catalog


def apass_dr9(
    field_center,
    radius=1 * u.degree,
    clip_by_frame=False,
    padding=100,
    magnitude_limit=None,
    magnitude_limit_passband=None,
    backends=None,
):
    """
    Return the items from APASS DR9 that are within the search radius and
    (optionally) within the field of view of a frame.

    Parameters
    ----------
    field_center : `astropy.coordinates.SkyCoord`, `astropy.wcs.WCS`, or FITS header
        Either a `~astropy.coordinates.SkyCoord` object, a `~astropy.wcs.WCS` object
        or a FITS header with WCS information. The input coordinate should be the
        center of the frame; if a header or WCS is the input then the center of the
        frame will be determined from the WCS.

    radius : `astropy.units.Quantity`, optional
        Radius around which to search.

    clip_by_frame : bool, optional
        If ``True``, only return items that are within the field of view
        of the frame.

    padding : int, optional
        Coordinates need to be at least this many pixels in from the edge
        of the frame to be considered in the field of view. Default value
        is 100.

    magnitude_limit : float, optional
        If provided, only return items with magnitudes less than or equal
        to this value.

    magnitude_limit_passband : str, optional, default is "V"
        If provided, the passband to use for the magnitude limit. The name of
        the passband must be one of the AAVSO standard passband names.

    backends : list of `stellarphot.catalog_backends.CatalogBackend`, optional
        Sources to query, in order. Default is
        `stellarphot.catalog_backends.default_backends`, which is controlled
        by the ``STELLARPHOT_CATALOG_SOURCES`` and ``STELLARPHOT_CATALOG_DIR``
        environment variables and otherwise tries VizieR first.

    Returns
    -------

    `stellarphot.CatalogData`
        Table of catalog information.

    Notes
    -----
    APASS DR9 does not include an identifier column. Though Vizier does provide
    a ``recno`` column, it does not stay the same over time. This function generates
    an ID based on the coordinates of the APASS star, following the guidelines in
    `IAU designation specification <https://cds.unistra.fr/Dic/iau-spec.html>`_.

    """
    apass_colnames = {
        # There is no APASS ID, and this isn't a real ID either...but we need something
        # for ID, and every APASS line is guaranteed to have a field number, so we'll
        # use it. We replace the id column below anyway.
        "Field": "id",
        "RAJ2000": "ra",
        "DEJ2000": "dec",
    }

    if magnitude_limit is None and magnitude_limit_passband is not None:
        raise ValueError(
            "If you provide a magnitude_limit_passband, you must also "
            "provide a magnitude_limit."
        )
    if magnitude_limit is not None and magnitude_limit_passband is None:
        magnitude_limit_passband = "V"

    aavso_passband_to_aavso_colnames = dict(
        B="Bmag",
        V="Vmag",
        SG="g'mag",
        SR="r'mag",
        SI="i'mag",
    )
    # Make sure the magnitude limit passband is one of the AAVSO standard passband names
    if magnitude_limit_passband:
        if magnitude_limit_passband not in aavso_passband_to_aavso_colnames:
            raise ValueError(
                "magnitude_limit_passband must be one of "
                f"{', '.join(aavso_passband_to_aavso_colnames.keys())}."
            )
        else:
            # If it is valid, then use the refcat2 column name for the passband
            magnitude_limit_passband = aavso_passband_to_aavso_colnames[
                magnitude_limit_passband
            ]

    if magnitude_limit is None:
        # If no magnitude limit is provided, then we will not filter the catalog
        # by magnitude.
        magnitude_limit_passband = None

    raw_catalog = CatalogData.from_vizier(
        field_center,
        "II/336/apass9",
        radius=radius,
        clip_by_frame=clip_by_frame,
        padding=padding,
        colname_map=apass_colnames,
        magnitude_limit=magnitude_limit,
        magnitude_limit_passband=magnitude_limit_passband,
        backends=backends,
    )

    # IAU requires an acronym to start, so make it APASS plus SP for stellarphot
    raw_catalog["id"] = _iau_designation_ids(
        "APASSSP",
        raw_catalog["ra"].to("degree").value,
        raw_catalog["dec"].to("degree").value,
    )

    # Translate the passbands to AAVSO standard names.
    # No need to change B and V since those are already correct.
    # Do this *after* initialization so that the original APASS band names
    # are used for the tidy-ification operation.
    raw_catalog.passband_map = PassbandMap(
        name="APASS",
        your_filter_names_to_aavso={
            "g": "SG",
            "r": "SR",
            "i": "SI",
            "g'": "SG",
            "r'": "SR",
            "i'": "SI",
        },
    )
    raw_catalog._update_passbands()

    return raw_catalog


def vsx_vizier(
    field_center,
    radius=1 * u.degree,
    clip_by_frame=False,
    padding=100,
    magnitude_limit=None,
    magnitude_limit_passband=None,
    backends=None,
):
    """
    Return the items from the copy of VSX on Vizier that are within the search
    radius and (optionally) within the field of view of a frame.

    Parameters
    ----------
    field_center : `astropy.coordinates.SkyCoord`, `astropy.wcs.WCS`, or FITS header
        Either a `~astropy.coordinates.SkyCoord` object, a `~astropy.wcs.WCS` object
        or a FITS header with WCS information. The input coordinate should be the
        center of the frame; if a header or WCS is the input then the center of the
        frame will be determined from the WCS.

    radius : `astropy.units.Quantity`, optional
        Radius around which to search.

    clip_by_frame : bool, optional
        If ``True``, only return items that are within the field of view
        of the frame.

    padding : int, optional
        Coordinates need to be at least this many pixels in from the edge
        of the frame to be considered in the field of view. Default value
        is 100.

    magnitude_limit : float, optional
        If provided, only return items with a brightest magnitudes less than or equal
        to this value.

    magnitude_limit_passband : str, optional, default is "max"
        There is no straightforward way to limit the VSX catalog by passband. The
        magnitude limit will be applied to the variable star's magnitude at maximum
        brightness, and the only valid value for this parameter is "max".

    backends : list of `stellarphot.catalog_backends.CatalogBackend`, optional
        Sources to query, in order. Default is
        `stellarphot.catalog_backends.default_backends`, which is controlled
        by the ``STELLARPHOT_CATALOG_SOURCES`` and ``STELLARPHOT_CATALOG_DIR``
        environment variables and otherwise tries VizieR first.

    Returns
    -------
    `stellarphot.CatalogData`
        Table of catalog information.
    """
    vsx_map = dict(
        Name="id",
        RAJ2000="ra",
        DEJ2000="dec",
    )

    if magnitude_limit_passband is not None:
        raise ValueError(
            "There is no straightforward way to limit the VSX catalog by passband. "
            "The magnitude limit will be applied to the variable star's magnitude "
            "at maximum."
        )

    if magnitude_limit is not None:
        magnitude_limit_passband = "max"

    # This one is easier -- it already has the passband in a column name.
    # We'll use the maximum magnitude as the magnitude column.
    def prepare_cat(cat):
        cat.rename_column("max", "mag")
        cat.rename_column("n_max", "passband")
        return cat

    return CatalogData.from_vizier(
        field_center,
        "B/vsx/vsx",
        radius=radius,
        clip_by_frame=clip_by_frame,
        padding=padding,
        colname_map=vsx_map,
        prepare_catalog=prepare_cat,
        no_catalog_error=True,
        tidy_catalog=False,
        magnitude_limit=magnitude_limit,
        magnitude_limit_passband=magnitude_limit_passband,
        backends=backends,
    )


def refcat2(
    field_center,
    radius=1 * u.degree,
    clip_by_frame=False,
    padding=100,
    magnitude_limit=None,
    magnitude_limit_passband=None,
    backends=None,
):
    """
    Return the items from Refcat2 that are within the search radius and
    (optionally) within the field of view of a frame.

    Parameters
    ----------
    field_center : `astropy.coordinates.SkyCoord`, `astropy.wcs.WCS`, or FITS header
        Either a `~astropy.coordinates.SkyCoord` object, a `~astropy.wcs.WCS` object
        or a FITS header with WCS information. The input coordinate should be the
        center of the frame; if a header or WCS is the input then the center of the
        frame will be determined from the WCS.

    radius : `astropy.units.Quantity`, optional
        Radius around which to search.

    clip_by_frame : bool, optional
        If ``True``, only return items that are within the field of view
        of the frame.

    padding : int, optional
        Coordinates need to be at least this many pixels in from the edge
        of the frame to be considered in the field of view. Default value
        is 100.

    magnitude_limit : float, optional
        If provided, only return items with magnitudes less than or equal
        to this value. The limit is applied to the native Pan-STARRS1
        magnitude; see Notes.

    magnitude_limit_passband : str, optional, default is "SR"
        If provided, the passband to use for the magnitude limit. The name of
        the passband must be one of the AAVSO standard passband names.

    backends : list of `stellarphot.catalog_backends.CatalogBackend`, optional
        Sources to query, in order. Default is
        `stellarphot.catalog_backends.default_backends`, which is controlled
        by the ``STELLARPHOT_CATALOG_SOURCES`` and ``STELLARPHOT_CATALOG_DIR``
        environment variables and otherwise tries VizieR first.

    Returns
    -------

    `stellarphot.CatalogData`
        Table of catalog information.

    Notes
    -----
    Refcat2 does not include an identifier column. This function generates
    an ID based on the coordinates of the refcat2 star, following the
    guidelines in the
    `IAU designation specification <https://cds.unistra.fr/Dic/iau-spec.html>`_.

    The reference for the refcat2 paper is:

    Tonry, J. L., Denneau, L., Flewelling, H., et al. 2018, ApJ, 867,
    https://iopscience.iop.org/article/10.3847/1538-4357/aae386

    The g, r, i and z magnitudes in refcat2 are on the Pan-STARRS1 system.
    They are kept as passbands ``gp1``, ``rp1``, ``ip1`` and ``zp1``, and
    ``SG``, ``SR``, ``SI`` and ``SZ`` hold them converted to the primed Sloan
    system, u'g'r'i'z', which the APASS Sloan magnitudes are on. The conversion
    goes first to the system of the SDSS 2.5 m telescope, with the quadratic
    relations in Table 6 of
    `Tonry et al. (2012) <https://doi.org/10.1088/0004-637X/750/2/99>`_, and
    then to the primed system, with the inverse of the
    `published primed to SDSS relations
    <https://classic.sdss.org/dr7/algorithms/jeg_photometric_eq_dr1.php#usno2SDSS>`_.
    No zero-point offsets are added. The errors are the catalog errors
    propagated through both steps, plus the published scatter of the first
    step in quadrature.

    A star missing any of g, r, i or z, or the error of one, has none of
    ``SG``, ``SR``, ``SI`` and ``SZ``; about 0.05% of stars at r 12-16 lack z.

    The magnitude limit is applied to the native Pan-STARRS1 magnitude when the
    catalog is queried, not to the converted one, so a returned star can be
    fainter than the limit in the converted band: by about 0.1 mag in ``SG``,
    and by under 0.02 mag for nearly all stars in ``SR``.
    """
    refcat2_colnames = {
        # There is no refcat2 ID number; a coordinate-based designation is
        # generated in _process_refcat2 and used as the ID.
        "RA_ICRS": "ra",
        "DE_ICRS": "dec",
    }

    if magnitude_limit is not None and magnitude_limit_passband is None:
        magnitude_limit_passband = "SR"

    aavso_passband_to_refcat_colnames = dict(
        SG="gmag",
        SR="rmag",
        SI="imag",
        SZ="zmag",
    )
    # Make sure the magnitude limit passband is one of the AAVSO standard passband names
    if magnitude_limit_passband:
        if magnitude_limit_passband not in aavso_passband_to_refcat_colnames:
            raise ValueError(
                "magnitude_limit_passband must be one of "
                f"{', '.join(aavso_passband_to_refcat_colnames.keys())}."
            )
        else:
            # If it is valid, then use the refcat2 column name for the passband
            magnitude_limit_passband = aavso_passband_to_refcat_colnames[
                magnitude_limit_passband
            ]

    # if not magnitude_limit:
    #     # If no magnitude limit is provided, then we will not filter the catalog
    #     # by magnitude.
    #     magnitude_limit_passband = None

    raw_catalog = CatalogData.from_vizier(
        field_center,
        "J/ApJ/867/105/refcat2",
        radius=radius,
        clip_by_frame=clip_by_frame,
        padding=padding,
        colname_map=refcat2_colnames,
        prepare_catalog=lambda raw: _refcat2_griz_to_sloan_primed(
            _process_refcat2(raw)
        ),
        magnitude_limit=magnitude_limit,
        magnitude_limit_passband=magnitude_limit_passband,
        # The default, with a digit allowed in the passband so that the
        # columns holding the native magnitudes, e.g. gp1mag, are found.
        mag_column_regex=r"^([a-zA-Z]+[0-9]?'?|[a-zA-Z]+'?-[a-zA-Z]+'?)_?mag$",
        backends=backends,
    )

    # Translate the passbands to AAVSO standard names.
    # No need to change B and V since those are already correct.
    # Do this *after* initialization so that the original passband names
    # are used for the tidy-ification operation. The g, r, i and z here are
    # the primed Sloan magnitudes; the native passbands, gp1 and the rest,
    # have no AAVSO name and keep their own.
    raw_catalog.passband_map = PassbandMap(
        name="refcat2",
        your_filter_names_to_aavso={
            "G": "GG",
            "BP": "GBP",
            "RP": "GRP",
            "g": "SG",
            "r": "SR",
            "i": "SI",
            "z": "SZ",
        },
    )
    raw_catalog._update_passbands()

    return raw_catalog
