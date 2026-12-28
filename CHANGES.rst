2.2.0 (unreleased)
-------------------

New Features
^^^^^^^^^^^^
+ Catalogs can come from a local Parquet store, VizieR mirrors, the AAVSO VSX
  API or ESA's APASS DR9; see ``stellarphot.catalog_backends``. A local store
  answers queries for its catalog, warning when it is shallower than the query.
  ``pyarrow`` is now a required dependency. ``VIZIER_SERVERS`` and
  ``VIZIER_TIMEOUT`` moved to ``stellarphot.catalog_backends``; the old names in
  ``stellarphot.core`` are deprecated read-only aliases. [#739]
+ In variable-aperture photometry, the ``gap`` and ``annulus_width`` now
  scale with each image's measured FWHM, just like the aperture radius. All
  three quantities are interpreted as multiples of the per-image FWHM. In
  variable-aperture mode the per-source FWHM fits reported in the
  ``fwhm_x``/``fwhm_y`` columns are now seeded with the FWHM measured from
  each image, and an image whose FWHM cannot be measured is skipped with a
  warning instead of producing NaN apertures and NaN photometry.
  Fixed-aperture photometry does not measure the image FWHM at all.
  [#654, #666]
+ Saved photometry settings files now carry a ``settings_version`` field;
  files without it are format ``1``. On load, format-1 settings with
  ``variable_aperture=True`` get their ``gap`` and ``annulus_width`` reset
  to the variable-aperture defaults (multiples of the measured FWHM, not
  pixels), with a warning (see issue ``#654``). A file written by a
  newer stellarphot raises ``NewerFormatError``. [#656]
+ ``transform_to_catalog()`` now reports how well each image's transform
  fit, in six new columns repeated down the image's rows like the
  coefficients themselves: ``a_error`` through ``z_error``, the uncertainty
  of each coefficient, and ``fit_redchi``, the summed squared residuals per
  degree of freedom -- in units of the supplied errors, or in mag² when no
  ``obs_error_column`` is given. [#677]
+ ``transform_apass_bands()`` and ``transform_refcat2_bands()`` now
  propagate the catalog's native magnitude errors into the transformed
  bands -- ``mag_error_R`` and ``mag_error_I``, plus ``mag_error_B`` and
  ``mag_error_V`` for refcat2 -- with each transform's published rms
  residual added in quadrature where one exists, so
  ``transform_to_catalog()`` weights by the combined errors for these bands
  too. The USNO'-to-SDSS DR7 step used by
  ``transform_apass_bands(apply_sdssdr7_transform=True)`` has no published
  residual, so the errors on that path are a floor. [#685]
+ ``transform_to_catalog()`` now reports how each image's fit was weighted,
  in three new columns beside ``fit_redchi``: ``fit_cat_error_missing_frac``,
  ``fit_max_weight_share`` and ``fit_excess_scatter``; see its docstring for
  what each means. [#694]
+ ``transform_to_catalog()`` also reports ``fit_sigma_floor_frac``, the
  fraction of each image's fitted stars whose quoted uncertainty sat at or
  below ``min_fit_sigma``, so the floor set their weight instead of their
  errors. It is NaN for an unweighted fit. [#697]
+ The comparison star viewer can draw comparison stars from ATLAS refcat2 as
  well as APASS DR9, and has on-screen controls for the catalog and the
  bright and dim magnitude limits (in SR); a Regenerate button reloads the
  markers with them. [#746, #751]
+ The comparison star viewer first asks whether to generate a source list
  from the catalogs or to use an existing one, shown view only, so that
  several nights can share star ids and comparison stars. The source list is
  no longer written when an image is chosen: the save bar writes it, or
  copies the existing list to the source list file, and asks before
  replacing a file that is already there. [#751]
+ ``transform_to_catalog()`` has a new ``calibrate_unmatched`` keyword. When
  ``True`` and no color term is being fit, an object with no catalog entry
  within ``match_radius``, such as a supernova, still gets a ``mag_cal``.
  [#753]
+ New function ``estimate_catalog_colors()`` estimates each star's
  catalog-system color, per night, from its mean flux in two bands, skipping
  stars below ``min_snr``; ``error_floor`` adds a floor to its error. Pass its
  ``color_est`` column to ``transform_to_catalog()`` as the new
  ``color_fallback_column`` to calibrate stars the catalog has no color for;
  the "Calibrate magnitudes" notebook does this. [#754]
+ New notebook ``tess-report-files.ipynb`` makes the seeing profile, the two
  field images, a copy of the plate-solved image and the notes (the text of
  the report email) for a TESS report, and lists which of the nine report
  files are still missing. [#797, #826, #833, #834]
+ The TIC info file now records the TOI number. [#836]
+ The notes form of the TESS report notebook now has help on each box and a
  dropdown for what was observed. [#837]
+ The notes form of the TESS report notebook now has a separate box for the
  observatory, filled in from the photometry. [#843]
+ The TESS report notebook now plots the light curves of the comparison stars
  you pick, detrended with airmass, and saves the plot for the report. [#838,
  #839]
+ The binned points of the transit plot and the comparison star light curves
  now have error bars. [#840]
+ The comparison-star viewer's field views now draw north and east arrows, the
  full view shows the star labels, the zoomed view can draw the target's
  aperture, and ``show_source_list()`` loads an image with an existing source
  list. [#797]
+ New function ``stellarphot.utils.north_up_east_left()`` turns an image and
  its WCS so that north is as close to up, and east to left, as quarter turns
  and a mirror flip allow. The TESS field images are made this way, through
  ``show_source_list(..., north_up=True)``. [#797]
+ The ``tess-report-files.ipynb`` notebook is in the JupyterLab launcher, as
  "TESS report files" in the "Stellarphot 3 - analysis and tools" section.
  [#798, #826]
+ "Calculate relative flux" now records each star's source list label in a
  ``marker name`` column and, when the TIC info file of a TESS target is
  chosen, writes the measurements table and aperture locations file for the
  TESS report. [#825]

Other Changes and Additions
^^^^^^^^^^^^^^^^^^^^^^^^^^^
+ The "Calibrate magnitudes" notebook now picks the photometry file with a
  file chooser instead of a file name typed into a cell. [#741]
+ The "Second exoplanet model fit" notebook now saves its light curve plot
  under the TESS report file name, in a ``TESS-report-files`` folder beside
  the relative flux file. [#824]
+ The "Calibrate magnitudes" notebook now sets ``calibrate_unmatched=True``,
  so a target the catalog does not hold, such as a supernova, is calibrated
  with its estimated color without editing the notebook. [#778]
+ A ``profile`` pixi environment (the default environment plus ``pyinstrument``,
  ``py-spy``, ``line_profiler`` and ``snakeviz``) is available for profiling
  photometry runs. [#733]
+ ``stellarphot.utils.magnitude_transforms`` now has a single calibration
  pipeline instead of two. ``calculate_transform_coefficients()`` and
  ``transform_magnitudes()``, which nothing in the package or the shipped
  notebooks called, have been removed, as have the ``transform_to_catalog()``
  helpers ``opts_to_str()`` and ``calc_residual()``. ``filter_transform()``
  and ``calibrated_from_instrumental()`` are unchanged. [#601]
+ ``transform_to_catalog()`` now fits with ``lmfit`` instead of
  ``scipy.optimize.curve_fit``. The old bounds arguments (``a_delta``,
  ``a_cen``, ``b_delta``, ``c_delta``, ``d_delta``, ``zero_point_range``)
  are replaced by ``vary``, naming the terms to fit -- all others are held
  at exactly zero -- and ``expected``, ranges that are checked after the
  fit and warned about rather than imposed on it. ``verbose`` is gone; the
  messages it printed are now ``AstropyUserWarning``\ s. [#601]
+ ``transform_to_catalog()`` now warns, and leaves that image's results
  unset, when the stars available cannot determine the terms being fit --
  either because there are too few of them, or because the terms come out
  too strongly correlated with each other for their individual values to
  mean anything. Previously such a fit reported success and its coefficients
  were applied to every star in the image. [#601]
+ The ``cat_filter`` and ``cat_color`` defaults of ``transform_to_catalog()``
  are now passband names (``"R"`` and ``("R", "I")``) rather than column
  names, so a call that omits them works instead of raising ``KeyError``.
  [#601]
+ The calibrated magnitude columns ``transform_to_catalog()`` adds are now
  named ``mag_cal`` and ``mag_cal_error``, instead of being built from the
  instrumental magnitude column name (``mag_inst_cal`` by default). The
  AAVSO writer accepts both. [#601]
+ ``transform_to_catalog()`` no longer raises when the groups of the table it
  is given contain rows in more than one passband. Rows outside the passband
  being fit keep any values they already have, so calling it once per
  passband with ``in_place=True`` now accumulates into a single table rather
  than each call overwriting the last. [#601]
+ ``lmfit`` moved from the ``exoplanet`` extra to a required dependency,
  since the magnitude transform now needs it, and ``scipy`` is now declared
  explicitly rather than relied on transitively. [#601]
+ Documentation improvements: fixed docstring default values, expanded
  variable-aperture photometry documentation with details on how aperture radii
  are computed, clarified astropy Longitude wrapping behavior in the Observatory
  class, and corrected type annotations and comments throughout the codebase. [#648]
+ The image viewers in the seeing-profile and comparison-star widgets now use
  the bqplot backend in astrowidgets (0.6 or later), and stellarphot no
  longer depends directly on ginga. In the comparison viewer, a plain click
  (instead of shift-click) now toggles whether a star is excluded, and APASS
  comparison stars are drawn as diamonds rather than triangles. The circle
  marking the target is now drawn as a true circle of the requested size
  rather than a marker. Scroll-to-zoom is always on in the new viewers; the
  bqplot backend provides no way to disable it. Because the new viewer stack
  requires it, stellarphot now requires Python 3.12 or later. [#584]
+ Removed ``stellarphot/utils/catalog_search.py``, an empty (0-byte) module
  with no references anywhere in the codebase. [#650]
+ Added a comment to the ``bottleneck`` dependency in ``pyproject.toml``
  explaining why it is listed even though nothing imports it directly:
  astropy's ``sigma_clip``, which the photometry code calls heavily, uses it
  opportunistically to speed up its internal numpy operations when present.
  [#650]
+ Extracted the in-frame containment check duplicated between
  ``CatalogData.from_vizier`` and ``stellarphot.utils.comparison_utils.in_field``
  into a single shared helper, ``stellarphot.core.coords_in_frame``. Both call
  sites now use the same inclusive (``>=``/``<=``) edge semantics that
  ``from_vizier`` already used; previously ``in_field`` used strict bounds, so
  a source landing exactly on the edge pixel of the frame now counts as
  in-field where it previously did not. This is a deliberate, minor behavior
  change. [#650]
+ ``write_aavso_extended`` now warns when ``mag_column`` looks instrumental/
  uncalibrated (e.g. its name starts with ``mag_inst``), since the writer
  always labels the file ``MTYPE=STD`` (calibrated magnitudes), which would
  then be wrong. ``single_image_photometry`` and the seeing-profile widget's
  ``load_fits`` now log which of the candidate exposure keywords they
  matched in the FITS header, instead of only logging on failure to find
  one. [#652]
+ Hardened the test suite (#607): added offline (mocked) coverage of
  ``mag_scale``/``crossmatch_APASS2VSX``, of the ``apass_dr9``,
  ``vsx_vizier`` and ``refcat2`` catalog fetchers and the
  ``clip_by_frame=True`` path (previously exercised only by ``remote_data``
  tests, invisible in normal CI), and of the GUI-to-settings-file value flow
  for the seeing-profile aperture radius widget; added explicit unit
  assertions to the settings JSON/table round-trip tests; and pinned the
  ``klims`` workaround for pytransit's ``RoadRunnerModel`` with a regression
  test at the maximum allowed planet radius. [#653]
+ ``ReviewSettings`` now displays warnings of the new
  ``stellarphot.settings.PhotometrySettingsWarning`` category, raised while
  loading the working-directory settings, in a dismissible banner above the
  settings instead of letting them disappear into the notebook log. Nothing
  emits the warning yet; the settings-format migration that will is being
  added in #656. [#663]
+ When the settings-format migration resets the variable-aperture geometry,
  ``ReviewSettings`` marks the aperture settings as having unsaved
  changes so they can actually be saved and displays a dismissable banner indicating that
  settings have been migrated to the new format. [#666]
+ ``stellarphot.transit_fitting`` now imports its transit-model classes
  lazily. [#666]
+ ``transform_to_catalog()`` no longer rescales the fit covariance by the
  reduced chi-square, so ``a_error``...``z_error`` and ``mag_cal_error``
  believe the errors the fit was weighted by -- as quoted, floored at
  ``min_fit_sigma``. For an image whose ``fit_redchi`` is above one they
  come out smaller than before, and ``fit_excess_scatter`` reports
  explicitly what the rescaling used to absorb silently. Unweighted fits
  still scale by the observed scatter, the only scale they have. [#690]
+ ``mag_cal_error`` from ``transform_to_catalog()`` now adds the image's
  ``fit_excess_scatter`` in quadrature, so it reflects the scatter actually
  observed about the transform rather than only the quoted errors. [#698]
+ ``stellarphot/notebooks/transform-to-appas-dr9.ipynb`` reports the quality of
  each image's fit -- a table of ``z``, ``z_error`` and ``fit_redchi`` per
  image, and error bars and a ``fit_redchi`` panel on the plot of ``z`` against
  time. It no longer passes ``cat_filter`` and ``cat_color``, which
  ``transform_to_catalog`` now works out for itself, and its unused imports
  have been dropped. [#677, #680]
+ ``TransitModelFit`` now follows the convention #690 adopted for
  ``transform_to_catalog``: a weighted fit's ``stderr`` values believe the
  quoted errors rather than being rescaled to a reduced chi-square of one,
  and the new ``fit_redchi`` and ``fit_excess_scatter`` attributes report
  the mismatch instead. The diagnostics both fits share live in the new
  ``stellarphot.utils.fit_diagnostics`` module. [#699]
+ ``transform_to_catalog()`` now fetches its catalog from a cone around the
  positions observed in the fitted passband, instead of a fixed degree around
  the first observed star, so a small field no longer pulls a degree-wide
  catalog. Pass the new ``search_radius`` to set the cone size instead; a
  derived cone wider than a degree warns. [#686]
+ ``compute_fwhm()`` now subtracts the sky from each source's cutout instead
  of from the whole image once per source. [#728]
+ ``fast_fwhm_from_image()`` now estimates the sky it subtracts before the
  FWHM fits from the median of a regular subsample of the pixels instead of
  every pixel. [#729]
+ In the seeing-profile notebook the aperture settings cannot be saved until
  a star is clicked, since the click sets ``fwhm_estimate``; a line beside the
  save button says so. The aperture box now starts in variable-aperture mode.
  The ``PhotometryApertures`` model default is unchanged. [#777]
+ The default ``gap`` for variable-aperture photometry is now 1.25 times the
  measured FWHM instead of 2.0, which puts the sky annulus closer to each
  star. Settings that already store a ``gap`` keep it; new settings, and
  format-1 files whose ``gap`` is reset on load, get 1.25. [#777]
+ stellarphot now requires photutils 3.1 or later (it was ``>=2.3,<3``). The
  columns in stellarphot's own tables and saved files keep their names. In
  the table that ``source_detection`` returns, the columns passed through
  from photutils follow its new names, and ``flux`` and ``mag`` are measured
  differently by photutils 3. [#638, #791]
+ stellarphot now requires astropy 7 or later (it was ``>=5``). photutils 3.1
  already requires astropy 7, so the versions that get installed do not
  change; the stated requirement now matches. [#791]
+ Source lists generated by the comparison-star viewer now list VSX stars
  after the comparison stars, not before them, so targets and comparison
  stars have consecutive star IDs starting at 1. [#806]
+ The plate-solved image in the TESS report folder is now a compressed
  ``.fits.fz`` file, which the image chooser can open. [#842]

Bug Fixes
^^^^^^^^^
+ The red (detrended) row of the transit plot is now detrended using only the
  out-of-transit points, as the TFOP SG1 guidelines ask, instead of repeating
  the green row. [#835]
+ The legend of the transit plot now names the trends that were removed in
  words, or says "no detrending", instead of showing a Python list. [#841]
+ ``CatalogData.from_vizier(..., clip_by_frame=True)`` now accepts a WCS
  instead of raising ``AttributeError``, and raises a clear ``ValueError``
  when the frame size is unknown. [#812]
+ ``seeing_plot()`` no longer raises a ``ValidationError`` when called without
  ``photometry_settings``; the fallback settings it builds now use the ``gap``
  and ``annulus_width`` fields, and the annulus radii are unchanged. [#667]
+ ``compute_fwhm()`` no longer replaces NaN pixels with zero before fitting. [#641]
+ The comparison-star viewer once again keeps VSX stars and comparison stars
  in separate groups in the source list when there are no imported targets
  and no catalog star at the target position; since 2.0.4 the two were
  interleaved by distance from the target. [#742]
+ In the comparison-star viewer the first star of an imported target list is
  now the target position, ahead of the resolved object name. IDs of VSX and
  comparison stars in a regenerated source list may change. [#743]
+ The comparison-star viewer's fallback target position is now the image
  center; x and y had been swapped. [#743]
+ The comparison-star viewer's 2.5 arcmin circle around the target now uses
  the image's own pixel scale; it had assumed 0.56 arcsec/pixel. The zoomed
  field view is now centered on the target, the full view on the image, and
  both keep the labels button in step with the labels. [#762, #797]
+ Star labels in the comparison-star viewer are redrawn when the stars are
  reloaded instead of keeping the old labels. [#746]
+ "Save variable info" in the comparison-star viewer no longer fails for a
  field with no known variables; it writes a file with no rows, and
  ``ComparisonViewer.variables`` is an empty table instead of raising a
  ``TypeError`` or ``ValueError``. [#793]
+ ``multi_image_photometry()`` now raises an informative ``RuntimeError`` when
  no image produced photometry, instead of failing with ``ValueError: no
  values provided to stack.`` [#670]
+ The "Calibrate magnitudes" notebook no longer aborts the whole run on a
  passband the catalog cannot calibrate, such as a raw instrument filter name
  that was never translated to its AAVSO name. It reports the band, skips it,
  and calibrates the rest. ``transform_to_catalog()`` raises the new
  ``UnsupportedPassbandError``, a ``ValueError`` subclass, for such a band.
  [#637]
+ ``TransitModelFit`` no longer passes ``klims`` to pytransit 2.9.2 or newer,
  where it is deprecated and no longer needed. [#716]
+ The three stellarphot sections of the JupyterLab launcher are now named
  ``Stellarphot 1 - setup``, ``Stellarphot 2 - photometry`` and
  ``Stellarphot 3 - analysis and tools``, so they appear in that order on
  JupyterLab 4.6, which sorts launcher sections alphabetically. [#632]
+ ``transform_to_catalog()`` no longer crashes with a ``UnitConversionError``
  when the observed error column carries a unit, as columns of the
  ``QTable``-based ``PhotometryData`` can. A unit convertible to magnitudes
  (e.g. mmag) is converted rather than dropped, so it can no longer enter
  the fit 1000x wrong; any other non-dimensionless unit still raises. [#696]
+ ``transform_to_catalog()`` now floors the uncertainty it weights each star
  by at ``min_fit_sigma``, a new keyword defaulting to 0.01 mag (pass 0 for
  no floor), so a single star claiming a tiny uncertainty can no longer hold
  most of a fit's weight. ``fit_redchi`` and ``fit_excess_scatter`` are
  measured against the errors as quoted; see the entry for ``#690`` above
  for what the reported uncertainties believe. [#694]
+ ``transform_to_catalog()`` reports the 1.0 arcsec match limit stars must
  meet to enter the fit, which is tighter than the limit for the columns
  derived from the match (the ``match_radius`` keyword since ``#707``).
  [#694]
+ ``transform_to_catalog()`` now drops the ``transform_weighting`` and
  ``transform_match_radius`` entries in ``meta`` for passbands the table has
  no rows in, so re-transforming a table one passband at a time and stacking
  the results no longer keeps stale entries from an earlier run, with a
  ``MergeConflictWarning``. [#711]
+ The comparison viewer's "Click closer to a star" message is now visible: it
  is shown in a status line under the image instead of being sent to a widget
  that was never displayed, and it is cleared by the next click that does hit
  a star. The circle marking the target no longer leaks into the aperture
  file generated by the viewer. [#584]
+ ``CatalogData(..., no_catalog_error=True)`` now fills in a NaN
  ``mag_error`` column even when ``colname_map`` is not provided (e.g. the
  input table already uses the standard column names); previously the flag
  was silently ignored in that case and a missing ``mag_error`` column
  still raised. [#649]
+ ``PanStarrs1ToJohnsonCousinsMixin.__call__`` now looks up the ``gp1`` and
  ``rp1`` passbands by name instead of assuming they are the first two
  columns of the input magnitudes, and raises a clear error if either band
  is missing from the transform's ``from_system``. [#649]
+ ``fast_fwhm_from_image`` no longer places its source-fitting window 0.5
  pixel off center (the block-reduced-image coordinates were converted back
  to original-image pixel coordinates with an off-by-0.5 formula), and it no
  longer mutates the caller's ``CCDData.mask`` in place when flagging pixels
  above ``max_adu``. [#651]
+ ``PhotometryWorkingDirSettings.save(..., update=True)`` no longer raises
  ``AttributeError`` when the existing full settings file is unreadable. In
  ``ReviewSettings``, collapsing every accordion section no longer raises
  ``TypeError``, and selecting a tab whose setting is not saved on disk now
  actually marks the tab as not saved. [#661]
+ Saving settings can no longer destroy existing ones: all settings files
  (including saved cameras, observatories, and passband maps) are written
  via an atomic temporary-file replace, unreadable or conflicting files
  are set aside as numbered ``.bak`` backups instead of being overwritten,
  and a partial save no longer resurrects stale values from a conflicting
  partial settings file. Encoding and OS errors while reading settings now
  raise ``SettingsFileReadError``, a ``ValueError`` subclass. [#662]
+ ``transform_to_catalog()`` now reports per-image fitting problems (no usable
  stars, underdetermined or failed fits, out-of-expected-range terms) as log
  messages instead of warnings, so running with warnings-as-errors no longer
  aborts the calibration; output columns are written after all images are
  processed. [#682]
+ ``transform_to_catalog()`` now applies one match-distance cut to everything
  it derives from the catalog match: ``mag_cat``, ``color_cat`` and
  ``mag_cal_error`` are NaN wherever ``mag_cal`` is, instead of reporting the
  nearest catalog star's values however far away it was. [#678]
+ ``transform_to_catalog()`` no longer requires a star to have a catalog
  color unless a color term (``"c"`` or ``"d"``) is actually being fit. [#681]
+ ``mag_cal_error`` from ``transform_to_catalog()`` now includes the
  uncertainty of the fitted transform, correlations included, instead of
  only the star's scaled measurement error, so it varies per star and is
  somewhat larger. When a fit leaves no usable covariance it is NaN, with
  a warning. Catalog magnitude uncertainty is still excluded -- see the
  docstring for why. [#674]
+ ``transform_to_catalog()`` now warns loudly when ``cat_filter`` explicitly
  names a band different from ``obs_filter`` instead of silently folding the
  color difference into the fit. Passband spellings are canonicalized
  (``"Rc"`` and ``"R"`` are one band), ``cat_filter``/``cat_color`` default
  from ``obs_filter``, and the fit is weighted by observed and catalog errors
  in quadrature where available, with the weighting recorded in ``.meta``. [#680]
+ ``PanStarrs1ToJohnsonCousinsMixin.__call__`` now returns a result whose
  shape matches its input: an ``(n, 6)`` input gives ``(n, 4)`` even when
  ``n`` is 1, where it previously came back as ``(4,)`` and broke
  ``transform_refcat2_bands()`` on a one-row table. Errors whose shape does
  not match the magnitudes now raise instead of being reshaped. [#685]
+ ``transform_to_catalog()`` has a new ``match_radius`` keyword, the distance
  within which a star is calibrated from its nearest catalog entry. The
  default is 2.0 arcsec, up from a fixed 1.5; the fit itself still uses only
  stars within 1.0 arcsec. [#707]
+ ``TransitModelFit`` now fits a ``baseline`` level and measures each trend
  covariate from its mean, so turning on a trend no longer shifts the level
  and inflates the transit depth. ``compare_detrend_options()`` has new
  ``at_limit``, ``large_uncertainty`` and ``implausible`` columns, and
  ``apply_best=True`` warns and applies nothing when the lowest-BIC fit is
  flagged. [#785]
+ In the comparison viewer a target that is also a VSX variable or a
  comparison-catalog star now gets one source-list row instead of two; the
  variable is saved to ``variables.csv`` with the target's ``star_id``. [#750]
+ A star whose width comes out more than 3 times the median width of the
  stars in the same image is now treated like one with a width under 1
  pixel, whichever ``fwhm_method`` is used: its ``fwhm_x``, ``fwhm_y``,
  ``width`` and ``aperture_net_cnts`` are NaN. Such widths, up to 3e5 pixels
  in ``profile`` mode for a faint star beside a bright one, used to be kept
  as measurements. [#784]
+ Photometry no longer stops with a ``ValueError`` from photutils when, in
  ``profile`` width mode, a saturated star leaves no unmasked pixels within
  its radial profile. That star's ``fwhm_x`` and ``fwhm_y`` are NaN and the
  other stars and images are measured as usual. [#776]
+ ``calc_aij_relative_flux()`` now computes ``relative_flux_error`` from the
  noise in ADU. It used the noise in electrons, so the error was too large,
  and ``relative_flux_snr`` too small, by the camera gain. Relative-flux
  files made before this fix carry the old values; rerun the relative flux
  step to correct them. [#783]
+ The TESS fitting notebooks (initial fit, second fit and EXOTIC) no longer
  stop with ``TypeError: ufunc 'isnan' not supported`` at the cell that
  checks for a missing BJD. The ``bjd`` column is a ``Time``, which
  ``np.isnan`` cannot take; the cell now checks its mask instead. [#789]
+ Saved settings files, including the photometry settings file, now get the
  permissions the umask allows, so they are normally readable by the owner's
  group. They used to be readable and writable by their owner alone,
  whatever the umask. A file saved by an earlier version is corrected the
  next time it is saved. [#790]
+ The RMS in the legend for the top (blue) row of the transit plot is now the
  scatter of the unbinned points drawn in that row, not of the binned data. A
  new ``row_spacing`` argument of ``plot_transit_lightcurve`` sets the vertical
  distance between the rows, so a shallow transit can be shown on a narrow
  range. [#796]
+ ``generate_aij_table`` now puts the observation times in a ``Label`` column
  instead of ``DATE_OBS``, so AstroImageJ can open a file written from the
  table. [#799]
+ ``generate_aij_table`` works again on photometry from the current
  stellarphot, and uses AstroImageJ's column names. [#814]
+ ``calc_aij_relative_flux`` warns about comparison stars it leaves out and
  marks the ones it used in a ``used_as_comparison`` column, which
  ``generate_aij_table`` now reads in place of a comparison table. [#814]
+ ``calc_aij_relative_flux`` and ``generate_aij_table`` no longer treat two
  images that have the same ``date-obs`` as one image. [#814]
+ The comparison-star viewer no longer puts variable or comparison stars within
  100 pixels of an image edge in a source list. The photometry could not
  measure them, which left gaps in the star numbers. [#802]
+ The comparison-star viewer now leaves out comparison candidates whose
  brightest pixel on the image is above 80% of the saved camera's
  ``max_data_value``, and says how many it left out. [#803]
+ The seeing profile's graphs are no longer pyplot figures, so with ipykernel
  7.4.0 the first star click no longer leaves the SNR graph blank, and a click
  draws them once, not twice. ``seeing_plot()`` takes a new ``figure`` argument.
  [#808]
+ The transit plot's legend now puts brackets only around the model parameters
  that were held fixed in the fit; before, a/R* and the depth were never
  bracketed and Tc always was. The inclination is added to the legend. [#809]
+ With photutils 3, photometry no longer shows a divide-by-zero
  ``RuntimeWarning`` when a star width is fit to a patch of sky with no star
  in it. The widths themselves are unchanged. [#820]
+ ``add_relative_flux_column`` no longer puts the ``bjd`` column off by up to
  about 17 minutes for a field that contains RA 0h, where averaging the RAs
  gave a point on the wrong side of the sky. Relative flux files for such a
  field stay wrong until the relative flux step is run again. [#819]
+ The y axis of the seeing profile is now labeled ``Sky-subtracted counts /
  peak``, which is what is drawn, instead of ``ADU``. [#819]

2.1.2 (2026-07-19)
-------------------

Other Changes and Additions
^^^^^^^^^^^^^^^^^^^^^^^^^^^
+ Removed the deprecated ``exo_fitting`` optional-dependency alias now that
  ``exoplanet`` has been the documented name for a full release cycle;
  nothing in the codebase, docs, or notebooks referenced the old name. [#636]
+ Fixed the PyPI homepage link (it pointed at ``stellarphot/stellarphot``
  instead of ``feder-observatory/stellarphot``) and added Documentation,
  Repository, Issues, and Changelog project URLs. [#636]
+ Bumped the minimum supported Python to 3.11 and aligned ``tool.black``'s
  target-version and ``tox.ini``'s envlist with it; CI already tested
  3.11-3.13, but black and tox still referenced 3.10. [#636]
+ Updated the stale project description and author metadata, and switched
  ``license`` to the PEP 639 SPDX string form instead of the legacy
  ``{ text = ... }`` table. [#636]
+ Added `pixi` support for developers who choose to clone this repo. [#639]
+ Updated the installation instructions in the README to reflect installation
  with `uv` and `pixi` as options. Also added badges to show what versions are
  currently available via PyPI and conda-forge. [#643]

2.1.1 (2026-07-14)
-------------------

Other Changes and Additions
^^^^^^^^^^^^^^^^^^^^^^^^^^^
+ ``refcat2`` IDs are now locally generated IAU-style coordinate designations
  (``REFCAT2SP JRRR.RRRRR±DD.DDDDD``, coordinates truncated to five decimal
  places) instead of Gaia DR2 source_ids fetched from CDS XMatch. The id
  format changes, and stars are no longer silently dropped when the Gaia
  crossmatch misses (nothing is dropped anymore). The XMatch service has no
  mirror — unlike the Vizier queries, which fall back across several servers
  — and an XMatch outage previously broke ``refcat2()`` entirely. This
  supersedes the XMatch row-index join fix from #586, since there is no
  XMatch query left to join back. [#628]
+ Coordinate-based designations now follow the IAU designation specification:
  coordinates are truncated instead of rounded, so a designation names the
  field that actually contains the star, and the RA no longer carries a
  leading ``+`` sign (the spec puts a sign only on the Dec). As a result,
  ``apass_dr9`` ids all change; ids are regenerated on every fetch, so
  nothing persisted is affected. [#628]

2.1.0 (2026-07-14)
-------------------

Other Changes and Additions
^^^^^^^^^^^^^^^^^^^^^^^^^^^
+ ``pip install stellarphot`` no longer installs the Jupyter/ipywidgets/
  ipyautoui GUI and notebook stack by default; install
  ``stellarphot[gui]`` for the notebooks, ``stellarphot[exoplanet]`` for
  exoplanet light-curve fitting, or ``stellarphot[all]`` for both. GUI and
  widget code has moved into a new ``stellarphot.gui`` subpackage (with
  back-compat shims that raise ``AstropyDeprecationWarning`` for the old
  import paths), and the core data structures can now be imported without
  pulling in the GUI stack at all. As part of this, ``stellarphot.io`` no
  longer re-exports the contents of its submodules: import directly from
  ``stellarphot.io.aavso``, ``stellarphot.io.aij``, or ``stellarphot.io.tess``.
  ``ui_generator`` is no longer importable from ``stellarphot.settings``; import
  it from ``stellarphot.settings.views``. [#566, #567, #569, #570, #571, #572]
+ The catalog-fetcher functions ``apass_dr9``, ``vsx_vizier`` and ``refcat2``
  have moved out of ``stellarphot.core`` into the new ``stellarphot.catalogs``
  module; ``stellarphot.core`` now holds the table data-structure classes only.
  They remain available as top-level names (``from stellarphot import
  apass_dr9``) and, for one or two releases, from ``stellarphot.core`` via a
  back-compat shim that raises an ``AstropyDeprecationWarning``. [#194]
+ The ``change_to_tmp_dir`` test fixture, previously duplicated in four test
  modules, is now defined once in the top-level ``conftest.py``. [#426]
+ The duplicated logging setup in ``single_image_photometry`` and
  ``multi_image_photometry`` has been factored into a shared helper. [#152]
+ The USNO u'g'r'i'z' to SDSS DR7 ugriz transform matrix has been verified
  entry-by-entry against its SDSS reference page, and tests now pin every
  coefficient of the transform. [#611]
+ Transit fitting has been rebuilt on `lmfit
  <https://lmfit.github.io/lmfit-py/>`_ (the forward model is still computed
  with pytransit). The model parameters are exposed as an ``lmfit.Parameters``
  at ``TransitModelFit.params``; ``fit()`` returns (and stores as
  ``fit_result``) an lmfit result with real per-parameter uncertainties and a
  correctly-counted BIC; and the new ``compare_detrend_options()`` compares
  the BIC of every combination of detrending parameters without corrupting
  the fit state. ``VariableArgsFitter`` and the ``model``, ``BIC`` and
  ``n_fit_parameters`` attributes are gone, ``setup_model()`` is now
  keyword-only, the no-op ``eccentricity`` parameter has been removed (the
  orbit has always been circular, and the guards added for it in [#614] are
  no longer needed), the default inclination bounds are now (50, 90) degrees,
  ``a`` is bounded below by 1, and the airmass/width/spp trend parameters
  now default to not varying in fits. The RoadRunner model is built with a
  widened radius-ratio table (``klims=(0.005, 0.6)``) so that a fitted ``rp``
  at its upper bound of 0.5 stays strictly inside the table, avoiding an
  out-of-bounds read in pytransit's native evaluator that crashed the fit on
  Windows and some macOS builds. [#625]

Bug Fixes
^^^^^^^^^
+ The photometry logging no longer clears the root logger's handlers or removes
  handlers it did not add. Stellarphot now tags its own handlers, removes only
  those, and disables propagation so its messages are not duplicated by the
  root logger. [#153]
+ The comparison-star viewer now applies its dim magnitude limit to the VSX
  variable-star lookup, so variables fainter than the limit are no longer
  marked. [#43]
+ Fixed ``TypeError`` in ``multi_image_photometry`` when exactly one source was
  missing from at least one image and ``reject_unmatched`` was enabled. [#474]
+ ``CatalogData.from_vizier`` now retries the query against a VizieR mirror
  when a server returns an empty result (as happens when a server is up but
  its database is unreachable), and raises an informative ``RuntimeError``
  instead of an ``IndexError`` if every server comes back empty. [#585]
+ ``PhotometryData.add_bjd_col`` no longer sets the BJD to NaN for the whole
  table when a single row is missing an RA or Dec value. The BJD is now
  computed for every row that has coordinates and only the rows without
  coordinates are masked in the resulting time column. A warning is issued
  when rows are skipped. [#622]
+ ``comparison_utils.in_field`` no longer swaps the x/y image bounds, which
  excluded valid comparison-star candidates near the long edge of non-square
  images (and could include off-frame stars). [#612]
+ The v1 to v2 photometry migration now writes ``NaN`` and emits a warning for
  observations whose passband has no matching ``mag_inst_<band>`` column,
  instead of silently writing ``mag_inst = 0``. [#613]
+ ``TransitModelFit.fit`` now raises an error if the ``eccentricity`` parameter
  has been un-fixed, and warns if a fixed nonzero value is set, instead of
  silently ignoring the parameter. [#614] The parameter has since been removed
  entirely as part of the lmfit rewrite. [#625]
+ ``TransitModelFit.setup_model`` no longer sets the orbital radius to
  infinity when called with the default ``duration`` of zero (the estimate is
  skipped unless a positive duration is given, and likewise for the planet
  radius when ``depth`` is zero), and a duration at least as long as the
  period now raises a clear ``ValueError``. [#625]
+ Comparing the BIC of detrending options no longer requires destructively
  refitting the model in a notebook loop; ``compare_detrend_options()`` runs
  each candidate fit on a copy of the parameters. [#625]
+ ``generate_aij_table`` no longer classifies a star as a comparison star based
  on an arbitrarily distant sky match; a match within a couple of arcseconds is
  now required. [#615]
+ ``TOI.transit_time_for_observation`` now returns the transit nearest the
  observation when the observation is before the tabulated epoch; previously
  the result could be off by up to a full period. [#616]
+ Fixed an operator-precedence bug in ``transform_to_catalog`` that disabled
  the cross-match distance cut, letting badly matched stars bias the fitted
  transform coefficients. [#617]
+ ``calc_aij_relative_flux`` now raises an error when none of the comparison
  stars match the photometry data, or when one or more times have no valid
  comparison stars, instead of silently returning relative fluxes equal to
  the raw net counts. [#618]
+ ``add_relative_flux_column`` no longer raises a ``NameError`` when the input
  photometry data already contains a ``bjd`` column. [#618]
+ The relative flux error of a comparison star is now computed against the
  same ensemble as its relative flux, with the star itself excluded from
  both the comparison counts and the comparison error, making the reported
  error and SNR consistent with the flux. Previously the error used the
  full ensemble including the star itself. [#618]
+ The per-image comparison-star consistency check in
  ``calc_aij_relative_flux`` now counts the comparison stars present in
  each image instead of counting nonzero fluxes, so a comparison star with
  exactly zero net counts (a legitimate measured value) no longer triggers
  a misleading "Different number of stars in comparison sets" error, and a
  star with zero counts now gets a finite relative flux error. [#618]
+ Saturated pixels (those above the camera's maximum data value) no longer
  silently poison the aperture sums in ``single_image_photometry``. They are
  now masked in the photometry, and sources with saturated pixels in their
  aperture are flagged in a new boolean ``saturated`` column and have their
  ``aperture_net_cnts`` set to NaN. [#591]
+ A source whose centroid cannot be computed when ``use_coordinates="sky"``
  (for example, because the source is completely saturated) no longer crashes
  ``single_image_photometry`` -- and with it an entire multi-image run -- with
  a ``ValueError``. The source now falls back to its WCS-derived position,
  like sources whose centroid shifts by more than ``shift_tolerance``. [#592]
+ With ``reject_background_outliers=False``, the reported ``sky_per_pix_med``
  and ``sky_per_pix_std`` are now computed from the pixels in the annulus
  instead of from the rectangular bounding box of the annulus, which included
  the core of the star and the corners outside the annulus. [#602]
+ ``SourceListData.drop_x_y`` now writes the NaN placeholder ``xcenter`` and
  ``ycenter`` columns with the documented ``pix`` unit instead of ``deg``,
  which had been copied from ``drop_ra_dec``. [#598]
+ ``calc_vmag`` now checks that the variable star itself has a match within
  1 arcsecond in the photometry data, warning and returning ``NaN`` when it
  does not. Previously the magnitude of the nearest unrelated star was
  silently reported as the variable's when the target was absent from the
  data. [#599]
+ ``TOI.from_tic_id`` now retrieves the information for a single TIC ID,
  including its coordinates, from ExoFOP's single-target endpoint instead of
  downloading the entire multi-megabyte TOI table (and querying MAST for the
  coordinates), which frequently timed out on CI. The parsing of the ExoFOP
  response is now covered by offline tests using a captured server response,
  and the remote-data TESS tests treat server outages and timeouts as expected
  failures instead of errors. [#623]

2.0.4 (2026-06-04)
-------------------

New Features
^^^^^^^^^^^^
+ Added AAVSO Extended File Format export for ensemble photometry:
  ``PhotometryData.write_aavso_extended`` (backed by a new
  ``stellarphot.io.write_aavso_extended``) writes a target/check-star pair
  as an AAVSO Extended File Format CSV ready for upload to WebObs, validated
  against a new ``AAVSOSubmissionHeader`` pydantic model. [#560]

Bug Fixes
^^^^^^^^^
+ Fixed TESS-target comparison-star handling: the target coordinates are no
  longer reset to the center of the frame when a name cannot be resolved,
  and the input TESS source-list order (which is not guaranteed to be
  sorted by distance from the target) is now preserved instead of being
  overwritten by a distance sort. [#562]

2.0.3 (2025-11-21)
-------------------

Bug Fixes
^^^^^^^^^
+ ``calc_aij_relative_flux`` now also excludes comparison stars that are
  missing from one or more images (previously only stars flagged bad or
  containing NaNs were excluded), so the same comparison set is used
  consistently across every image. [#549]

2.0.2 (2025-10-22)
-------------------

Bug Fixes
^^^^^^^^^
+ Updated the Gaia DR2 CDS XMatch catalog identifier used by ``refcat2``
  (``gaia_dr2_j2015p5`` to ``vizier:gaia_dr2_j2015p5``) after CDS changed the
  identifier, which had been causing the crossmatch to fail. [#545]

2.0.1 (2025-09-12)
-------------------

Other Changes and Additions
^^^^^^^^^^^^^^^^^^^^^^^^^^^
+ Pinned ``astrowidgets`` to below 0.4.0; the astrowidgets 0.4 API is not yet
  supported. [#543]

2.0.0 (2025-06-23)
-------------------

New Features
^^^^^^^^^^^^
+ Development of new data classes for handling source list, photometry, and catalog data which include data format validation. [#125]
+ Aperture photometry streamlined into ``single_image_photometry`` and ``multi_image_photometry`` functions that use the new data classes. [#141]
+ ``multi_image_photometry`` now is a wrapper for single_image_photometry instead of a completely separate function.
+ Photometry related notebooks updated to use new data classes and new functions. [#151]
+ Logging has been implemented for photometry, so all the output can now be logged to a file. [#150]
+ Add class to hold the file locations needed for the photometry notebook. [#168]

Other Changes and Additions
^^^^^^^^^^^^^^^^^^^^^^^^^^^
+ Major reorganizaiton of code including moving functions to new modules. [#130, #133]
+ Now requires Python 3.10 or later. [#147]
+ Use pydantic for aperture settings. [#154]
+ Stomped bug in handling of ``NaN``s in ``single_image_photometry``. [#157]

Bug Fixes
^^^^^^^^^
+ Fixed dependence on non-release version of astrowidgets for overwrite capability on output images. [#108]
+ Fixed computation of FWHM when fitting to data that includes NaNs. [#164]

1.4.15 (2024-08-16)
-------------------

Other Changes and Additions
^^^^^^^^^^^^^^^^^^^^^^^^^^^
+ Increase minimum angular separation between comparison stars and variable stars.

1.4.14 (2024-03-27)
-------------------

Other Changes and Additions
^^^^^^^^^^^^^^^^^^^^^^^^^^^
+ Use ccd data unit instead of adu.

1.4.13 (2024-02-14)
------------------

Other Changes and Additions
^^^^^^^^^^^^^^^^^^^^^^^^^^^
+ Allow exposure keyword in FITS header to be set.

1.4.12 (2024-02-12)
------------------

Other Changes and Additions
^^^^^^^^^^^^^^^^^^^^^^^^^^^
+ Astropy 6 compatibility.

1.4.11 (2023-11-29)
------------------

Other Changes and Additions
^^^^^^^^^^^^^^^^^^^^^^^^^^^
+ Fix minor errors notebook 06 and 07.

1.4.10 (2023-11-17)
------------------

Other Changes and Additions
^^^^^^^^^^^^^^^^^^^^^^^^^^^
+ Make it easier to exclude data form transit analysis.

1.4.9 (2023-11-08)
------------------

Other Changes and Additions
^^^^^^^^^^^^^^^^^^^^^^^^^^^

+ Add more file chooser dialogs and other simplifications.

1.4.8 (2023-10-27)
------------------

Other Changes and Additions
^^^^^^^^^^^^^^^^^^^^^^^^^^^

+ Use `astropy.timeseries.LombScargle` instead of `gatspy` for periodogram.

1.4.7 (2023-10-20)
------------------

Other Changes and Additions
^^^^^^^^^^^^^^^^^^^^^^^^^^^

+ Add option to display predetermined label names in `ComparisonViewer.show_labels`.

1.4.6 (2023-09-29)
------------------

Bug Fixes
^^^^^^^^^

+ Fix field length in AAVSO writer. [#172]
+ Fix issue in ``TessTargetFile`` on Windows. [#171]

Other Changes and Additions
^^^^^^^^^^^^^^^^^^^^^^^^^^^

+ Add a number to the name of the photometry transform notebook. [#173]

1.4.5 (2023-09-27)
------------------

Bug Fixes
^^^^^^^^^

+ Re-update imports in ``transform_pared_back.ipynb``.

1.4.4 (2023-09-27)
------------------

Bug Fixes
^^^^^^^^^

+ Update imports in ``transform_pared_back.ipynb``.

1.4.3 (2023-09-27)
------------------

Bug Fixes
^^^^^^^^^

+ Do not use ``Quantity`` in boolean comparisons. [#170]


1.4.2 (2023-08-14)
------------------

Other Changes and Additions
^^^^^^^^^^^^^^^^^^^^^^^^^^^

+ Do release from proper branch.

1.4.1 (2023-08-14)
------------------

Other Changes and Additions
^^^^^^^^^^^^^^^^^^^^^^^^^^^

+ Include AAVSO file format description. [#155]

Bug Fixes
^^^^^^^^^

1.4.0 (2023-08-03)
------------------

New Features
^^^^^^^^^^^^
+ Add class for writing AAVSO files. [#146]

1.3.9 (2023-06-16)
------------------

New Features
^^^^^^^^^^^^

Other Changes and Additions
^^^^^^^^^^^^^^^^^^^^^^^^^^^
+ Old and redundant notebooks have been purged and bad references to `glowing-waffles` instead of `stellarphot` [#94]
+ Most functions are now linked to the documentation. [#90]
+ Many functions and classes that had missing documentation have now had docstrings added. [#100]

Bug Fixes
^^^^^^^^^

+ Runs without errors on release version of astrowidgets (0.3.0) [#93]
+ Runs without errors on current numpy (1.24.3) and astropy (5.3). [#92]


1.1.2 (2022-10-18)
------------------

New Features
^^^^^^^^^^^^

Other Changes and Additions
^^^^^^^^^^^^^^^^^^^^^^^^^^^

Bug Fixes
^^^^^^^^^
+ Simplify comparison notebook.


1.1.1 (2022-10-18)
------------------

New Features
^^^^^^^^^^^^


Other Changes and Additions
^^^^^^^^^^^^^^^^^^^^^^^^^^^

Bug Fixes
^^^^^^^^^

+ Include photometry notebooks in wheel.

1.1.0 (2022-10-18)
------------------

New Features
^^^^^^^^^^^^

+ Add two photometry notebooks and refactor underlying functions. [#73]

Other Changes and Additions
^^^^^^^^^^^^^^^^^^^^^^^^^^^

Bug Fixes
^^^^^^^^^

1.0.4 (2022-10-13)
------------------

New Features
^^^^^^^^^^^^

Other Changes and Additions
^^^^^^^^^^^^^^^^^^^^^^^^^^^

Bug Fixes
^^^^^^^^^

+ Ignore ``NaN``s in the calculation of AAVSO magnitudes. [#72]

1.0.3 (2022-10-08)
------------------

New Features
^^^^^^^^^^^^

+ Add equality method for AstroImageJ aperture objects. [#71]

Other Changes and Additions
^^^^^^^^^^^^^^^^^^^^^^^^^^^

Bug Fixes
^^^^^^^^^

+ Fix error in generation of AstroImageJ data tables and aperture files. [#71]
+ Allow TIC ID numbers to have 9 or 10 digits. [#71]


1.0.2 (2022-06-01)
------------------

New Features
^^^^^^^^^^^^

Other Changes and Additions
^^^^^^^^^^^^^^^^^^^^^^^^^^^

Bug Fixes
^^^^^^^^^

+ Pin astropy version until changes to modeling can be incorporated. [#69]

1.0.1 (2022-06-01)
------------------

New Features
^^^^^^^^^^^^

+ GUI for making EXOTIC settings. [#59]

Bug Fixes
^^^^^^^^^

+ Handle the case when no VSX variables are present in the field. [#62]

+ Exclude comparison stars from relative flux calculation if counts are ``NaN``. [#57]

+ Fix handling of comparison stars near the edge of the field of view. [#55]
