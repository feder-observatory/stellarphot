import numpy as np
import pytest
from astropy import units as u
from astropy.io import ascii as ap_ascii
from astropy.table import Column, MaskedColumn
from astropy.time import Time
from astropy.utils.data import get_pkg_data_filename
from astropy.utils.exceptions import AstropyUserWarning

from stellarphot import PhotometryData
from stellarphot.io.aavso import (
    FIELD_LIMITS,
    write_aavso_extended,
)
from stellarphot.settings.aavso_submission import AAVSOSubmissionHeader

# ---- fixtures ---------------------------------------------------------------


@pytest.fixture
def header():
    return AAVSOSubmissionHeader(
        type="EXTENDED",
        obscode="ABC",
        software="stellarphot test",
        delim=",",
        date_format="JD",
    )


@pytest.fixture
def phot_table():
    """The test photometry fixture.

    The fixture has 8 stars, two files, passband ``SR`` (a valid AAVSO filter).

    The shared data file only has ``mag_inst`` (part of the PhotometryData
    schema), but the writer should be fed calibrated magnitudes, and an
    instrumental-looking ``mag_column`` trips the MTYPE=STD guard warning --
    which, under the project's ``filterwarnings = error`` config, would fail
    every test in this module. Add a calibrated-named copy for the writer
    tests to use; the values themselves don't matter to the writer.
    """
    data_file = get_pkg_data_filename(
        "data/test_photometry_data.ecsv", package="stellarphot.tests"
    )
    data = PhotometryData.read(data_file)
    data["mag_cal"] = data["mag_inst"]
    return data


@pytest.fixture
def writer_kwargs(header):
    """Default kwargs for write_aavso_extended built against ``phot_table``.

    Star 1 is the target, star 6 is the check star.
    """
    return dict(
        header=header,
        target_star_id=1,
        target_name="V0533 Her",
        check_star_id=6,
        check_name="check1",
        chart="X12345",
        mag_column="mag_cal",
        mag_error_column="mag_error",
    )


# ---- Step 2: skeleton + header --------------------------------------------


class TestHeaderAndFileFormat:
    def test_rejects_unknown_extensions(self, tmp_path, phot_table, writer_kwargs):
        bad = tmp_path / "bad.foo"
        with pytest.raises(ValueError, match="must have one of"):
            write_aavso_extended(phot_table, bad, **writer_kwargs)

    @pytest.mark.parametrize("ext", [".txt", ".csv", ".tsv"])
    def test_accepts_allowed_extensions(self, tmp_path, phot_table, writer_kwargs, ext):
        out = tmp_path / f"sub{ext}"
        write_aavso_extended(phot_table, out, **writer_kwargs)
        assert out.exists()

    def test_first_six_lines_are_header(self, tmp_path, phot_table, writer_kwargs):
        out = tmp_path / "sub.csv"
        write_aavso_extended(phot_table, out, **writer_kwargs)
        lines = out.read_text().splitlines()
        assert len(lines) >= 6
        for line in lines[:6]:
            assert line.startswith("#")
        # Hardcoded OBSTYPE
        assert lines[5] == "#OBSTYPE=CCD"

    def test_column_header_row_follows_parameter_header(
        self, tmp_path, phot_table, writer_kwargs, header
    ):
        out = tmp_path / "sub.csv"
        write_aavso_extended(phot_table, out, **writer_kwargs)
        lines = out.read_text().splitlines()
        assert lines[6] == "#" + header.data_delimiter.join(FIELD_LIMITS)

    def test_data_uses_configured_delimiter(self, tmp_path, phot_table, writer_kwargs):
        # Default delim=","
        out = tmp_path / "sub.csv"
        write_aavso_extended(phot_table, out, **writer_kwargs)
        lines = out.read_text().splitlines()
        # First data row (line 7, after 6 parameter lines + column header) has
        # 14 commas (15 fields).
        assert lines[7].count(",") == len(FIELD_LIMITS) - 1

    def test_line_endings_are_uniform(self, tmp_path, phot_table, writer_kwargs):
        # The writer uses native line endings (LF on Unix, CRLF on Windows),
        # but they must be uniform across the whole file. The earlier bug
        # mixed LF (from our explicit f.write(line + "\n")) with CRLF (from
        # astropy's ascii writer on Windows), and the double text-mode
        # translation produced "\r\r\n" — splitlines() then saw spurious
        # empty rows.
        out = tmp_path / "sub.csv"
        write_aavso_extended(phot_table, out, **writer_kwargs)
        raw = out.read_bytes()
        assert b"\r\r" not in raw
        n_cr = raw.count(b"\r")
        n_lf = raw.count(b"\n")
        # Either LF-only or every CR pairs with an LF (uniform CRLF).
        assert n_cr == 0 or n_cr == n_lf

    def test_delim_comma_writes_comma_in_header_but_separates_with_commas(
        self, tmp_path, phot_table, writer_kwargs
    ):
        writer_kwargs["header"] = AAVSOSubmissionHeader(
            type="EXTENDED",
            obscode="ABC",
            software="stellarphot test",
            delim="comma",
            date_format="JD",
        )
        out = tmp_path / "sub.csv"
        write_aavso_extended(phot_table, out, **writer_kwargs)
        lines = out.read_text().splitlines()
        assert lines[3] == "#DELIM=comma"
        # Data row still uses literal commas as separators
        assert lines[7].count(",") == len(FIELD_LIMITS) - 1

    def test_delim_tab_writes_tab_in_data(self, tmp_path, phot_table, writer_kwargs):
        writer_kwargs["header"] = AAVSOSubmissionHeader(
            type="EXTENDED",
            obscode="ABC",
            software="stellarphot test",
            delim="tab",
            date_format="JD",
        )
        out = tmp_path / "sub.tsv"
        write_aavso_extended(phot_table, out, **writer_kwargs)
        lines = out.read_text().splitlines()
        assert lines[3] == "#DELIM=tab"
        assert lines[7].count("\t") == len(FIELD_LIMITS) - 1

    @pytest.mark.parametrize("date_format", ["HJD", "EXCEL"])
    def test_non_jd_date_format_raises(
        self, tmp_path, phot_table, writer_kwargs, date_format
    ):
        writer_kwargs["header"] = AAVSOSubmissionHeader(
            type="EXTENDED",
            obscode="ABC",
            software="stellarphot test",
            delim=",",
            date_format=date_format,
        )
        out = tmp_path / "sub.csv"
        with pytest.raises(NotImplementedError, match="JD"):
            write_aavso_extended(phot_table, out, **writer_kwargs)

    def test_header_must_be_submission_header_instance(
        self, tmp_path, phot_table, writer_kwargs
    ):
        writer_kwargs["header"] = {"obscode": "ABC", "delim": ","}
        out = tmp_path / "sub.csv"
        with pytest.raises(TypeError, match="header"):
            write_aavso_extended(phot_table, out, **writer_kwargs)


# ---- Step 3: target-star row construction ----------------------------------


def _read_data_rows(path):
    """Read the file and return the data rows as an astropy Table."""
    return ap_ascii.read(
        str(path),
        format="no_header",
        delimiter=",",
        comment="#",
        names=list(FIELD_LIMITS),
    )


class TestTargetRows:
    def test_one_row_per_target_observation(self, tmp_path, phot_table, writer_kwargs):
        out = tmp_path / "sub.csv"
        write_aavso_extended(phot_table, out, **writer_kwargs)
        rows = _read_data_rows(out)
        expected = (phot_table["star_id"] == writer_kwargs["target_star_id"]).sum()
        assert len(rows) == expected

    def test_starid_is_target_name(self, tmp_path, phot_table, writer_kwargs):
        out = tmp_path / "sub.csv"
        write_aavso_extended(phot_table, out, **writer_kwargs)
        rows = _read_data_rows(out)
        assert set(rows["STARID"]) == {writer_kwargs["target_name"]}

    def test_cname_and_cmag_are_ensemble_constants(
        self, tmp_path, phot_table, writer_kwargs
    ):
        out = tmp_path / "sub.csv"
        write_aavso_extended(phot_table, out, **writer_kwargs)
        rows = _read_data_rows(out)
        assert set(rows["CNAME"]) == {"ENSEMBLE"}
        assert set(rows["CMAG"]) == {"na"}

    def test_chart_and_mtype(self, tmp_path, phot_table, writer_kwargs):
        out = tmp_path / "sub.csv"
        write_aavso_extended(phot_table, out, **writer_kwargs)
        rows = _read_data_rows(out)
        assert set(rows["CHART"]) == {writer_kwargs["chart"]}
        assert set(rows["MTYPE"]) == {"STD"}

    def test_date_is_jd_at_mid_exposure(self, tmp_path, phot_table, writer_kwargs):
        out = tmp_path / "sub.csv"
        write_aavso_extended(phot_table, out, **writer_kwargs)
        rows = _read_data_rows(out)

        target_rows = phot_table[
            phot_table["star_id"] == writer_kwargs["target_star_id"]
        ]
        for written_jd, src in zip(rows["DATE"], target_rows, strict=True):
            expected = (Time(src["date-obs"]) + src["exposure"] / 2).jd
            assert abs(float(written_jd) - expected) < 1e-5

    def test_magnitude_and_magerr_columns_used(
        self, tmp_path, phot_table, writer_kwargs
    ):
        out = tmp_path / "sub.csv"
        write_aavso_extended(phot_table, out, **writer_kwargs)
        rows = _read_data_rows(out)

        target_rows = phot_table[
            phot_table["star_id"] == writer_kwargs["target_star_id"]
        ]
        for mag_str, err_str, src in zip(
            rows["MAGNITUDE"], rows["MAGERR"], target_rows, strict=True
        ):
            assert abs(float(mag_str) - float(src["mag_cal"])) < 1e-4
            # mag_error in the fixture carries 1/adu units; .value strips them.
            assert abs(float(err_str) - float(src["mag_error"].value)) < 1e-3

    def test_filter_is_row_passband(self, tmp_path, phot_table, writer_kwargs):
        out = tmp_path / "sub.csv"
        write_aavso_extended(phot_table, out, **writer_kwargs)
        rows = _read_data_rows(out)
        # All rows in fixture are SR
        assert set(rows["FILTER"]) == {"SR"}

    def test_invalid_filter_raises(self, tmp_path, phot_table, writer_kwargs):
        bad = phot_table.copy()
        # "XX" is not in AAVSOFilters; same width as the existing column so the
        # assignment does not need a dtype change.
        bad["passband"][:] = "XX"
        out = tmp_path / "sub.csv"
        with pytest.raises(ValueError, match="not a valid AAVSO filter"):
            write_aavso_extended(bad, out, **writer_kwargs)

    @pytest.mark.parametrize("trans,expected", [(False, "NO"), (True, "YES")])
    def test_trans_reflects_kwarg(
        self, tmp_path, phot_table, writer_kwargs, trans, expected
    ):
        writer_kwargs["trans"] = trans
        out = tmp_path / "sub.csv"
        write_aavso_extended(phot_table, out, **writer_kwargs)
        rows = _read_data_rows(out)
        assert set(rows["TRANS"]) == {expected}

    def test_group_default_is_na(self, tmp_path, phot_table, writer_kwargs):
        out = tmp_path / "sub.csv"
        write_aavso_extended(phot_table, out, **writer_kwargs)
        rows = _read_data_rows(out)
        assert set(rows["GROUP"]) == {"na"}

    def test_group_integer(self, tmp_path, phot_table, writer_kwargs):
        writer_kwargs["group"] = 7
        out = tmp_path / "sub.csv"
        write_aavso_extended(phot_table, out, **writer_kwargs)
        rows = _read_data_rows(out)
        assert set(rows["GROUP"]) == {7}

    def test_airmass_truncates(self, tmp_path, phot_table, writer_kwargs):
        # Format is {f:.4f}; 1234.56789 → "1234.5679" (9 chars). The AIRMASS
        # limit is 7 chars, so the writer must truncate to "1234.56".
        long_data = phot_table.copy()
        long_data["airmass"] = 1234.56789
        out = tmp_path / "sub.csv"
        write_aavso_extended(long_data, out, **writer_kwargs)
        text = out.read_text()
        assert "1234.5679" not in text
        assert "1234.56" in text

    def test_field_too_long_raises(self, tmp_path, phot_table, writer_kwargs):
        writer_kwargs["target_name"] = "x" * 31  # exceeds STARID limit of 30
        out = tmp_path / "sub.csv"
        with pytest.raises(ValueError, match="STARID"):
            write_aavso_extended(phot_table, out, **writer_kwargs)

    @pytest.mark.parametrize(
        "field,value,column",
        [
            ("check_name", "x" * 21, "KNAME"),  # KNAME limit 20
            ("chart", "x" * 21, "CHART"),  # CHART limit 20
            ("group", 123456, "GROUP"),  # GROUP limit 5
        ],
    )
    def test_field_too_long_raises_other_fields(
        self, tmp_path, phot_table, writer_kwargs, field, value, column
    ):
        writer_kwargs[field] = value
        out = tmp_path / "sub.csv"
        with pytest.raises(ValueError, match=column):
            write_aavso_extended(phot_table, out, **writer_kwargs)


# ---- Step 4: check-star pairing -------------------------------------------


class TestCheckStarPairing:
    def test_kmag_comes_from_check_star_row(self, tmp_path, phot_table, writer_kwargs):
        out = tmp_path / "sub.csv"
        write_aavso_extended(phot_table, out, **writer_kwargs)
        rows = _read_data_rows(out)

        # Build lookup of (date-obs, passband) -> check mag, matching the
        # writer's join key. Using (file, passband) would silently pass even
        # if the writer regressed for fixtures with reused filenames.
        check_rows = phot_table[phot_table["star_id"] == writer_kwargs["check_star_id"]]
        check_lookup = {
            (str(r["date-obs"]), r["passband"]): float(r["mag_cal"]) for r in check_rows
        }

        target_rows = phot_table[
            phot_table["star_id"] == writer_kwargs["target_star_id"]
        ]
        for written_kmag, src in zip(rows["KMAG"], target_rows, strict=True):
            expected = check_lookup[(str(src["date-obs"]), src["passband"])]
            assert abs(float(written_kmag) - expected) < 1e-4

    def test_kname_is_check_name_kwarg(self, tmp_path, phot_table, writer_kwargs):
        out = tmp_path / "sub.csv"
        write_aavso_extended(phot_table, out, **writer_kwargs)
        rows = _read_data_rows(out)
        assert set(rows["KNAME"]) == {writer_kwargs["check_name"]}

    def test_missing_check_row_raises(self, tmp_path, phot_table, writer_kwargs):
        # Drop one of the check-star observations to break pairing.
        check_id = writer_kwargs["check_star_id"]
        mask_check = phot_table["star_id"] == check_id
        bad = phot_table[
            ~mask_check | (np.arange(len(phot_table)) != np.where(mask_check)[0][0])
        ]
        # Sanity: target still has 2 observations, but check star is now
        # missing one (date-obs, passband) pair.
        out = tmp_path / "sub.csv"
        with pytest.raises(ValueError, match="No check-star row"):
            write_aavso_extended(bad, out, drop_missing_check=False, **writer_kwargs)

    def test_drop_missing_check_is_default_and_keeps_matched_rows(
        self, tmp_path, phot_table, writer_kwargs
    ):
        # Same setup as test_missing_check_row_raises, but rely on the default
        # drop_missing_check=True: the unmatched target row is dropped silently
        # and the remaining matched row is written.
        check_id = writer_kwargs["check_star_id"]
        target_id = writer_kwargs["target_star_id"]
        mask_check = phot_table["star_id"] == check_id
        # Index of the first check-star row, plus its (date-obs, passband).
        first_check_idx = int(np.where(mask_check)[0][0])
        dropped_date = phot_table["date-obs"][first_check_idx]
        dropped_passband = phot_table["passband"][first_check_idx]
        bad = phot_table[~mask_check | (np.arange(len(phot_table)) != first_check_idx)]
        out = tmp_path / "sub.csv"
        write_aavso_extended(bad, out, **writer_kwargs)
        rows = _read_data_rows(out)
        # The number of target observations that still have a matching check
        # observation in `bad`.
        target_rows = bad[bad["star_id"] == target_id]
        check_rows = bad[bad["star_id"] == check_id]
        check_keys = {(str(r["date-obs"]), r["passband"]) for r in check_rows}
        expected_kept = sum(
            (str(r["date-obs"]), r["passband"]) in check_keys for r in target_rows
        )
        assert len(rows) == expected_kept
        # The (date-obs, passband) we dropped from the check star should not
        # appear in the output's DATE column as a written JD. Sanity-check
        # that the kept rows do not correspond to the dropped check row.
        dropped_jd = (Time(dropped_date) + target_rows["exposure"][0] / 2).jd
        assert all(
            abs(float(written) - dropped_jd) > 1e-5 for written in rows["DATE"]
        ) or dropped_passband not in set(rows["FILTER"])

    def test_drop_missing_check_empty_raises(self, tmp_path, phot_table, writer_kwargs):
        # Break pairing for every target row by moving all check-star rows
        # to a passband no target row uses. The check star still has rows
        # (so the early "no check rows" guard does not fire), and target
        # passband validation (which runs only on target rows) is unaffected,
        # so the join produces zero matches.
        check_id = writer_kwargs["check_star_id"]
        bad = phot_table.copy()
        mask_check = bad["star_id"] == check_id
        # Target fixture is "SR"; "B" is a valid AAVSO filter that differs.
        bad["passband"][mask_check] = "B"
        out = tmp_path / "sub.csv"
        with pytest.raises(ValueError, match="removed every target row"):
            write_aavso_extended(bad, out, **writer_kwargs)

    def test_missing_target_raises(self, tmp_path, phot_table, writer_kwargs):
        writer_kwargs["target_star_id"] = 9999
        out = tmp_path / "sub.csv"
        with pytest.raises(ValueError, match="No rows in phot_data"):
            write_aavso_extended(phot_table, out, **writer_kwargs)

    def test_missing_check_star_raises(self, tmp_path, phot_table, writer_kwargs):
        writer_kwargs["check_star_id"] = 9999
        out = tmp_path / "sub.csv"
        with pytest.raises(ValueError, match="No rows in phot_data"):
            write_aavso_extended(phot_table, out, **writer_kwargs)


# ---- Step 5: PhotometryData convenience method -----------------------------


class TestPhotometryDataMethod:
    def test_method_matches_function(self, tmp_path, phot_table, writer_kwargs):
        func_out = tmp_path / "func.csv"
        meth_out = tmp_path / "meth.csv"
        write_aavso_extended(phot_table, func_out, **writer_kwargs)
        phot_table.write_aavso_extended(meth_out, **writer_kwargs)
        assert func_out.read_bytes() == meth_out.read_bytes()


# ---- Exposure -------------------------------------------------------------


class TestExposure:
    """``DATE`` is mid-exposure, so it depends on the unit of the exposure."""

    @pytest.fixture(autouse=True)
    def different_exposures(self, phot_table):
        # Different in each row, so that a mix-up of the rows changes the dates.
        phot_table["exposure"] = (90 + 60 * np.arange(len(phot_table))) * u.second

    def test_date_is_mid_exposure(self, tmp_path, phot_table, writer_kwargs):
        out = tmp_path / "sub.csv"
        target = phot_table[phot_table["star_id"] == writer_kwargs["target_star_id"]]
        expected = target["date-obs"].jd + target["exposure"].value / 2 / 86400

        # The order of the rows in the table must not matter.
        write_aavso_extended(phot_table[::-1], out, **writer_kwargs)

        dates = np.array(_read_data_rows(out)["DATE"], dtype=float)
        np.testing.assert_allclose(dates, np.sort(expected), rtol=0, atol=6e-6)

    @pytest.mark.parametrize("column", [Column, MaskedColumn])
    def test_no_unit_means_seconds(self, tmp_path, phot_table, writer_kwargs, column):
        # These dates used to be 45 days late, because 90 was taken as days.
        expected, actual = tmp_path / "expected.txt", tmp_path / "actual.txt"
        write_aavso_extended(phot_table, expected, **writer_kwargs)
        phot_table["exposure"] = column(phot_table["exposure"].value)

        write_aavso_extended(phot_table, actual, **writer_kwargs)

        assert actual.read_bytes() == expected.read_bytes()
        assert phot_table["exposure"].unit is None

    def test_photometry_from_csv(self, tmp_path, phot_table, writer_kwargs):
        # A CSV file has no units.
        expected, actual = tmp_path / "expected.txt", tmp_path / "actual.txt"
        write_aavso_extended(phot_table, expected, **writer_kwargs)
        phot_table.write(tmp_path / "photometry.csv")
        from_csv = PhotometryData.read(tmp_path / "photometry.csv")

        write_aavso_extended(from_csv, actual, **writer_kwargs)

        assert actual.read_bytes() == expected.read_bytes()

    @pytest.mark.parametrize("unit", ["s", None])
    @pytest.mark.parametrize("missing", ["masked", "nan", "inf"])
    def test_missing_exposure_raises(
        self, tmp_path, phot_table, writer_kwargs, missing, unit
    ):
        out = tmp_path / "sub.csv"
        first = np.arange(len(phot_table)) == 0
        if missing == "masked":
            exposure = MaskedColumn(np.full(len(first), 90.0), mask=first, unit=unit)
        else:
            exposure = Column(np.where(first, float(missing), 90.0), unit=unit)
        phot_table["exposure"] = exposure

        with pytest.raises(ValueError, match="exposure is missing"):
            write_aavso_extended(phot_table, out, **writer_kwargs)
        assert not out.exists()

    def test_missing_exposure_of_a_dropped_row_is_fine(
        self, tmp_path, phot_table, writer_kwargs
    ):
        # The first image has no check star, so its target row is not written.
        in_first = phot_table["date-obs"] == phot_table["date-obs"][0]
        is_check = phot_table["star_id"] == writer_kwargs["check_star_id"]
        phot_table["exposure"][in_first] = np.nan
        out = tmp_path / "sub.csv"

        write_aavso_extended(phot_table[~(in_first & is_check)], out, **writer_kwargs)

        assert len(_read_data_rows(out)) == 1

    def test_missing_exposure_of_another_star_is_fine(
        self, tmp_path, phot_table, writer_kwargs
    ):
        expected, actual = tmp_path / "expected.txt", tmp_path / "actual.txt"
        write_aavso_extended(phot_table, expected, **writer_kwargs)
        other = phot_table["star_id"] == 2
        phot_table["exposure"] = MaskedColumn(
            phot_table["exposure"].value, mask=other, unit="s"
        )

        write_aavso_extended(phot_table, actual, **writer_kwargs)

        assert actual.read_bytes() == expected.read_bytes()


# ---- Input validation ------------------------------------------------------


class TestInputValidation:
    def test_target_and_check_must_differ(self, tmp_path, phot_table, writer_kwargs):
        writer_kwargs["check_star_id"] = writer_kwargs["target_star_id"]
        out = tmp_path / "sub.csv"
        with pytest.raises(ValueError, match="must be different"):
            write_aavso_extended(phot_table, out, **writer_kwargs)

    @pytest.mark.parametrize("kwarg", ["mag_column", "mag_error_column"])
    def test_missing_mag_column_raises(
        self, tmp_path, phot_table, writer_kwargs, kwarg
    ):
        writer_kwargs[kwarg] = "no_such_column"
        out = tmp_path / "sub.csv"
        with pytest.raises(ValueError, match="no_such_column"):
            write_aavso_extended(phot_table, out, **writer_kwargs)

    @pytest.mark.parametrize("value", ["   ", None])
    @pytest.mark.parametrize("field", ["target_name", "check_name", "chart"])
    def test_blank_required_identifier_rejected(
        self, tmp_path, phot_table, writer_kwargs, field, value
    ):
        writer_kwargs[field] = value
        out = tmp_path / "sub.csv"
        with pytest.raises(ValueError, match=field):
            write_aavso_extended(phot_table, out, **writer_kwargs)

    def test_identifiers_are_stripped(self, tmp_path, phot_table, writer_kwargs):
        writer_kwargs["target_name"] = "  V0533 Her  "
        out = tmp_path / "sub.csv"
        write_aavso_extended(phot_table, out, **writer_kwargs)
        rows = _read_data_rows(out)
        assert set(rows["STARID"]) == {"V0533 Her"}

    def test_blank_notes_becomes_na(self, tmp_path, phot_table, writer_kwargs):
        writer_kwargs["notes"] = "   "
        out = tmp_path / "sub.csv"
        write_aavso_extended(phot_table, out, **writer_kwargs)
        rows = _read_data_rows(out)
        assert set(rows["NOTES"]) == {"na"}

    @pytest.mark.parametrize("field", ["target_name", "check_name", "chart", "notes"])
    def test_delimiter_in_field_rejected(
        self, tmp_path, phot_table, writer_kwargs, field
    ):
        # Default delim is comma; injecting one would create an extra column.
        writer_kwargs[field] = "bad,value"
        out = tmp_path / "sub.csv"
        with pytest.raises(ValueError, match="delimiter"):
            write_aavso_extended(phot_table, out, **writer_kwargs)

    def test_newline_in_field_rejected(self, tmp_path, phot_table, writer_kwargs):
        writer_kwargs["notes"] = "line1\nline2"
        out = tmp_path / "sub.csv"
        with pytest.raises(ValueError, match="newline"):
            write_aavso_extended(phot_table, out, **writer_kwargs)

    def test_delim_in_group_field_rejected(self, tmp_path, phot_table, writer_kwargs):
        # "-" is a legal AAVSO delim but appears in str(-7) (and in any
        # negative rendered numeric field). The per-column sweep catches the
        # collision before any I/O.
        writer_kwargs["header"] = AAVSOSubmissionHeader(
            type="EXTENDED",
            obscode="ABC",
            software="stellarphot test",
            delim="-",
            date_format="JD",
        )
        writer_kwargs["group"] = -7
        out = tmp_path / "sub.csv"
        with pytest.raises(ValueError, match="delimiter"):
            write_aavso_extended(phot_table, out, **writer_kwargs)

    @pytest.mark.parametrize("delim", [".", "n", "a", "A"])
    def test_delimiter_collides_with_rendered_field(
        self, tmp_path, phot_table, writer_kwargs, delim
    ):
        # "." appears in every formatted numeric field (DATE, MAGNITUDE,
        # MAGERR, KMAG, AIRMASS); "n"/"a" appear in the literal missing value
        # "na"; "A" appears in AAVSO column names (STARID, DATE, ...). All
        # pass the header model's character check but produce mis-parseable
        # output and must be rejected before any I/O.
        writer_kwargs["header"] = AAVSOSubmissionHeader(
            type="EXTENDED",
            obscode="ABC",
            software="stellarphot test",
            delim=delim,
            date_format="JD",
        )
        out = tmp_path / "sub.txt"
        with pytest.raises(ValueError, match="delimiter"):
            write_aavso_extended(phot_table, out, **writer_kwargs)


# ---- Non-finite numeric handling -------------------------------------------


class TestNonFiniteValues:
    def test_nan_target_magnitude_raises(self, tmp_path, phot_table, writer_kwargs):
        bad = phot_table.copy()
        target_mask = bad["star_id"] == writer_kwargs["target_star_id"]
        idx = np.where(target_mask)[0][0]
        bad["mag_cal"][idx] = float("nan")
        out = tmp_path / "sub.csv"
        with pytest.raises(ValueError, match="MAGNITUDE"):
            write_aavso_extended(bad, out, **writer_kwargs)

    def test_nan_check_magnitude_raises(self, tmp_path, phot_table, writer_kwargs):
        bad = phot_table.copy()
        check_mask = bad["star_id"] == writer_kwargs["check_star_id"]
        idx = np.where(check_mask)[0][0]
        bad["mag_cal"][idx] = float("nan")
        out = tmp_path / "sub.csv"
        with pytest.raises(ValueError, match="KMAG"):
            write_aavso_extended(bad, out, **writer_kwargs)

    def test_nan_magerr_becomes_na(self, tmp_path, phot_table, writer_kwargs):
        bad = phot_table.copy()
        target_mask = bad["star_id"] == writer_kwargs["target_star_id"]
        idx = np.where(target_mask)[0][0]
        bad["mag_error"][idx] = float("nan")
        out = tmp_path / "sub.csv"
        write_aavso_extended(bad, out, **writer_kwargs)
        rows = _read_data_rows(out)
        # At least one MAGERR cell should read "na"; the rest are numeric.
        assert "na" in {str(v) for v in rows["MAGERR"]}

    def test_inf_magerr_becomes_na(self, tmp_path, phot_table, writer_kwargs):
        bad = phot_table.copy()
        target_mask = bad["star_id"] == writer_kwargs["target_star_id"]
        idx = np.where(target_mask)[0][0]
        bad["mag_error"][idx] = float("inf")
        out = tmp_path / "sub.csv"
        write_aavso_extended(bad, out, **writer_kwargs)
        rows = _read_data_rows(out)
        assert "na" in {str(v) for v in rows["MAGERR"]}

    def test_nan_airmass_becomes_na(self, tmp_path, phot_table, writer_kwargs):
        bad = phot_table.copy()
        target_mask = bad["star_id"] == writer_kwargs["target_star_id"]
        idx = np.where(target_mask)[0][0]
        bad["airmass"][idx] = float("nan")
        out = tmp_path / "sub.csv"
        write_aavso_extended(bad, out, **writer_kwargs)
        rows = _read_data_rows(out)
        assert "na" in {str(v) for v in rows["AIRMASS"]}


# ---- Kwarg type validation -------------------------------------------------


class TestKwargTypeValidation:
    @pytest.mark.parametrize("value", ["False", "NO", "YES", "yes", "", 0, 1])
    def test_trans_rejects_non_bool(self, tmp_path, phot_table, writer_kwargs, value):
        writer_kwargs["trans"] = value
        out = tmp_path / "sub.csv"
        with pytest.raises(TypeError, match="trans"):
            write_aavso_extended(phot_table, out, **writer_kwargs)

    @pytest.mark.parametrize("value", [True, False])
    def test_trans_accepts_bool(self, tmp_path, phot_table, writer_kwargs, value):
        writer_kwargs["trans"] = value
        out = tmp_path / "sub.csv"
        write_aavso_extended(phot_table, out, **writer_kwargs)
        rows = _read_data_rows(out)
        assert set(rows["TRANS"]) == {"YES" if value else "NO"}

    @pytest.mark.parametrize(
        "value,expected",
        [
            (7, 7),
            ("5", 5),
            (5.0, 5),
        ],
    )
    def test_group_accepts_int_like(
        self, tmp_path, phot_table, writer_kwargs, value, expected
    ):
        writer_kwargs["group"] = value
        out = tmp_path / "sub.csv"
        write_aavso_extended(phot_table, out, **writer_kwargs)
        rows = _read_data_rows(out)
        assert set(rows["GROUP"]) == {expected}

    def test_group_accepts_numpy_int(self, tmp_path, phot_table, writer_kwargs):
        writer_kwargs["group"] = np.int64(42)
        out = tmp_path / "sub.csv"
        write_aavso_extended(phot_table, out, **writer_kwargs)
        rows = _read_data_rows(out)
        assert set(rows["GROUP"]) == {42}

    @pytest.mark.parametrize("value", ["abc", "5.5", [], {}, object()])
    def test_group_rejects_non_int_like(
        self, tmp_path, phot_table, writer_kwargs, value
    ):
        writer_kwargs["group"] = value
        out = tmp_path / "sub.csv"
        with pytest.raises((TypeError, ValueError), match="group"):
            write_aavso_extended(phot_table, out, **writer_kwargs)

    @pytest.mark.parametrize("value", [5.5, 0.1, float("inf"), float("nan")])
    def test_group_rejects_non_integer_float(
        self, tmp_path, phot_table, writer_kwargs, value
    ):
        writer_kwargs["group"] = value
        out = tmp_path / "sub.csv"
        with pytest.raises(ValueError, match="group"):
            write_aavso_extended(phot_table, out, **writer_kwargs)

    @pytest.mark.parametrize("value", [True, False])
    def test_group_rejects_bool(self, tmp_path, phot_table, writer_kwargs, value):
        writer_kwargs["group"] = value
        out = tmp_path / "sub.csv"
        with pytest.raises(TypeError, match="group"):
            write_aavso_extended(phot_table, out, **writer_kwargs)


# ---- MTYPE=STD guard ---------------------------------------------------------


class TestMtypeGuard:
    """The writer hardcodes MTYPE=STD (calibrated magnitudes). It only ever
    sees the magnitude column *name*, so it can only warn -- not know for
    certain -- when that name looks like it holds instrumental/uncalibrated
    magnitudes instead.
    """

    @pytest.mark.parametrize(
        "column_name", ["mag_inst", "mag_inst_r", "mag_instrumental"]
    )
    def test_warns_for_instrumental_looking_column_name(
        self, tmp_path, phot_table, writer_kwargs, column_name
    ):
        phot_table[column_name] = phot_table["mag_cal"]
        writer_kwargs["mag_column"] = column_name
        out = tmp_path / "sub.csv"
        with pytest.warns(AstropyUserWarning, match="MTYPE=STD"):
            write_aavso_extended(phot_table, out, **writer_kwargs)

    # mag_cal is what transform_to_catalog names its calibrated output.
    # mag_inst_cal and mag_inst_r_cal are what it named that output in
    # stellarphot 2.1 and earlier, and tables written then are still readable
    # -- so an instrumental prefix must not trip the warning when the
    # calibrated suffix is present.
    @pytest.mark.parametrize(
        "column_name",
        ["mag_cal", "mag_standard", "mag", "mag_inst_cal", "mag_inst_r_cal"],
    )
    def test_no_warning_for_calibrated_looking_column_name(
        self, tmp_path, phot_table, writer_kwargs, column_name
    ):
        phot_table[column_name] = phot_table["mag_cal"]
        writer_kwargs["mag_column"] = column_name
        out = tmp_path / "sub.csv"
        # The project-wide filterwarnings = error config turns a spurious
        # MTYPE warning (or any other warning) into a test failure, so a
        # plain call is the whole test.
        write_aavso_extended(phot_table, out, **writer_kwargs)
