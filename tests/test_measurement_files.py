"""Measurement file and file-name parsing (Qt-free)."""

import numpy as np
import pytest

from blab.measurements.files import (
    MeasurementFileError,
    Plane,
    parse_file_name,
    parse_measurement_text,
    read_measurement_files,
)


@pytest.mark.parametrize(
    ("name", "plane", "angle"),
    [
        ("woofer hor -30.frd", Plane.HORIZONTAL, -30.0),
        ("tw_V_15.txt", Plane.VERTICAL, 15.0),
    ],
)
def test_file_name_gives_plane_and_angle(name, plane, angle):
    assert parse_file_name(name) == (plane, angle)


@pytest.mark.parametrize(
    ("name", "plane", "angle"),
    [
        ("woofer HOR 30.frd", Plane.HORIZONTAL, 30.0),
        ("woofer H +45.frd", Plane.HORIZONTAL, 45.0),
        ("Ver 7.5.txt", Plane.VERTICAL, 7.5),
        ("tw2 hor 30.frd", Plane.HORIZONTAL, 30.0),
        ("horn ver 10.frd", Plane.VERTICAL, 10.0),
        ("woofer_hor_-30.frd", Plane.HORIZONTAL, -30.0),
    ],
)
def test_plane_token_is_any_case_and_angle_is_last_signed_number(name, plane, angle):
    assert parse_file_name(name) == (plane, angle)


def test_dash_separator_before_the_angle_reads_as_a_minus_sign():
    assert parse_file_name("woofer-hor-30.frd") == (Plane.HORIZONTAL, -30.0)


@pytest.mark.parametrize(
    ("name", "reason"),
    [
        ("woofer 30.frd", "no plane token"),
        ("horn 30.frd", "no plane token"),
        ("woofer hor.frd", "no angle"),
        ("woofer hor ver 30.frd", "both"),
    ],
)
def test_unusable_file_names_give_a_reason(name, reason):
    with pytest.raises(MeasurementFileError, match=reason):
        parse_file_name(name)


def test_body_reads_frequency_db_and_phase_with_tabs_or_spaces_skipping_comments_and_blanks():
    text = "* VituixCAD export\n; Freq dB Phase\n\n100\t85.5\t-10\n  200   86.0  -20.5  \n\n1e3 84 30\n"
    freq, spl, phase = parse_measurement_text(text, "woofer hor 0.frd")
    np.testing.assert_array_equal(freq, [100.0, 200.0, 1000.0])
    np.testing.assert_array_equal(spl, [85.5, 86.0, 84.0])
    np.testing.assert_array_equal(phase, [-10.0, -20.5, 30.0])


def test_body_sorts_frequencies_and_ignores_extra_columns():
    freq, spl, phase = parse_measurement_text("200 2 20 0.9\n100 1 10 0.8\n", "x.frd")
    np.testing.assert_array_equal(freq, [100.0, 200.0])
    np.testing.assert_array_equal(spl, [1.0, 2.0])
    np.testing.assert_array_equal(phase, [10.0, 20.0])


def test_rows_with_and_without_extra_columns_mix_in_one_file():
    freq, spl, phase = parse_measurement_text("100 1 10\n300 3 30 0.7 x\n200 2 20 0.9\n", "x.frd")
    np.testing.assert_array_equal(freq, [100.0, 200.0, 300.0])
    np.testing.assert_array_equal(spl, [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(phase, [10.0, 20.0, 30.0])


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("100 85 10\n200 85,5 20\n", "woofer hor 0.frd line 2: .*85,5"),
        ("* header\n100,85,10\n", "woofer hor 0.frd line 2"),
        ("100 85 10\n200 86\n", "woofer hor 0.frd line 2: .*frequency, dB and phase"),
        ("100 85 10\n0 86 20\n", "woofer hor 0.frd line 2: .*positive"),
        ("100 85 10\n100 86 20\n", "woofer hor 0.frd line 2: .*duplicate frequency 100"),
        ("* only a comment\n\n", "woofer hor 0.frd: no data rows"),
        ("100 nan 10\n", "woofer hor 0.frd line 1: .*finite"),
        ("100 85 10;x\n", "woofer hor 0.frd line 1: .*not numeric"),
    ],
)
def test_malformed_rows_name_the_file_and_line(text, message):
    with pytest.raises(MeasurementFileError, match=message):
        parse_measurement_text(text, "woofer hor 0.frd")


_BODY = b"100 85 10\n200 86 20\n"


def test_batch_keeps_usable_files_in_order_and_reports_the_rest_with_reasons():
    files, rejected = read_measurement_files(
        [
            ("woofer hor -30.frd", _BODY),
            ("woofer 30.frd", _BODY),
            ("woofer hor.frd", _BODY),
            ("woofer ver 15.txt", b"100 85,5 10\n"),
            ("woofer hor 30.frd", _BODY),
        ]
    )
    assert [(f.name, f.plane, f.angle_deg) for f in files] == [
        ("woofer hor -30.frd", Plane.HORIZONTAL, -30.0),
        ("woofer hor 30.frd", Plane.HORIZONTAL, 30.0),
    ]
    np.testing.assert_array_equal(files[0].freq_hz, [100.0, 200.0])
    np.testing.assert_array_equal(files[0].spl_db, [85.0, 86.0])
    np.testing.assert_array_equal(files[0].phase_deg, [10.0, 20.0])
    assert [r.name for r in rejected] == ["woofer 30.frd", "woofer hor.frd", "woofer ver 15.txt"]
    assert "no plane token" in rejected[0].reason
    assert "no angle" in rejected[1].reason
    assert "woofer ver 15.txt line 1" in rejected[2].reason


def test_batch_keeps_the_first_of_duplicate_angles_in_one_plane():
    files, rejected = read_measurement_files(
        [
            ("woofer hor 30.frd", _BODY),
            ("woofer ver 30.frd", _BODY),
            ("woofer H +30.frd", _BODY),
            ("woofer hor 0.frd", _BODY),
            ("woofer hor -0.frd", _BODY),
        ]
    )
    assert [f.name for f in files] == ["woofer hor 30.frd", "woofer ver 30.frd", "woofer hor 0.frd"]
    assert [(r.name, r.reason) for r in rejected] == [
        ("woofer H +30.frd", "duplicate angle 30° (horizontal), already in woofer hor 30.frd"),
        ("woofer hor -0.frd", "duplicate angle 0° (horizontal), already in woofer hor 0.frd"),
    ]


@pytest.mark.parametrize(
    "data",
    [
        "\ufeff* REW export\n100 85 10\n".encode(),
        "* Messung mit Mikrofon µ\n100 85 10\n".encode("latin-1"),
    ],
)
def test_batch_reads_utf8_with_bom_and_latin1_text(data):
    files, rejected = read_measurement_files([("tw hor 0.frd", data)])
    assert rejected == ()
    np.testing.assert_array_equal(files[0].freq_hz, [100.0])
