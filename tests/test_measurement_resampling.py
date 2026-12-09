"""Resampling parsed measurement files onto common angle and frequency grids (Qt-free)."""

import numpy as np
import pytest

from blab.channel_synthesis import pressure_to_spl
from blab.measurements.files import MeasurementFile, Plane
from blab.measurements.resampling import MeasurementSetError, NoteKind, preview_channel, resample_channels
from blab.phasor import solver_to_standard_phasor
from blab.spinorama import compute_spinorama_from_planes

FREQS = np.array([100.0, 200.0, 400.0])


def _file(plane, angle, spl_db, phase_deg=0.0, freq_hz=FREQS):
    freq = np.asarray(freq_hz, dtype=float)
    return MeasurementFile(
        name=f"{plane} {angle:g}.frd",
        plane=plane,
        angle_deg=float(angle),
        freq_hz=freq,
        spl_db=np.broadcast_to(np.asarray(spl_db, dtype=float), freq.shape).copy(),
        phase_deg=np.broadcast_to(np.asarray(phase_deg, dtype=float), freq.shape).copy(),
    )


def _column(values, angles, angle):
    (index,) = np.flatnonzero(np.isclose(angles, angle))
    return values[:, index]


def test_gap_inside_the_measured_range_is_interpolated_in_db():
    files = [_file(Plane.HORIZONTAL, a, 90.0 - a / 2, phase_deg=-a) for a in (-20, 0, 20)]

    result = resample_channels({"woofer": files})

    (channel,) = result.channels
    at_10 = _column(channel.horizontal, result.angle_deg, 10.0)
    np.testing.assert_allclose(pressure_to_spl(at_10), 85.0, atol=1e-9)
    np.testing.assert_allclose(np.rad2deg(np.angle(at_10)), -10.0, atol=1e-9)


def test_one_sided_plane_is_mirrored_with_a_note():
    files = [_file(Plane.HORIZONTAL, a, 90.0 - a / 10, phase_deg=-a) for a in (0, 30, 60, 90)]

    result = resample_channels({"woofer": files})

    (channel,) = result.channels
    for angle in (30.0, 40.0, 60.0, 90.0):
        np.testing.assert_allclose(
            _column(channel.horizontal, result.angle_deg, -angle),
            _column(channel.horizontal, result.angle_deg, angle),
        )
    np.testing.assert_allclose(pressure_to_spl(_column(channel.horizontal, result.angle_deg, -60.0)), 84.0)
    assert [str(note) for note in channel.notes if note.kind is NoteKind.MIRRORED] == [
        "horizontal mirrored from 0…+90°"
    ]


def test_negative_side_is_mirrored_too():
    files = [_file(Plane.VERTICAL, a, 90.0 + a / 10) for a in (0, -30)]

    (channel,) = resample_channels({"tweeter": files}).channels

    assert "vertical mirrored from −30…0°" in [str(note) for note in channel.notes]


def test_angles_beyond_the_measured_range_hold_the_edge_value_with_a_note():
    files = [_file(Plane.HORIZONTAL, a, 90.0 - abs(a) / 10 + a / 100, phase_deg=a) for a in (-60, -30, 0, 30, 60)]

    result = resample_channels({"woofer": files})

    (channel,) = result.channels
    for beyond in (70.0, 120.0, 180.0):
        np.testing.assert_allclose(
            _column(channel.horizontal, result.angle_deg, beyond), _column(channel.horizontal, result.angle_deg, 60.0)
        )
        np.testing.assert_allclose(
            _column(channel.horizontal, result.angle_deg, -beyond),
            _column(channel.horizontal, result.angle_deg, -60.0),
        )
    assert result.angle_deg[0] == -180.0 and result.angle_deg[-1] == 180.0
    assert [str(note) for note in channel.notes if note.kind is NoteKind.EXTRAPOLATED] == [
        "horizontal extrapolated beyond −60…+60°"
    ]


def test_a_plane_covering_the_full_circle_is_not_extrapolated():
    files = [_file(plane, a, 80.0) for plane in Plane for a in range(-180, 181, 30)]

    (channel,) = resample_channels({"woofer": files}).channels

    assert channel.notes == ()


def test_missing_plane_is_substituted_by_the_other_with_a_note():
    files = [_file(Plane.HORIZONTAL, a, 90.0 - a / 10) for a in (-30, 0, 30)]

    (channel,) = resample_channels({"woofer": files}).channels

    np.testing.assert_array_equal(channel.vertical, channel.horizontal)
    assert [str(note) for note in channel.substitutions] == ["vertical substituted by horizontal"]


def test_a_plane_with_only_0_degrees_is_held_everywhere():
    files = [_file(Plane.VERTICAL, 0, 87.0, phase_deg=-45.0)]

    result = resample_channels({"tweeter": files})

    (channel,) = result.channels
    np.testing.assert_allclose(pressure_to_spl(channel.vertical), 87.0)
    np.testing.assert_allclose(pressure_to_spl(channel.horizontal), 87.0)
    assert [str(note) for note in channel.notes] == [
        "vertical extrapolated beyond 0°",
        "horizontal substituted by vertical",
    ]


def test_an_imported_plane_without_0_degrees_is_refused_naming_channel_and_plane():
    files = {
        "woofer": [_file(Plane.HORIZONTAL, a, 85.0) for a in (0, 30)],
        "tweeter": [_file(Plane.HORIZONTAL, 0, 85.0), _file(Plane.VERTICAL, 15, 85.0)],
    }

    with pytest.raises(MeasurementSetError, match="tweeter.*vertical.*0°"):
        resample_channels(files)


def test_channels_without_files_are_left_out_and_order_is_kept():
    files = {
        "tweeter": [_file(Plane.HORIZONTAL, 0, 85.0)],
        "mid": [],
        "woofer": [_file(Plane.HORIZONTAL, 0, 80.0)],
    }

    result = resample_channels(files)

    assert [channel.name for channel in result.channels] == ["tweeter", "woofer"]


def test_no_usable_file_at_all_is_refused():
    with pytest.raises(MeasurementSetError, match="No channel"):
        resample_channels({"woofer": [], "tweeter": []})


def test_frequency_grid_is_the_first_channels_horizontal_0_degree_points_within_every_files_range():
    first_grid = [50.0, 100.0, 150.0, 200.0, 300.0, 400.0, 800.0]
    files = {
        "woofer": [
            _file(Plane.VERTICAL, 0, 80.0, freq_hz=[10.0, 1000.0]),
            _file(Plane.HORIZONTAL, 0, 80.0, freq_hz=first_grid),
            _file(Plane.HORIZONTAL, 30, 80.0, freq_hz=[20.0, 500.0]),
        ],
        "tweeter": [_file(Plane.HORIZONTAL, 0, [70.0, 90.0], freq_hz=[100.0, 2000.0])],
    }

    result = resample_channels(files)

    np.testing.assert_array_equal(result.freq_hz, [100.0, 150.0, 200.0, 300.0, 400.0])
    tweeter = result.channels[1]
    np.testing.assert_allclose(
        pressure_to_spl(_column(tweeter.horizontal, result.angle_deg, 0.0)),
        70.0 + 20.0 * (result.freq_hz - 100.0) / 1900.0,
    )


def test_first_channels_vertical_0_degree_file_gives_the_grid_without_a_horizontal_plane():
    files = {
        "woofer": [_file(Plane.VERTICAL, 0, 80.0, freq_hz=[100.0, 250.0, 300.0])],
        "tweeter": [_file(Plane.HORIZONTAL, 0, 80.0, freq_hz=[50.0, 120.0, 400.0])],
    }

    assert resample_channels(files).freq_hz.tolist() == [100.0, 250.0, 300.0]


def test_phase_is_unwrapped_before_frequency_interpolation():
    files = {
        "woofer": [_file(Plane.HORIZONTAL, 0, 80.0, freq_hz=[100.0, 200.0, 300.0])],
        "tweeter": [_file(Plane.HORIZONTAL, 0, 80.0, phase_deg=[170.0, -170.0], freq_hz=[100.0, 300.0])],
    }

    result = resample_channels(files)

    at_200 = _column(result.channels[1].horizontal, result.angle_deg, 0.0)[1]
    assert abs(np.rad2deg(np.angle(at_200))) == pytest.approx(180.0)


def test_files_without_a_common_frequency_range_are_refused():
    files = {
        "woofer": [_file(Plane.HORIZONTAL, 0, 80.0, freq_hz=[20.0, 200.0])],
        "tweeter": [_file(Plane.HORIZONTAL, 0, 80.0, freq_hz=[1000.0, 20000.0])],
    }

    with pytest.raises(MeasurementSetError, match="frequency range"):
        resample_channels(files)


def test_preview_lists_the_angles_found_per_plane_and_the_notes():
    files = [_file(Plane.HORIZONTAL, a, 85.0) for a in (60, 0, 30, 90)]

    preview = preview_channel("woofer", files)

    assert preview.angles_deg == {Plane.HORIZONTAL: (0.0, 30.0, 60.0, 90.0), Plane.VERTICAL: ()}
    assert [str(note) for note in preview.notes] == [
        "horizontal mirrored from 0…+90°",
        "horizontal extrapolated beyond −90…+90°",
        "vertical substituted by horizontal",
    ]
    assert preview.problem is None
    assert preview.notes == resample_channels({"woofer": files}).channels[0].notes


def test_preview_reports_a_missing_0_degree_file_instead_of_refusing():
    preview = preview_channel("tweeter", [_file(Plane.VERTICAL, 15, 85.0)])

    assert preview.angles_deg[Plane.VERTICAL] == (15.0,)
    assert "tweeter" in preview.problem and "vertical" in preview.problem


def test_preview_of_a_channel_without_files_is_empty():
    preview = preview_channel("mid", [])

    assert preview.angles_deg == {Plane.HORIZONTAL: (), Plane.VERTICAL: ()}
    assert preview.notes == () and preview.problem is None


def test_planes_stack_per_frequency_as_channel_by_angle_and_feed_the_spinorama():
    files = {
        "woofer": [_file(Plane.HORIZONTAL, a, 80.0 - a / 10) for a in (0, 30, 60, 90)],
        "tweeter": [_file(plane, a, 90.0 - abs(a) / 5) for plane in Plane for a in (-60, 0, 60)],
    }

    result = resample_channels(files)

    assert result.channel_names == ("woofer", "tweeter")
    horizontal = result.pressure(Plane.HORIZONTAL)
    assert horizontal.shape == (FREQS.size, 2, result.angle_deg.size)
    np.testing.assert_array_equal(horizontal[:, 1, :], result.channels[1].horizontal)
    summed = pressure_to_spl(horizontal.sum(axis=1))
    vertical = pressure_to_spl(result.pressure(Plane.VERTICAL).sum(axis=1))
    curves = compute_spinorama_from_planes(result.freq_hz, result.angle_deg, summed, vertical)
    assert np.all(np.isfinite(curves.sound_power_db))


def test_an_angle_outside_plus_minus_180_is_refused():
    files = [_file(Plane.HORIZONTAL, 0, 85.0), _file(Plane.HORIZONTAL, 270, 85.0)]

    assert "270" in preview_channel("woofer", files).problem
    with pytest.raises(MeasurementSetError, match="woofer.*270"):
        resample_channels({"woofer": files})


DENSE = np.linspace(20.0, 20000.0, 4000)


def _delayed_phase_deg(delay_s, offset_deg=0.0):
    """The wrapped phase of a pure delay, as a measurement program exports it."""
    return (offset_deg - 360.0 * DENSE * delay_s + 180.0) % 360.0 - 180.0


def test_each_channel_carries_the_bulk_delay_of_its_reference_zero_degree_file():
    woofer = [_file(Plane.HORIZONTAL, a, 90.0, phase_deg=_delayed_phase_deg(0.003), freq_hz=DENSE) for a in (0, 30)]
    tweeter = [_file(Plane.VERTICAL, 0, 90.0, phase_deg=_delayed_phase_deg(0.0012, 40.0), freq_hz=DENSE)]

    result = resample_channels({"woofer": woofer, "tweeter": tweeter})

    np.testing.assert_allclose([channel.bulk_delay_s for channel in result.channels], [0.003, 0.0012], rtol=0.01)


def test_a_source_denser_everywhere_is_resampled_onto_96_points_per_octave_over_the_shared_range():
    # 20 Hz to 20,480 Hz is exactly ten octaves at 192 points per octave; the tweeter file narrows nothing.
    dense = np.geomspace(20.0, 20480.0, 1921)
    files = {
        "woofer": [_file(Plane.HORIZONTAL, a, 85.0, freq_hz=dense) for a in (0, 30)],
        "tweeter": [_file(Plane.HORIZONTAL, 0, 85.0, freq_hz=[10.0, 30000.0])],
    }

    result = resample_channels(files)

    assert result.freq_hz.size == 961
    assert result.freq_hz[0] == 20.0 and result.freq_hz[-1] == 20480.0
    np.testing.assert_allclose(np.diff(np.log2(result.freq_hz)), 1.0 / 96.0)


def test_a_source_coarser_everywhere_keeps_its_own_points():
    # 48 points per octave are coarser than the log grid at every frequency.
    coarse = np.geomspace(20.0, 20480.0, 481)

    result = resample_channels({"woofer": [_file(Plane.HORIZONTAL, 0, 85.0, freq_hz=coarse)]})

    np.testing.assert_array_equal(result.freq_hz, coarse)


def _delayed_file(plane, angle, delay_s, freq_hz, offset_deg=0.0):
    """A smooth magnitude and a pure delay, phase wrapped as a measurement program exports it."""
    freq = np.asarray(freq_hz, dtype=float)
    spl = 85.0 + 3.0 * np.sin(np.log(freq)) - abs(angle) / 20.0
    phase = (offset_deg - 360.0 * freq * delay_s + 180.0) % 360.0 - 180.0
    return _file(plane, angle, spl, phase_deg=phase, freq_hz=freq)


def _analytic(freq_hz, angle, delay_s, offset_deg=0.0):
    spl = 85.0 + 3.0 * np.sin(np.log(freq_hz)) - abs(angle) / 20.0
    return 10.0 ** (spl / 20.0) * np.exp(1j * (np.deg2rad(offset_deg) - 2.0 * np.pi * freq_hz * delay_s))


def test_delayed_files_resample_to_the_analytic_response_and_keep_the_channels_relative_phase():
    dense = np.linspace(20.0, 20480.0, 60000)
    other = np.linspace(15.0, 22000.0, 50000)
    files = {
        "woofer": [
            _delayed_file(Plane.HORIZONTAL, 0, 0.003, dense),
            _delayed_file(Plane.HORIZONTAL, 30, 0.003, dense),
            _delayed_file(Plane.VERTICAL, 0, 0.003, other),
        ],
        "tweeter": [_delayed_file(Plane.HORIZONTAL, 0, 0.0012, other, offset_deg=40.0)],
    }

    result = resample_channels(files)

    freq = result.freq_hz
    woofer, tweeter = result.channels
    for planes, angle, delay, offset in (
        ((woofer.horizontal, woofer.vertical), 0.0, 0.003, 0.0),
        ((woofer.horizontal,), 30.0, 0.003, 0.0),
        ((tweeter.horizontal, tweeter.vertical), 0.0, 0.0012, 40.0),
    ):
        expected = _analytic(freq, angle, delay, offset)
        for values in planes:
            assert values.shape == (freq.size, result.angle_deg.size)
            measured = solver_to_standard_phasor(_column(values, result.angle_deg, angle)) / 20e-6
            np.testing.assert_allclose(measured, expected, rtol=1e-4)
    relative = solver_to_standard_phasor(
        _column(tweeter.horizontal, result.angle_deg, 0.0)
    ) / solver_to_standard_phasor(_column(woofer.horizontal, result.angle_deg, 0.0))
    np.testing.assert_allclose(
        np.angle(relative), np.angle(np.exp(1j * (np.deg2rad(40.0) + 2.0 * np.pi * freq * 0.0018))), atol=1e-6
    )


def test_a_long_time_of_flight_on_a_log_spaced_source_resamples_to_the_analytic_response():
    # 150 points per octave are too sparse at 20 kHz to unwrap 8 ms of raw phase; the residual phase is smooth.
    log_source = np.geomspace(20.0, 20480.0, 1501)
    files = {"woofer": [_delayed_file(Plane.HORIZONTAL, a, 0.008, log_source) for a in (0, 30)]}

    result = resample_channels(files)

    (woofer,) = result.channels
    assert result.freq_hz.size == 961
    for angle in (0.0, 30.0):
        measured = solver_to_standard_phasor(_column(woofer.horizontal, result.angle_deg, angle)) / 20e-6
        np.testing.assert_allclose(measured, _analytic(result.freq_hz, angle, 0.008), rtol=1e-3)


@pytest.mark.parametrize("delay_s", [0.008, 0.012])
def test_a_long_bulk_delay_is_estimated_closely_on_a_source_sparse_at_high_frequencies(delay_s):
    # At 150 points per octave the raw phase of 8 ms or more aliases near 20 kHz.
    log_source = np.geomspace(20.0, 20480.0, 1501)

    result = resample_channels({"woofer": [_delayed_file(Plane.HORIZONTAL, 0, delay_s, log_source)]})

    assert result.channels[0].bulk_delay_s == pytest.approx(delay_s, abs=1e-6)


def test_a_linear_source_from_well_below_20_hz_keeps_its_own_sparse_low_points_and_stays_near_1000():
    # A REW export's spacing: 48 kHz / 131,072 points. The source is sparser than 96 points per octave below ~51 Hz.
    step_hz = 48000.0 / 131072.0
    rew = np.arange(1, 54614) * step_hz  # 0.37 Hz to 20 kHz

    result = resample_channels({"woofer": [_file(Plane.HORIZONTAL, 0, 85.0, freq_hz=rew)]})

    freq = result.freq_hz
    assert 900 <= freq.size <= 1000
    assert freq[0] == rew[0] and freq[-1] == rew[-1]
    sparse = freq[freq < 50.0]
    assert sparse.size > 100
    assert np.isin(sparse, rew).all()
    steps = np.diff(np.log2(freq[freq > 52.0]))
    np.testing.assert_allclose(steps, 1.0 / 96.0, rtol=1e-3)
