"""A Measurement turns imported files into the plot data of a solve with one excitation per channel (Qt-free)."""

from dataclasses import replace
from datetime import datetime

import numpy as np
import pytest

from blab.channel_synthesis import pressure_to_spl
from blab.config import ChannelConfig, CrossoverConfig
from blab.live import LiveSolveDataset
from blab.measurements.model import ChannelSetting, FlatTarget
from blab.phasor import solver_to_standard_phasor
from blab.snapshots import EntryKind, SnapshotContent, SnapshotEntry, SnapshotStore
from blab.snapshots.measurement import create_measurement, with_flat_target_enabled
from blab.solvers.base import FrequencyResult
from blab.ui.result_projection import ProjectionOptions, ResultProjectionService

FREQS = np.round(np.geomspace(200.0, 8000.0, 48), 3)
ANGLES = np.arange(-180.0, 181.0, 10.0)
NAMES = ("woofer", "tweeter")
CHANNELS = (
    ChannelConfig("woofer", voltage_v=2.83, level_db=-2.0, lpf=CrossoverConfig("lowpass", "linkwitz_riley", 4, 2000.0)),
    ChannelConfig(
        "tweeter",
        voltage_v=2.83,
        level_db=-3.0,
        polarity=-1,
        delay_ms=0.1,
        hpf=CrossoverConfig("highpass", "linkwitz_riley", 4, 2000.0),
    ),
)
ALL_SETTINGS = frozenset(ChannelSetting)
WHEN = datetime(2026, 11, 25, 9, 15)


def _pressure(channel: int, plane: str, freqs=FREQS) -> np.ndarray:
    """A smooth, channel- and plane-specific basis shaped (frequency, angle) in solver phasors."""
    f = np.asarray(freqs)[:, np.newaxis]
    theta = np.deg2rad(ANGLES)[np.newaxis, :]
    width = (1.0 + channel) * (1.4 if plane == "vertical" else 1.0)
    level = (0.5 if channel == 0 else 0.3) * (1.0 + 0.2 * np.sin(np.log(f)))
    directivity = 1.0 / (1.0 + (f / (1500.0 * width)) ** 2 * np.sin(theta / 2.0) ** 2)
    path = np.exp(-2j * np.pi * f * (0.0004 * (1 - np.cos(theta)) + 0.0002 * channel))
    return (level * directivity * path).astype(np.complex64)


BASIS = {plane: np.stack([_pressure(i, plane) for i in range(2)], axis=1) for plane in ("horizontal", "vertical")}


def _solve(*, flat_target: bool, freqs=None, channels=CHANNELS) -> LiveSolveDataset:
    """The known solve, on ``FREQS`` or on other frequency points (the analytic basis evaluated there)."""
    basis = BASIS
    if freqs is not None:
        basis = {plane: np.stack([_pressure(i, plane, freqs) for i in range(2)], axis=1) for plane in BASIS}
    dataset = LiveSolveDataset(
        ANGLES.copy(),
        channel_configs=channels,
        flat_target_normalization_enabled=flat_target,
        polar_observation_distance_m=0.0,
    )
    for index, freq in enumerate(FREQS if freqs is None else freqs):
        dataset.add(
            FrequencyResult(
                float(freq),
                np.zeros(ANGLES.size),
                np.zeros(ANGLES.size),
                np.zeros((1, 2)),
                channel_names=np.asarray(NAMES),
                horizontal_pressure=basis["horizontal"][index],
                vertical_pressure=basis["vertical"][index],
            )
        )
    return dataset


def _source(channels=CHANNELS) -> SnapshotEntry:
    content = SnapshotContent(None, channels, {"live_dataset": _solve(flat_target=True)})
    return SnapshotEntry("Crossover B", EntryKind.SNAPSHOT, WHEN, content)


def _frd_files(tmp_path, names=NAMES, *, freqs=None, delay_s=None):
    """Write each channel's basis as one FRD file per plane and angle (standard audio phase).

    ``freqs`` and ``delay_s`` map a channel name to its own frequency points and an extra pure delay.
    """
    tmp_path.mkdir(parents=True, exist_ok=True)
    files = {}
    for channel, name in enumerate(NAMES):
        if name not in names:
            continue
        points = (freqs or {}).get(name, FREQS)
        delay = np.exp(-2j * np.pi * points * (delay_s or {}).get(name, 0.0))
        paths = []
        for plane, token in (("horizontal", "hor"), ("vertical", "ver")):
            basis = _pressure(channel, plane, points)
            for column, angle in enumerate(ANGLES):
                pressure = basis[:, column] * delay
                phase = np.degrees(np.angle(solver_to_standard_phasor(pressure)))
                rows = [
                    f"{f:.6f} {spl:.6f} {p:.6f}"
                    for f, spl, p in zip(points, pressure_to_spl(pressure), phase, strict=True)
                ]
                path = tmp_path / f"{name} {token} {angle:g}.frd"
                path.write_text("* measured\n" + "\n".join(rows) + "\n")
                paths.append(path)
        files[name] = paths
    return files


def _options(reference_angle=10.0):
    return ProjectionOptions(37, 48, None, reference_angle, 0.0, 0.0, 0.0, -60.0, 10.0)


def _project(content, options=None):
    dataset = content.results["live_dataset"]
    return ResultProjectionService().prepare(dataset, tuple(content.channel_configs), options or _options())


def _measure(tmp_path, *, source=None, applied=None, flat_target=True, reference_angle=10.0, files=None):
    source = source or _source()
    return create_measurement(
        source,
        NAMES,
        files or _frd_files(tmp_path),
        SnapshotStore(tmp_path / "store"),
        applied=applied or dict.fromkeys(NAMES, ALL_SETTINGS),
        flat_target=FlatTarget(flat_target, reference_angle),
    )


def test_a_measurement_of_a_known_solve_reproduces_its_on_axis_spinorama_and_isobar_data(tmp_path):
    measured = _project(_measure(tmp_path))
    corrected = ResultProjectionService().prepare(_solve(flat_target=True), CHANNELS, _options())
    uncorrected = ResultProjectionService().prepare(_solve(flat_target=False), CHANNELS, _options())

    np.testing.assert_allclose(measured.isobar.horizontal_db, corrected.isobar.horizontal_db, atol=1e-3)
    np.testing.assert_allclose(measured.isobar.vertical_db, corrected.isobar.vertical_db, atol=1e-3)
    for field in ("on_axis_db", "listening_window_db", "early_reflections_db", "sound_power_db"):
        np.testing.assert_allclose(
            getattr(measured.spinorama_planes, field), getattr(corrected.spinorama_planes, field), atol=1e-3
        )
    np.testing.assert_allclose(measured.response.horizontal_spl_db, uncorrected.response.horizontal_spl_db, atol=1e-3)
    np.testing.assert_allclose(
        measured.response.channel_on_axis_spl_db, uncorrected.response.channel_on_axis_spl_db, atol=1e-3
    )
    np.testing.assert_allclose(measured.response.on_axis_phase_deg, uncorrected.response.on_axis_phase_deg, atol=1e-2)
    np.testing.assert_allclose(
        measured.group_delay.group_delay_ms, uncorrected.group_delay.group_delay_ms, atol=1e-4, equal_nan=True
    )
    assert measured.impedance is None and measured.spinorama_spherical is None


def test_on_axis_and_group_delay_ignore_the_flat_target_that_shapes_spinorama_and_isobars(tmp_path):
    normalized = _project(_measure(tmp_path / "on", flat_target=True))
    plain = _project(_measure(tmp_path / "off", flat_target=False))
    corrected_solve = ResultProjectionService().prepare(_solve(flat_target=True), CHANNELS, _options())

    np.testing.assert_allclose(normalized.response.horizontal_spl_db, plain.response.horizontal_spl_db)
    np.testing.assert_allclose(normalized.response.channel_on_axis_spl_db, plain.response.channel_on_axis_spl_db)
    np.testing.assert_allclose(normalized.group_delay.group_delay_ms, plain.group_delay.group_delay_ms, equal_nan=True)
    assert np.max(np.abs(normalized.response.horizontal_spl_db - corrected_solve.response.horizontal_spl_db)) > 1.0
    assert np.max(np.abs(normalized.spinorama_planes.sound_power_db - plain.spinorama_planes.sound_power_db)) > 0.1


def test_projection_uses_the_measurements_own_flat_target_reference_angle_not_the_preference(tmp_path):
    measured = _project(_measure(tmp_path, reference_angle=30.0), _options(reference_angle=0.0))
    solve_at_30 = ResultProjectionService().prepare(_solve(flat_target=True), CHANNELS, _options(30.0))
    solve_at_0 = ResultProjectionService().prepare(_solve(flat_target=True), CHANNELS, _options(0.0))

    np.testing.assert_allclose(
        measured.spinorama_planes.sound_power_db, solve_at_30.spinorama_planes.sound_power_db, atol=1e-3
    )
    assert (
        np.max(np.abs(solve_at_30.spinorama_planes.sound_power_db - solve_at_0.spinorama_planes.sound_power_db)) > 0.1
    )


def test_isobars_normalize_to_the_measurements_own_reference_angle_not_the_preference(tmp_path):
    measured = _project(_measure(tmp_path, reference_angle=30.0), _options(reference_angle=0.0))
    solve_at_30 = ResultProjectionService().prepare(_solve(flat_target=True), CHANNELS, _options(30.0))

    np.testing.assert_allclose(measured.isobar.horizontal_db, solve_at_30.isobar.horizontal_db, atol=0.05)
    np.testing.assert_allclose(measured.isobar.vertical_db, solve_at_30.isobar.vertical_db, atol=0.05)


def test_deselected_settings_are_stored_neutral(tmp_path):
    applied = {"woofer": frozenset(), "tweeter": frozenset({ChannelSetting.HPF, ChannelSetting.DELAY})}

    content = _measure(tmp_path / "partial", applied=applied)

    assert content.channel_configs == (
        ChannelConfig("woofer", voltage_v=2.83),
        ChannelConfig(
            "tweeter", voltage_v=2.83, delay_ms=0.1, hpf=CrossoverConfig("highpass", "linkwitz_riley", 4, 2000.0)
        ),
    )
    assert [channel.applied for channel in content.measurement.channels] == [applied["woofer"], applied["tweeter"]]
    neutral_source = _source(content.channel_configs)
    reference = _project(_measure(tmp_path / "neutral", source=neutral_source))
    np.testing.assert_allclose(_project(content).response.horizontal_spl_db, reference.response.horizontal_spl_db)


def test_voltage_plays_no_role(tmp_path):
    loud = tuple(replace(channel, voltage_v=40.0) for channel in CHANNELS)

    quiet_projection = _project(_measure(tmp_path / "quiet"))
    loud_projection = _project(_measure(tmp_path / "loud", source=_source(loud)))

    np.testing.assert_allclose(loud_projection.response.horizontal_spl_db, quiet_projection.response.horizontal_spl_db)
    np.testing.assert_allclose(loud_projection.isobar.horizontal_db, quiet_projection.isobar.horizontal_db)


def test_deselected_channels_are_left_out_completely_and_source_details_are_kept(tmp_path):
    content = create_measurement(
        _source(),
        ["tweeter"],
        _frd_files(tmp_path),
        SnapshotStore(tmp_path / "store"),
        applied={"tweeter": ALL_SETTINGS},
        flat_target=FlatTarget(False, 5.0),
    )

    measurement = content.measurement
    assert [channel.name for channel in content.channel_configs] == ["tweeter"]
    assert measurement.source_name == "Crossover B"
    assert measurement.flat_target == FlatTarget(False, 5.0)
    assert len(measurement.channels[0].files) == 2 * ANGLES.size
    assert content.inputs is None and not content.compact
    projection = _project(content)
    assert projection.response.channel_on_axis_names.tolist() == ["tweeter"]


def test_rejected_files_are_not_kept(tmp_path):
    files = _frd_files(tmp_path)
    junk = tmp_path / "woofer notes.txt"
    junk.write_text("no plane token here\n")
    files["woofer"] = [*files["woofer"], junk]

    content = _measure(tmp_path, files=files)

    names = {ref.name for ref in content.measurement.channel("woofer").files}
    assert "woofer notes.txt" not in names and len(names) == 2 * ANGLES.size


def test_a_measured_angle_off_the_regular_grid_still_projects(tmp_path):
    paths = []
    for angle in (0.0, 7.5, 20.0, 45.0, 90.0):
        path = tmp_path / f"woofer hor {angle:g}.frd"
        path.write_text("\n".join(f"{f:.3f} {90.0 - 0.1 * angle:.3f} {-angle:.3f}" for f in FREQS))
        paths.append(path)

    content = create_measurement(
        _source(),
        ["woofer"],
        {"woofer": paths},
        SnapshotStore(tmp_path / "store"),
        applied={"woofer": ALL_SETTINGS},
        flat_target=FlatTarget(True, 0.0),
    )

    projection = _project(content, _options(0.0))
    assert np.all(np.isfinite(projection.isobar.horizontal_db))
    assert np.all(np.isfinite(projection.spinorama_planes.sound_power_db))


def test_the_flat_target_switch_can_be_changed_on_the_measurement_itself(tmp_path):
    content = _measure(tmp_path, flat_target=True)

    switched = with_flat_target_enabled(content, False)

    assert not switched.measurement.flat_target.enabled and content.measurement.flat_target.enabled
    plain = _project(_measure(tmp_path / "off", flat_target=False))
    np.testing.assert_allclose(_project(switched).isobar.horizontal_db, plain.isobar.horizontal_db)


def test_of_two_files_with_one_name_the_usable_one_is_kept_even_when_the_rejected_comes_first(tmp_path):
    rows = "\n".join(f"{f:.3f} 90 0" for f in FREQS)
    broken, usable = tmp_path / "a" / "woofer hor 0.frd", tmp_path / "b" / "woofer hor 0.frd"
    broken.parent.mkdir()
    usable.parent.mkdir()
    broken.write_text("not a measurement\n")
    usable.write_text(rows)
    store = SnapshotStore(tmp_path / "store")

    content = create_measurement(
        _source(),
        ["woofer"],
        {"woofer": [broken, usable]},
        store,
        applied={"woofer": ALL_SETTINGS},
        flat_target=FlatTarget(True, 0.0),
    )

    (ref,) = content.measurement.channel("woofer").files
    assert store.object_path(ref.sha256).read_text() == rows


def test_a_measurement_dataset_refuses_another_flat_target_in_channel_synthesis(tmp_path):
    dataset = _measure(tmp_path, flat_target=True, reference_angle=10.0).results["live_dataset"]

    dataset.set_channel_synthesis(CHANNELS, flat_target_enabled=True, flat_target_reference_angle_deg=10.0)

    with pytest.raises(ValueError, match="own flat target"):
        dataset.set_channel_synthesis(CHANNELS, flat_target_reference_angle_deg=0.0)
    with pytest.raises(ValueError, match="own flat target"):
        dataset.set_channel_synthesis(CHANNELS, flat_target_enabled=False)
    assert (dataset.flat_target_normalization_enabled, dataset.flat_target_reference_angle_deg) == (True, 10.0)


def test_channel_synthesis_with_the_project_angle_leaves_a_measurements_own_flat_target(tmp_path):
    from blab.measurements.synthesis import synthesize_channels

    dataset = _measure(tmp_path, reference_angle=10.0).results["live_dataset"]
    solve = _solve(flat_target=True)
    quieter = tuple(replace(channel, level_db=-6.0) for channel in CHANNELS)

    synthesize_channels(dataset, quieter, reference_angle_deg=0.0)
    synthesize_channels(solve, quieter, reference_angle_deg=0.0)

    assert dataset.channel_configs == quieter and dataset.flat_target_reference_angle_deg == 10.0
    assert solve.channel_configs == quieter and solve.flat_target_reference_angle_deg == 0.0


def test_the_projection_plan_uses_the_measurements_own_angle_and_a_raw_copy_only_with_a_flat_target(tmp_path):
    from blab.measurements.synthesis import measurement_projection

    normalized = _measure(tmp_path / "on", flat_target=True, reference_angle=20.0).results["live_dataset"]
    plain = _measure(tmp_path / "off", flat_target=False, reference_angle=20.0).results["live_dataset"]

    plan = measurement_projection(normalized, CHANNELS)
    assert plan.reference_angle_deg == 20.0
    assert plan.directivity.flat_target_normalization_enabled
    assert plan.raw is not None and not plan.raw.flat_target_normalization_enabled
    assert plan.directivity.results is not normalized.results and plan.raw.results is not normalized.results
    assert measurement_projection(plain, CHANNELS).raw is None


def test_a_measurement_finds_its_source_by_name_and_none_once_it_is_gone(tmp_path):
    from blab.snapshots.measurement import measurement_source

    source = _source()
    other = SnapshotEntry("Other", EntryKind.SNAPSHOT, WHEN, source.content)
    measurement = SnapshotEntry("Garage", EntryKind.MEASUREMENT, WHEN, _measure(tmp_path, source=source))

    assert measurement_source(measurement, [other, source, measurement]) is source
    assert measurement_source(measurement, [other, measurement]) is None


def test_a_measurement_feeds_the_directivity_plots_and_names_what_it_lacks_elsewhere():
    from blab.measurements.plots import feeds_plot, missing_data_message

    for plot_id in ("on_axis_frequency_response", "spinorama", "group_delay", "horizontal_isobar"):
        assert feeds_plot(plot_id) and missing_data_message("Garage", plot_id) is None
    assert not feeds_plot("acoustic_impedance")
    assert missing_data_message("Garage", "max_spl") == "Measurement 'Garage' has no maximum SPL data"


def test_a_measurement_carries_each_channels_bulk_delay_and_a_solve_none(tmp_path):
    measured = _measure(tmp_path).results["live_dataset"]
    solve = _solve(flat_target=False)

    np.testing.assert_allclose([measured.bulk_delay_s(name) for name in NAMES], [0.0, 0.0002], atol=2e-5)
    assert [solve.bulk_delay_s(name) for name in NAMES] == [0.0, 0.0]


def test_group_delay_of_a_measurement_with_several_milliseconds_of_delay_includes_it_without_phase_jumps(tmp_path):
    # The tweeter's dense files hold 3 ms more delay, resampled onto the woofer's coarser points.
    files = _frd_files(
        tmp_path / "files",
        freqs={"tweeter": np.linspace(FREQS[0], FREQS[-1], 4000)},
        delay_s={"tweeter": 0.003},
    )
    delayed = _project(_measure(tmp_path, files=files))
    later_tweeter = (CHANNELS[0], replace(CHANNELS[1], delay_ms=CHANNELS[1].delay_ms + 3.0))
    solve = ResultProjectionService().prepare(_solve(flat_target=False), later_tweeter, _options())

    np.testing.assert_allclose(
        delayed.group_delay.group_delay_ms, solve.group_delay.group_delay_ms, atol=1e-2, equal_nan=True
    )


def test_a_measurement_from_dense_delayed_files_matches_the_known_solve_on_its_log_grid(tmp_path):
    # Dense linear exports, denser than the log grid everywhere, holding several milliseconds of time of flight,
    # different per channel.
    dense = np.linspace(FREQS[0], FREQS[-1], 6000)
    delay_s = {"woofer": 0.0025, "tweeter": 0.0032}
    files = _frd_files(tmp_path / "files", freqs=dict.fromkeys(NAMES, dense), delay_s=delay_s)
    measurement = _measure(tmp_path, files=files)
    grid = measurement.results["live_dataset"].solved_frequencies.astype(np.float64)
    later = tuple(replace(channel, delay_ms=channel.delay_ms + 1e3 * delay_s[channel.name]) for channel in CHANNELS)
    options = replace(_options(), octave_smoothing=24)

    measured = _project(measurement, options)
    corrected = ResultProjectionService().prepare(_solve(flat_target=True, freqs=grid, channels=later), later, options)
    uncorrected = ResultProjectionService().prepare(
        _solve(flat_target=False, freqs=grid, channels=later), later, options
    )

    assert 500 <= grid.size <= 520
    np.testing.assert_allclose(np.diff(np.log2(grid)), 1.0 / 96.0, rtol=1e-3)
    np.testing.assert_allclose(measured.isobar.horizontal_db, corrected.isobar.horizontal_db, atol=0.02)
    np.testing.assert_allclose(measured.isobar.vertical_db, corrected.isobar.vertical_db, atol=0.02)
    for field in ("on_axis_db", "listening_window_db", "early_reflections_db", "sound_power_db"):
        np.testing.assert_allclose(
            getattr(measured.spinorama_planes, field), getattr(corrected.spinorama_planes, field), atol=0.02
        )
    # The channel Sum through the crossover, and each channel.
    np.testing.assert_allclose(measured.response.horizontal_spl_db, uncorrected.response.horizontal_spl_db, atol=0.02)
    np.testing.assert_allclose(
        measured.response.channel_on_axis_spl_db, uncorrected.response.channel_on_axis_spl_db, atol=0.02
    )
    np.testing.assert_allclose(measured.response.on_axis_phase_deg, uncorrected.response.on_axis_phase_deg, atol=0.5)
    np.testing.assert_allclose(
        measured.group_delay.group_delay_ms, uncorrected.group_delay.group_delay_ms, atol=1e-2, equal_nan=True
    )


def test_a_measurement_from_a_60000_point_source_holds_at_most_about_1000_frequencies(tmp_path):
    # A REW export's linear points: counted, not timed. 20 Hz to 20 kHz on the log grid is 958 points.
    freqs = np.linspace(20.0, 20000.0, 60000)
    path = tmp_path / "woofer hor 0.txt"
    path.write_text("\n".join(f"{f:.4f} {85.0 + np.sin(f / 500.0):.4f} {-0.36 * f % 360.0 - 180.0:.4f}" for f in freqs))

    content = create_measurement(
        _source(),
        ["woofer"],
        {"woofer": [path]},
        SnapshotStore(tmp_path / "store"),
        applied={"woofer": ALL_SETTINGS},
        flat_target=FlatTarget(False, 0.0),
    )

    assert content.results["live_dataset"].solved_count <= 1000
