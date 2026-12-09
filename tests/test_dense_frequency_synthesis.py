"""A Measurement holds tens of thousands of frequencies: its plot data is computed per channel, not per frequency.

Making a REW-exported Measurement Main designed two Butterworth filters per frequency and channel and froze the
GUI for minutes. These tests pin the vectorized paths to the per-frequency results they replace.
"""

import numpy as np
import pytest
from scipy import signal

import blab.channel_synthesis as channel_synthesis
from blab.channel_synthesis import (
    channel_drive,
    channel_drives,
    complex_reference_pressure,
    complex_reference_pressures,
)
from blab.config import ChannelConfig, CrossoverConfig
from blab.measurements.synthesis import MeasurementDataset
from blab.postprocess import _fractional_octave_smooth
from blab.row_interpolation import interp_rows
from blab.solvers.base import FrequencyResult
from blab.spinorama import _PlaneSampler
from blab.ui.result_projection import ProjectionOptions, ResultProjectionService

ANGLES = np.arange(-180.0, 181.0, 10.0)
CHANNELS = (
    ChannelConfig("woofer", level_db=-2.0, lpf=CrossoverConfig("lowpass", "linkwitz_riley", 4, 2000.0)),
    ChannelConfig(
        "tweeter",
        level_db=-3.0,
        polarity=-1,
        delay_ms=0.1,
        hpf=CrossoverConfig("highpass", "butterworth", 3, 2000.0),
    ),
)


def _dense_measurement(freq_count: int = 2000) -> MeasurementDataset:
    """A Measurement on a fine linear grid, like a REW export resampled onto its 0° file."""
    freqs = np.linspace(20.0, 20000.0, freq_count)
    theta = np.deg2rad(ANGLES)
    names = np.asarray([channel.name for channel in CHANNELS])
    dataset = MeasurementDataset(
        ANGLES.copy(),
        radiator_names=np.asarray([], dtype=str),
        channel_configs=CHANNELS,
        flat_target_normalization_enabled=True,
        flat_target_reference_angle_deg=0.0,
        polar_observation_distance_m=0.0,
    )
    for freq in freqs:
        basis = np.stack(
            [
                (0.4 + 0.1 * channel)
                / (1.0 + (freq / (3000.0 * (1 + channel))) ** 2 * np.sin(theta / 2.0) ** 2)
                * np.exp(-2j * np.pi * freq * 0.0003 * (1.0 - np.cos(theta)))
                for channel in range(len(CHANNELS))
            ]
        ).astype(np.complex64)
        zeros = np.zeros(ANGLES.size, dtype=np.float32)
        dataset.add(
            FrequencyResult(
                float(freq),
                zeros,
                zeros,
                np.zeros((0, 2)),
                channel_names=names,
                horizontal_pressure=basis,
                vertical_pressure=basis,
            )
        )
    return dataset


def test_a_dense_measurement_designs_each_crossover_once_not_per_frequency(monkeypatch):
    designs = []
    real_butter = signal.butter

    def counting_butter(*args, **kwargs):
        designs.append(args)
        return real_butter(*args, **kwargs)

    monkeypatch.setattr(channel_synthesis.signal, "butter", counting_butter)
    dataset = _dense_measurement()
    options = ProjectionOptions(250, 500, 24, 0.0, 0.0, 0.0, 0.0, -30.0, 0.0)

    assert dataset.as_group_delay_arrays() is not None  # the GUI asks this on every Main switch
    assert ResultProjectionService().prepare(dataset.copied(), CHANNELS, options) is not None

    # One design per crossover and dataset copy; per frequency it was thousands.
    assert len(designs) < 20


def test_cached_drives_follow_a_channel_edit():
    dataset = _dense_measurement(200)
    result = dataset.ordered_results()[57]
    before = dataset.channel_basis_weights(result)

    edited = (
        ChannelConfig("woofer", level_db=4.0, lpf=CrossoverConfig("lowpass", "linkwitz_riley", 2, 800.0)),
        CHANNELS[1],
    )
    dataset.set_channel_synthesis(edited)
    after = dataset.channel_basis_weights(result)

    assert after[1] == before[1]
    assert after[0] != before[0]
    ratio = after[0] / before[0]
    expected = channel_drive(edited[0], result.freq_hz) / channel_drive(CHANNELS[0], result.freq_hz)
    assert ratio == pytest.approx(expected, rel=1e-5)


@pytest.mark.parametrize(
    "channel",
    [
        ChannelConfig("plain"),
        ChannelConfig("delayed", level_db=-6.0, polarity=-1, delay_ms=0.37),
        ChannelConfig("lr4", hpf=CrossoverConfig("highpass", "linkwitz_riley", 4, 300.0)),
        ChannelConfig(
            "band",
            hpf=CrossoverConfig("highpass", "butterworth", 2, 500.0),
            lpf=CrossoverConfig("lowpass", "butterworth", 3, 4000.0),
        ),
    ],
)
def test_channel_drives_equal_one_filter_evaluation_per_frequency(channel):
    freqs = np.geomspace(10.0, 30000.0, 97)

    def reference(freq):
        response = 10.0 ** (channel.level_db / 20.0) * channel.polarity
        response *= np.exp(-2j * np.pi * freq * channel.delay_ms / 1000.0)
        for crossover in (channel.hpf, channel.lpf):
            if crossover.type == "none":
                continue
            lr = crossover.filter == "linkwitz_riley"
            b, a = signal.butter(
                crossover.order // 2 if lr else crossover.order,
                2.0 * np.pi * crossover.frequency_hz,
                btype=crossover.type,
                analog=True,
            )
            section = signal.freqs(b, a, worN=[2.0 * np.pi * freq])[1][0]
            response *= section * section if lr else section
        return response

    expected = np.asarray([reference(freq) for freq in freqs])
    np.testing.assert_allclose(channel_drives(channel, freqs), expected, rtol=1e-12, atol=1e-15)
    assert channel_drive(channel, freqs[40]) == channel_drives(channel, freqs)[40]


def test_interp_rows_is_np_interp_per_row():
    rng = np.random.default_rng(0)
    xp = np.sort(rng.uniform(-200.0, 200.0, 40))
    fp = rng.normal(size=(60, xp.size))
    fp[3, 5] = np.nan
    fp[7] = np.inf
    for x in [*rng.uniform(-250.0, 250.0, 300), *xp, -1e9, 1e9]:
        expected = np.asarray([np.interp(x, xp, row) for row in fp])
        np.testing.assert_array_equal(interp_rows(float(x), xp, fp), expected)


@pytest.mark.parametrize(
    "angles",
    [np.arange(-180.0, 181.0, 5.0), np.arange(-180.0, 180.0, 7.5), np.arange(0.0, 181.0, 10.0), np.asarray([0.0])],
)
def test_complex_reference_pressures_equal_the_scalar_reference(angles):
    rng = np.random.default_rng(1)
    values = (rng.normal(size=(30, angles.size)) + 1j * rng.normal(size=(30, angles.size))).astype(np.complex64)
    for reference_angle in [*rng.uniform(-400.0, 400.0, 20), 0.0, 180.0, -180.0]:
        expected = [complex_reference_pressure(row, angles, reference_angle) for row in values]
        np.testing.assert_array_equal(complex_reference_pressures(values, angles, reference_angle), expected)


@pytest.mark.parametrize("periodic", [True, False])
def test_plane_sampler_equals_np_interp_over_its_periodic_extension(periodic):
    rng = np.random.default_rng(2)
    angles = np.arange(-180.0, 181.0, 10.0) if periodic else np.arange(0.0, 181.0, 10.0)
    spl = rng.normal(size=(50, angles.size)).astype(np.float32)
    sampler = _PlaneSampler(angles, spl)
    for angle in [*rng.uniform(-400.0, 400.0, 100), *angles]:
        if periodic:
            wrapped = ((angle + 180.0) % 360.0) - 180.0
            xp = np.concatenate((sampler.angles_deg - 360.0, sampler.angles_deg, sampler.angles_deg + 360.0))
            fp = np.concatenate((sampler.spl_db,) * 3, axis=1)
        else:
            wrapped, xp, fp = angle, sampler.angles_deg, sampler.spl_db
        expected = np.asarray([np.interp(wrapped, xp, row) for row in fp])
        np.testing.assert_array_equal(sampler.at(angle), expected)


@pytest.mark.parametrize("fraction", [1, 3, 6, 24, 48, 2.5])
@pytest.mark.parametrize(
    "freqs",
    [
        np.linspace(20.0, 20000.0, 1500),
        np.geomspace(20.0, 20000.0, 400),
        np.unique(np.random.default_rng(3).uniform(5.0, 24000.0, 900)),
    ],
    ids=["linear", "log", "uneven"],
)
def test_fractional_octave_smoothing_averages_the_same_band_as_the_mask(freqs, fraction):
    spl = np.random.default_rng(4).normal(80.0, 10.0, size=(4, freqs.size))
    log2 = np.log2(freqs)
    half_band = 1.0 / (2.0 * fraction)
    expected = np.stack(
        [np.mean(spl[:, np.abs(log2 - log2[i]) <= half_band], axis=1) for i in range(freqs.size)], axis=1
    )
    np.testing.assert_allclose(_fractional_octave_smooth(spl, freqs, fraction), expected, rtol=0.0, atol=1e-9)
