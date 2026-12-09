"""Typed presentation projections for live solve results."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from blab.config import ChannelConfig
from blab.interface_radiation import InterfaceRadiationDataset
from blab.live import (
    AcousticLoadImpedanceDataset,
    ElectricalImpedanceDataset,
    InterfaceVelocityDataset,
    LiveSolveDataset,
    TransducerMotionDataset,
)
from blab.max_spl import MaxSplLimit
from blab.measurements.synthesis import MeasurementDataset, measurement_projection, synthesize_channels
from blab.polar_channels import PolarChannelBasis, finite_pressure_spl
from blab.postprocess import PrepConfig, _normalize_plane_to_reference_angle, prepare_visualization_data_from_arrays
from blab.spinorama import SpinoramaCurves, compute_spinorama_from_planes


@dataclass(frozen=True)
class ProjectionOptions:
    angle_samples: int
    freq_samples: int
    octave_smoothing: int | float | None
    horizontal_reference_angle_deg: float
    vertical_reference_angle_deg: float
    spin_horizontal_reference_angle_deg: float
    spin_vertical_reference_angle_deg: float
    min_db: float
    max_db: float
    #: The project's flat-target switch for a solve; None keeps the dataset's own. A Measurement keeps its own.
    flat_target_enabled: bool | None = None


@dataclass(frozen=True)
class IsobarProjection:
    freq_hz: np.ndarray
    angle_deg: np.ndarray
    horizontal_db: np.ndarray
    vertical_db: np.ndarray
    clip_min_db: float
    clip_max_db: float
    channel_basis: PolarChannelBasis | None = None
    prep_config: PrepConfig | None = None

    def select_channels(self, selected: frozenset[str]) -> IsobarProjection | None:
        """Rebuild only the isobars; other response projections keep the full system."""
        basis = self.channel_basis
        if basis is None or self.prep_config is None:
            return self
        if not selected.intersection(basis.names):
            return None
        if (
            selected.issuperset(basis.names)
            and np.all(np.isfinite(self.horizontal_db))
            and np.all(np.isfinite(self.vertical_db))
        ):
            return self
        horizontal, vertical = basis.sum(selected)
        cfg = self.prep_config
        planes = []
        for pressure, reference in ((horizontal, cfg.hor_ref_angle), (vertical, cfg.vert_ref_angle)):
            values = finite_pressure_spl(pressure)
            values = _normalize_plane_to_reference_angle(values.T, basis.angle_deg, reference).T
            values[np.all(np.abs(pressure) <= 1e-12, axis=1)] = cfg.min_db
            planes.append(values)
        arrays = prepare_visualization_data_from_arrays(
            freq_hz=basis.freq_hz,
            polar_angle_deg=basis.angle_deg,
            horizontal_spl_norm_db=planes[0],
            vertical_spl_norm_db=planes[1],
            impedance_freq_hz=basis.freq_hz,
            impedance_radiator_names=np.asarray([]),
            impedance_real=np.empty((0, basis.freq_hz.size)),
            impedance_imag=np.empty((0, basis.freq_hz.size)),
            cfg=replace(cfg, normalize_polar=False),
        )
        return IsobarProjection(
            arrays["isobar_freq_hz"],
            arrays["isobar_angle_deg"],
            arrays["horizontal_isobar_db"],
            arrays["vertical_isobar_db"],
            float(arrays["clip_min_db"]),
            float(arrays["clip_max_db"]),
        )

    def snapshot(self) -> IsobarProjection:
        return IsobarProjection(
            freq_hz=np.asarray(self.freq_hz).copy(),
            angle_deg=np.asarray(self.angle_deg).copy(),
            horizontal_db=np.asarray(self.horizontal_db).copy(),
            vertical_db=np.asarray(self.vertical_db).copy(),
            clip_min_db=self.clip_min_db,
            clip_max_db=self.clip_max_db,
            channel_basis=None if self.channel_basis is None else self.channel_basis.snapshot(),
            prep_config=None if self.prep_config is None else replace(self.prep_config),
        )


@dataclass(frozen=True)
class ImpedanceProjection:
    freq_hz: np.ndarray
    radiator_names: np.ndarray
    real: np.ndarray
    imaginary: np.ndarray

    def snapshot(self) -> ImpedanceProjection:
        return ImpedanceProjection(
            freq_hz=np.asarray(self.freq_hz).copy(),
            radiator_names=np.asarray(self.radiator_names).copy(),
            real=np.asarray(self.real).copy(),
            imaginary=np.asarray(self.imaginary).copy(),
        )


@dataclass(frozen=True)
class PolarResponseProjection:
    freq_hz: np.ndarray
    angle_deg: np.ndarray
    horizontal_spl_db: np.ndarray
    vertical_spl_db: np.ndarray
    channel_on_axis_names: np.ndarray | None
    channel_on_axis_spl_db: np.ndarray | None
    on_axis_phase_deg: np.ndarray | None
    channel_on_axis_phase_deg: np.ndarray | None
    spin_horizontal_reference_angle_deg: float
    spin_vertical_reference_angle_deg: float

    def snapshot(self) -> PolarResponseProjection:
        return PolarResponseProjection(
            freq_hz=np.asarray(self.freq_hz).copy(),
            angle_deg=np.asarray(self.angle_deg).copy(),
            horizontal_spl_db=np.asarray(self.horizontal_spl_db).copy(),
            vertical_spl_db=np.asarray(self.vertical_spl_db).copy(),
            channel_on_axis_names=(
                None if self.channel_on_axis_names is None else np.asarray(self.channel_on_axis_names).copy()
            ),
            channel_on_axis_spl_db=(
                None if self.channel_on_axis_spl_db is None else np.asarray(self.channel_on_axis_spl_db).copy()
            ),
            on_axis_phase_deg=(None if self.on_axis_phase_deg is None else np.asarray(self.on_axis_phase_deg).copy()),
            channel_on_axis_phase_deg=(
                None if self.channel_on_axis_phase_deg is None else np.asarray(self.channel_on_axis_phase_deg).copy()
            ),
            spin_horizontal_reference_angle_deg=self.spin_horizontal_reference_angle_deg,
            spin_vertical_reference_angle_deg=self.spin_vertical_reference_angle_deg,
        )


@dataclass(frozen=True)
class ExcursionProjection:
    freq_hz: np.ndarray
    transducer_names: np.ndarray
    excursion_mm: np.ndarray

    def snapshot(self) -> ExcursionProjection:
        return ExcursionProjection(
            freq_hz=np.asarray(self.freq_hz).copy(),
            transducer_names=np.asarray(self.transducer_names).copy(),
            excursion_mm=np.asarray(self.excursion_mm).copy(),
        )


@dataclass(frozen=True)
class FrequencyTraceProjection:
    freq_hz: np.ndarray
    trace_names: np.ndarray
    values: np.ndarray

    def snapshot(self) -> FrequencyTraceProjection:
        return FrequencyTraceProjection(self.freq_hz.copy(), self.trace_names.copy(), self.values.copy())


@dataclass(frozen=True)
class ElectricalImpedanceProjection:
    freq_hz: np.ndarray
    channel_names: np.ndarray
    magnitude_ohm: np.ndarray
    phase_deg: np.ndarray

    def snapshot(self) -> ElectricalImpedanceProjection:
        return ElectricalImpedanceProjection(
            freq_hz=np.asarray(self.freq_hz).copy(),
            channel_names=np.asarray(self.channel_names).copy(),
            magnitude_ohm=np.asarray(self.magnitude_ohm).copy(),
            phase_deg=np.asarray(self.phase_deg).copy(),
        )


@dataclass(frozen=True)
class GroupDelayProjection:
    freq_hz: np.ndarray
    trace_names: np.ndarray
    group_delay_ms: np.ndarray

    def snapshot(self) -> GroupDelayProjection:
        return GroupDelayProjection(
            freq_hz=np.asarray(self.freq_hz).copy(),
            trace_names=np.asarray(self.trace_names).copy(),
            group_delay_ms=np.asarray(self.group_delay_ms).copy(),
        )


@dataclass(frozen=True)
class MaxSplProjection:
    freq_hz: np.ndarray
    channel_names: np.ndarray
    spl_db: np.ndarray

    def snapshot(self) -> MaxSplProjection:
        return MaxSplProjection(
            freq_hz=np.asarray(self.freq_hz).copy(),
            channel_names=np.asarray(self.channel_names).copy(),
            spl_db=np.asarray(self.spl_db).copy(),
        )


@dataclass(frozen=True)
class VisualizationProjection:
    isobar: IsobarProjection | None
    impedance: ImpedanceProjection | None
    response: PolarResponseProjection | None
    excursion: ExcursionProjection | None = None
    electrical_impedance: ElectricalImpedanceProjection | None = None
    group_delay: GroupDelayProjection | None = None
    max_spl: MaxSplProjection | None = None
    spinorama_planes: SpinoramaCurves | None = None
    spinorama_spherical: SpinoramaCurves | None = None
    real_input_power: FrequencyTraceProjection | None = None
    interface_velocity: FrequencyTraceProjection | None = None
    interface_radiation: FrequencyTraceProjection | None = None

    def snapshot(self) -> VisualizationProjection:
        return VisualizationProjection(
            isobar=None if self.isobar is None else self.isobar.snapshot(),
            impedance=None if self.impedance is None else self.impedance.snapshot(),
            response=None if self.response is None else self.response.snapshot(),
            excursion=None if self.excursion is None else self.excursion.snapshot(),
            electrical_impedance=(None if self.electrical_impedance is None else self.electrical_impedance.snapshot()),
            real_input_power=None if self.real_input_power is None else self.real_input_power.snapshot(),
            interface_velocity=None if self.interface_velocity is None else self.interface_velocity.snapshot(),
            interface_radiation=None if self.interface_radiation is None else self.interface_radiation.snapshot(),
            group_delay=None if self.group_delay is None else self.group_delay.snapshot(),
            max_spl=None if self.max_spl is None else self.max_spl.snapshot(),
            spinorama_planes=_snapshot_spinorama_curves(self.spinorama_planes),
            spinorama_spherical=_snapshot_spinorama_curves(self.spinorama_spherical),
        )


class ResultProjectionService:
    """Project solve-domain results into view-specific, typed array models."""

    def prepare(
        self,
        dataset: LiveSolveDataset,
        channels: tuple[ChannelConfig, ...],
        options: ProjectionOptions,
        transducer_motion: TransducerMotionDataset | None = None,
        electrical_impedance: ElectricalImpedanceDataset | None = None,
        acoustic_load_impedance: AcousticLoadImpedanceDataset | None = None,
        max_spl_limits: dict[str, MaxSplLimit] | None = None,
        voltage_channel_names: frozenset[str] = frozenset(),
        interface_velocity: InterfaceVelocityDataset | None = None,
        interface_radiation: InterfaceRadiationDataset | None = None,
    ) -> VisualizationProjection | None:
        if isinstance(dataset, MeasurementDataset):
            return self._prepare_measurement(dataset, channels, options)
        return self._prepare_solve(
            dataset,
            channels,
            options,
            transducer_motion,
            electrical_impedance,
            acoustic_load_impedance,
            max_spl_limits,
            voltage_channel_names,
            interface_velocity,
            interface_radiation,
        )

    def _prepare_solve(
        self,
        dataset: LiveSolveDataset,
        channels: tuple[ChannelConfig, ...],
        options: ProjectionOptions,
        transducer_motion: TransducerMotionDataset | None = None,
        electrical_impedance: ElectricalImpedanceDataset | None = None,
        acoustic_load_impedance: AcousticLoadImpedanceDataset | None = None,
        max_spl_limits: dict[str, MaxSplLimit] | None = None,
        voltage_channel_names: frozenset[str] = frozenset(),
        interface_velocity: InterfaceVelocityDataset | None = None,
        interface_radiation: InterfaceRadiationDataset | None = None,
    ) -> VisualizationProjection | None:
        synthesize_channels(
            dataset,
            channels,
            reference_angle_deg=options.horizontal_reference_angle_deg,
            flat_target_enabled=options.flat_target_enabled,
        )
        excursion = None
        if transducer_motion is not None:
            excursion_arrays = transducer_motion.as_excursion_arrays(dataset)
            if excursion_arrays is not None:
                excursion = ExcursionProjection(*excursion_arrays)
        electrical_projection = None
        if electrical_impedance is not None:
            electrical_arrays = electrical_impedance.as_impedance_arrays()
            if electrical_arrays is not None:
                electrical_projection = ElectricalImpedanceProjection(*electrical_arrays)
        power_arrays = None if electrical_impedance is None else electrical_impedance.as_power_arrays(dataset)
        power_projection = None if power_arrays is None else FrequencyTraceProjection(*power_arrays)
        velocity_arrays = None if interface_velocity is None else interface_velocity.as_velocity_arrays(dataset)
        velocity_projection = None if velocity_arrays is None else FrequencyTraceProjection(*velocity_arrays)
        radiation_arrays = None if interface_radiation is None else interface_radiation.as_spl_arrays(dataset)
        radiation_projection = None if radiation_arrays is None else FrequencyTraceProjection(*radiation_arrays)
        # Interior solves have no polar samples, but retain electrical and motion data.
        if dataset.polar_angle_deg.size == 0:
            if excursion is None and electrical_projection is None:
                return None
            return VisualizationProjection(
                isobar=None,
                impedance=None,
                response=None,
                excursion=excursion,
                electrical_impedance=electrical_projection,
                real_input_power=power_projection,
                interface_velocity=velocity_projection,
                interface_radiation=radiation_projection,
            )
        arrays = dataset.as_visualization_dataset(
            PrepConfig(
                angle_samples=options.angle_samples,
                freq_samples=options.freq_samples,
                octave_smoothing=options.octave_smoothing,
                hor_ref_angle=options.horizontal_reference_angle_deg,
                vert_ref_angle=options.vertical_reference_angle_deg,
                spin_hor_ref_angle=options.spin_horizontal_reference_angle_deg,
                spin_vert_ref_angle=options.spin_vertical_reference_angle_deg,
                min_db=options.min_db,
                max_db=options.max_db,
                normalize_polar=True,
                auto_db_span=False,
            )
        )
        if arrays is None:
            return None
        group_delay_projection = None
        group_delay_arrays = dataset.as_group_delay_arrays()
        if group_delay_arrays is not None:
            group_delay_projection = GroupDelayProjection(*group_delay_arrays)
        max_spl_projection = None
        if transducer_motion is not None and max_spl_limits is not None:
            max_spl_arrays = transducer_motion.as_max_spl_arrays(
                dataset,
                max_spl_limits,
                voltage_channel_names,
            )
            if max_spl_arrays is not None:
                max_spl_projection = MaxSplProjection(*max_spl_arrays)
        impedance_projection = ImpedanceProjection(
            freq_hz=arrays["impedance_freq_hz"],
            radiator_names=arrays["impedance_radiator_names"],
            real=arrays["impedance_real"],
            imaginary=arrays["impedance_imag"],
        )
        if acoustic_load_impedance is not None:
            acoustic_load_arrays = acoustic_load_impedance.as_impedance_arrays()
            if acoustic_load_arrays is not None:
                impedance_projection = ImpedanceProjection(*acoustic_load_arrays)
        spinorama_options = {
            "horizontal_reference_angle_deg": options.spin_horizontal_reference_angle_deg,
            "vertical_reference_angle_deg": options.spin_vertical_reference_angle_deg,
        }
        spinorama_planes = compute_spinorama_from_planes(
            arrays["freq_hz"],
            arrays["polar_angle_deg"],
            arrays["horizontal_spl_db"],
            arrays["vertical_spl_db"],
            **spinorama_options,
        )
        spinorama_spherical = None
        sphere = dataset.as_balloon_raw_bundle()
        if sphere is not None:
            sphere_freqs = np.asarray(sphere.get("freq_hz"), dtype=np.float32)
            sphere_spl = np.asarray(sphere.get("spl_norm"), dtype=np.float32)
            if sphere_freqs.shape == arrays["freq_hz"].shape and np.allclose(sphere_freqs, arrays["freq_hz"]):
                spinorama_spherical = compute_spinorama_from_planes(
                    arrays["freq_hz"],
                    arrays["polar_angle_deg"],
                    arrays["horizontal_spl_db"],
                    arrays["vertical_spl_db"],
                    spherical_spl_relative_db=sphere_spl,
                    use_native_plane_resolution=True,
                    **spinorama_options,
                )
        return VisualizationProjection(
            isobar=IsobarProjection(
                freq_hz=arrays["isobar_freq_hz"],
                angle_deg=arrays["isobar_angle_deg"],
                horizontal_db=arrays["horizontal_isobar_db"],
                vertical_db=arrays["vertical_isobar_db"],
                clip_min_db=float(arrays["clip_min_db"]),
                clip_max_db=float(arrays["clip_max_db"]),
                channel_basis=dataset.polar_channel_basis(),
                prep_config=PrepConfig(
                    angle_samples=options.angle_samples,
                    freq_samples=options.freq_samples,
                    octave_smoothing=options.octave_smoothing,
                    hor_ref_angle=options.horizontal_reference_angle_deg,
                    vert_ref_angle=options.vertical_reference_angle_deg,
                    min_db=options.min_db,
                    max_db=options.max_db,
                ),
            ),
            impedance=impedance_projection,
            response=PolarResponseProjection(
                freq_hz=arrays["freq_hz"],
                angle_deg=arrays["polar_angle_deg"],
                horizontal_spl_db=arrays["horizontal_spl_db"],
                vertical_spl_db=arrays["vertical_spl_db"],
                channel_on_axis_names=arrays.get("channel_on_axis_names"),
                channel_on_axis_spl_db=arrays.get("channel_on_axis_spl_db"),
                on_axis_phase_deg=arrays.get("on_axis_phase_deg"),
                channel_on_axis_phase_deg=arrays.get("channel_on_axis_phase_deg"),
                spin_horizontal_reference_angle_deg=float(arrays["spin_horizontal_reference_angle_deg"]),
                spin_vertical_reference_angle_deg=float(arrays["spin_vertical_reference_angle_deg"]),
            ),
            excursion=excursion,
            electrical_impedance=electrical_projection,
            real_input_power=power_projection,
            interface_velocity=velocity_projection,
            interface_radiation=radiation_projection,
            group_delay=group_delay_projection,
            max_spl=max_spl_projection,
            spinorama_planes=spinorama_planes,
            spinorama_spherical=spinorama_spherical,
        )

    def _prepare_measurement(
        self, dataset: MeasurementDataset, channels: tuple[ChannelConfig, ...], options: ProjectionOptions
    ) -> VisualizationProjection | None:
        """Project measured data: its own flat target feeds spinorama and Isobars; on-axis and group delay are raw.

        Measurements have no impedance, sphere, motion or electrical data. The horizontal Isobar is normalized to
        the Measurement's own reference angle, as a solve's is to the flat-target angle (the preference).
        """
        plan = measurement_projection(dataset, channels)
        options = replace(options, horizontal_reference_angle_deg=plan.reference_angle_deg)
        directivity = self._prepare_solve(plan.directivity, channels, options)
        raw = directivity if plan.raw is None else self._prepare_solve(plan.raw, channels, options)
        if directivity is None or raw is None:
            return None
        return VisualizationProjection(
            isobar=directivity.isobar,
            impedance=None,
            response=raw.response,
            group_delay=raw.group_delay,
            spinorama_planes=directivity.spinorama_planes,
        )


def _snapshot_spinorama_curves(curves: SpinoramaCurves | None) -> SpinoramaCurves | None:
    if curves is None:
        return None
    return SpinoramaCurves(
        freq_hz=np.asarray(curves.freq_hz).copy(),
        on_axis_db=np.asarray(curves.on_axis_db).copy(),
        listening_window_db=np.asarray(curves.listening_window_db).copy(),
        early_reflections_db=np.asarray(curves.early_reflections_db).copy(),
        sound_power_db=np.asarray(curves.sound_power_db).copy(),
        estimated_in_room_db=np.asarray(curves.estimated_in_room_db).copy(),
        early_reflections_di_db=np.asarray(curves.early_reflections_di_db).copy(),
        sound_power_di_db=np.asarray(curves.sound_power_di_db).copy(),
        sound_power_di_label=curves.sound_power_di_label,
    )
