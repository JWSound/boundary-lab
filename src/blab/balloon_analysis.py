"""Qt-free radar, isobar, and forward beam analysis of spherical results."""

from __future__ import annotations

import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.optimize import minimize_scalar
from scipy.spatial import Delaunay

from blab.balloon import BalloonSurfaceSampler
from blab.postprocess import _fractional_octave_smooth, _interpolate_isobar_heatmap

WAVEFRONT_LEVEL_DB = -6.0
WAVEFRONT_RAY_COUNT = 145
WAVEFRONT_RAY_SAMPLES = 181
WAVEFRONT_MAX_FRONT_ANGLE_DEG = 89.0
_WAVEFRONT_RAY_SAMPLE_CACHE: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None


def _normalize_signed_angle(angle_deg: np.ndarray) -> np.ndarray:
    angle = (np.asarray(angle_deg, dtype=float) + 180.0) % 360.0 - 180.0
    angle[np.isclose(angle, -180.0)] = 180.0
    angle[np.isclose(angle, 0.0)] = 0.0
    return angle


def _balloon_isobar_slice(
    prepared: dict[str, np.ndarray],
    azimuth_deg: float,
    *,
    sampler: BalloonSurfaceSampler | None = None,
    clip_min_db: float | None = None,
    angle_samples: int | None = None,
    freq_samples: int | None = None,
    octave_smoothing: int | float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    freqs_hz, angles_deg, values_db = _balloon_raw_slice(prepared, azimuth_deg, sampler=sampler)
    values_db = _fractional_octave_smooth(values_db.astype(float, copy=False), freqs_hz.astype(float), octave_smoothing)
    if clip_min_db is not None:
        values_db = np.maximum(values_db, float(clip_min_db))
    angles_deg, freqs_hz, values_db = _interpolate_isobar_heatmap(
        angles_deg.astype(float, copy=False),
        freqs_hz.astype(float, copy=False),
        values_db,
        angle_samples,
        freq_samples,
        float(clip_min_db) if clip_min_db is not None else float(np.nanmin(values_db)),
    )
    return (
        freqs_hz.astype(np.float32, copy=False),
        angles_deg.astype(np.float32, copy=False),
        values_db.astype(np.float32, copy=False),
    )


def _balloon_radar_slice(
    prepared: dict[str, np.ndarray],
    frequency_index: int,
    azimuth_deg: float,
    *,
    sampler: BalloonSurfaceSampler | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    freqs_hz, angles_deg, values_db = _balloon_raw_slice(prepared, azimuth_deg, sampler=sampler)
    del freqs_hz
    index = int(np.clip(frequency_index, 0, values_db.shape[1] - 1))
    return angles_deg, values_db[:, index].astype(np.float32, copy=False)


def _balloon_raw_slice(
    prepared: dict[str, np.ndarray],
    azimuth_deg: float,
    *,
    sampler: BalloonSurfaceSampler | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    freqs_hz = np.asarray(prepared["freq_hz"], dtype=np.float32)
    spl = np.asarray(prepared["balloon_surface_spl"], dtype=np.float32)
    directions = np.asarray(prepared["directions_xyz"], dtype=np.float32)
    triangles = np.asarray(prepared["triangle_indices"], dtype=np.int32)
    if spl.ndim != 2 or spl.shape != (freqs_hz.size, directions.shape[0]):
        raise ValueError("Prepared balloon SPL must have shape (frequency, point).")
    active_sampler = sampler or BalloonSurfaceSampler(directions, triangles)
    angles_rad, query_directions = _balloon_slice_query_directions(directions.shape[0], azimuth_deg)
    values_db = active_sampler.interpolate(spl, query_directions).T.astype(np.float32, copy=False)
    angles_deg = np.rad2deg(angles_rad).astype(np.float32, copy=False)
    return freqs_hz, angles_deg, values_db


def _balloon_slice_query_directions(point_count: int, azimuth_deg: float) -> tuple[np.ndarray, np.ndarray]:
    approximate_spacing = np.sqrt((4.0 * np.pi) / max(int(point_count), 1))
    half_count = max(2, int(np.ceil(np.pi / approximate_spacing)))
    signed_angles = np.linspace(-np.pi, np.pi, 2 * half_count + 1, dtype=float)
    azimuth = np.deg2rad(float(azimuth_deg))
    meridian_axis = np.array([np.cos(azimuth), np.sin(azimuth), 0.0], dtype=float)
    directions = np.sin(signed_angles)[:, np.newaxis] * meridian_axis[np.newaxis, :] + np.cos(signed_angles)[
        :, np.newaxis
    ] * np.array([[0.0, 0.0, 1.0]])
    return signed_angles, directions


class _WavefrontTangentGeometry:
    def __init__(self, horizontal_deg: np.ndarray, vertical_deg: np.ndarray, front_mask: np.ndarray):
        horizontal_tangent = np.tan(np.deg2rad(horizontal_deg))
        vertical_tangent = np.tan(np.deg2rad(vertical_deg))
        self._mask = front_mask & np.isfinite(horizontal_tangent) & np.isfinite(vertical_tangent)
        if np.count_nonzero(self._mask) < 4:
            raise ValueError("Forward tangent geometry requires at least four samples.")

        points = np.column_stack((horizontal_tangent[self._mask].ravel(), vertical_tangent[self._mask].ravel()))
        unique_points, self._unique_indices = np.unique(np.round(points, decimals=6), axis=0, return_index=True)
        if unique_points.shape[0] < 4:
            raise ValueError("Forward tangent geometry requires at least four unique samples.")
        self._triangulation = Delaunay(unique_points)

    def interpolator(self, spl_db: np.ndarray):
        values = np.asarray(spl_db, dtype=float)
        if values.shape != self._mask.shape:
            return None
        point_values = values[self._mask].ravel()[self._unique_indices]
        finite = np.isfinite(point_values)
        if np.count_nonzero(finite) < 4:
            return None
        if not np.all(finite):
            return None
        try:
            return LinearNDInterpolator(self._triangulation, point_values, fill_value=np.nan)
        except Exception:
            return None


def _front_tangent_geometry(
    horizontal_deg: np.ndarray,
    vertical_deg: np.ndarray,
    front_mask: np.ndarray,
) -> _WavefrontTangentGeometry | None:
    try:
        return _WavefrontTangentGeometry(horizontal_deg, vertical_deg, front_mask)
    except Exception:
        return None


def _wavefront_shape_summary(
    prepared: dict[str, np.ndarray],
    *,
    raw_balloon_data: dict[str, np.ndarray] | None = None,
    level_db: float = WAVEFRONT_LEVEL_DB,
) -> dict[str, np.ndarray]:
    freqs_hz = np.asarray(prepared["freq_hz"], dtype=np.float32)
    spl = np.asarray(prepared["balloon_surface_spl"], dtype=np.float32)
    theta = np.asarray(prepared["theta_polar_rad"], dtype=float)
    phi = np.asarray(prepared["phi_azimuth_rad"], dtype=float)

    shape = (freqs_hz.size,)
    result = {
        "freq_hz": freqs_hz,
        "shape_exponent": np.full(shape, np.nan, dtype=np.float32),
        "fit_residual_percent": np.full(shape, np.nan, dtype=np.float32),
        "horizontal_beamwidth_deg": np.full(shape, np.nan, dtype=np.float32),
        "vertical_beamwidth_deg": np.full(shape, np.nan, dtype=np.float32),
        "aspect_ratio": np.full(shape, np.nan, dtype=np.float32),
        "directivity_index_db": _spherical_directivity_index_db(prepared, raw_balloon_data),
        "valid": np.zeros(shape, dtype=bool),
    }
    if spl.ndim != 2 or spl.shape != (freqs_hz.size, theta.size) or theta.shape != phi.shape:
        return result

    horizontal_deg, vertical_deg, front_mask = _front_angle_meshes(theta, phi)
    geometry = _front_tangent_geometry(horizontal_deg, vertical_deg, front_mask)
    if geometry is None:
        return result

    for index in range(freqs_hz.size):
        fit = _fit_wavefront_shape_for_frequency(
            spl[index],
            horizontal_deg,
            vertical_deg,
            front_mask,
            level_db=float(level_db),
            geometry=geometry,
        )
        if fit is None:
            continue
        result["shape_exponent"][index] = fit["shape_exponent"]
        result["fit_residual_percent"][index] = fit["fit_residual_percent"]
        result["horizontal_beamwidth_deg"][index] = fit["horizontal_beamwidth_deg"]
        result["vertical_beamwidth_deg"][index] = fit["vertical_beamwidth_deg"]
        result["aspect_ratio"][index] = fit["aspect_ratio"]
        result["valid"][index] = True
    return result


def _spherical_directivity_index_db(
    prepared: dict[str, np.ndarray],
    raw_balloon_data: dict[str, np.ndarray] | None = None,
) -> np.ndarray:
    freqs_hz = np.asarray(prepared["freq_hz"], dtype=np.float32)
    if raw_balloon_data is not None:
        raw_di = _spherical_directivity_index_from_raw(raw_balloon_data, freqs_hz)
        if raw_di is not None:
            return raw_di
    return _spherical_directivity_index_from_prepared(prepared, freqs_hz)


def _spherical_directivity_index_from_raw(
    raw_balloon_data: dict[str, np.ndarray],
    prepared_freqs_hz: np.ndarray,
) -> np.ndarray | None:
    try:
        raw_freqs_hz = np.asarray(raw_balloon_data["freq_hz"], dtype=np.float32)
        spl = np.asarray(raw_balloon_data["spl_norm"], dtype=float)
    except KeyError:
        return None

    if spl.ndim != 2 or spl.shape[0] != prepared_freqs_hz.size:
        return None
    if raw_freqs_hz.shape != prepared_freqs_hz.shape or not np.allclose(raw_freqs_hz, prepared_freqs_hz):
        return None
    return _directivity_index_from_energy_mean(np.mean(_db_to_energy(spl), axis=1))


def _spherical_directivity_index_from_prepared(
    prepared: dict[str, np.ndarray],
    freqs_hz: np.ndarray,
) -> np.ndarray:
    spl = np.asarray(prepared.get("balloon_surface_spl"), dtype=float)
    output = np.full(freqs_hz.shape, np.nan, dtype=np.float32)
    if spl.ndim != 2 or spl.shape[0] != freqs_hz.size or spl.shape[1] == 0:
        return output
    energy_mean = np.mean(_db_to_energy(spl), axis=1)
    return _directivity_index_from_energy_mean(energy_mean)


def _directivity_index_from_energy_mean(energy_mean: np.ndarray) -> np.ndarray:
    return (-10.0 * np.log10(np.maximum(np.asarray(energy_mean, dtype=float), np.finfo(float).tiny))).astype(
        np.float32,
        copy=False,
    )


def _db_to_energy(db: np.ndarray) -> np.ndarray:
    return np.power(10.0, np.asarray(db, dtype=float) / 10.0)


def _fit_wavefront_shape_for_frequency(
    spl_db: np.ndarray,
    horizontal_deg: np.ndarray,
    vertical_deg: np.ndarray,
    front_mask: np.ndarray,
    *,
    level_db: float,
    geometry: _WavefrontTangentGeometry | None = None,
) -> dict[str, float] | None:
    if geometry is None:
        geometry = _front_tangent_geometry(horizontal_deg, vertical_deg, front_mask)
    if geometry is None:
        return None
    interpolator = geometry.interpolator(spl_db)
    if interpolator is None:
        return None

    angles, radii = _level_crossings_for_rays(interpolator, level_db)
    if radii.size < max(24, WAVEFRONT_RAY_COUNT // 4):
        return None

    horizontal_extent = _axis_tangent_extent_from_rays(interpolator, 0.0, np.pi, level_db)
    vertical_extent = _axis_tangent_extent_from_rays(interpolator, 0.5 * np.pi, 1.5 * np.pi, level_db)

    if horizontal_extent is None or vertical_extent is None:
        x = radii * np.cos(angles)
        y = radii * np.sin(angles)
        horizontal_extent = _signed_axis_extent(x)
        vertical_extent = _signed_axis_extent(y)
    if horizontal_extent is None or vertical_extent is None:
        return None

    horizontal_positive, horizontal_negative = horizontal_extent
    vertical_positive, vertical_negative = vertical_extent
    a = 0.5 * float(horizontal_positive + horizontal_negative)
    b = 0.5 * float(vertical_positive + vertical_negative)
    if not np.isfinite(a) or not np.isfinite(b) or a <= 1e-6 or b <= 1e-6:
        return None

    def objective(exponent: float) -> float:
        model = _superellipse_radius(angles, a, b, exponent)
        return float(np.nanmean((radii - model) ** 2))

    optimum = minimize_scalar(objective, bounds=(0.75, 8.0), method="bounded", options={"xatol": 1e-3})
    if not optimum.success or not np.isfinite(optimum.x):
        return None

    exponent = float(optimum.x)
    model = _superellipse_radius(angles, a, b, exponent)
    residual = float(np.sqrt(np.nanmean((radii - model) ** 2)))
    residual_percent = 100.0 * residual / max(float(np.nanmean([a, b])), 1e-6)
    horizontal_beamwidth = _tangent_extent_to_beamwidth_deg(horizontal_positive, horizontal_negative)
    vertical_beamwidth = _tangent_extent_to_beamwidth_deg(vertical_positive, vertical_negative)
    return {
        "shape_exponent": exponent,
        "fit_residual_percent": residual_percent,
        "horizontal_beamwidth_deg": float(horizontal_beamwidth),
        "vertical_beamwidth_deg": float(vertical_beamwidth),
        "aspect_ratio": float(horizontal_beamwidth / max(vertical_beamwidth, 1e-6)),
    }


def _front_angle_meshes(theta_rad: np.ndarray, phi_rad: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    theta = np.asarray(theta_rad, dtype=float)
    phi = np.asarray(phi_rad, dtype=float)
    direction_x = np.sin(theta) * np.cos(phi)
    direction_y = np.sin(theta) * np.sin(phi)
    direction_z = np.cos(theta)
    horizontal = _normalize_signed_angle(np.rad2deg(np.arctan2(direction_x, direction_z)))
    vertical = _normalize_signed_angle(np.rad2deg(np.arctan2(direction_y, direction_z)))
    front_mask = (
        (direction_z > 0.0)
        & np.isfinite(horizontal)
        & np.isfinite(vertical)
        & (np.abs(horizontal) <= WAVEFRONT_MAX_FRONT_ANGLE_DEG)
        & (np.abs(vertical) <= WAVEFRONT_MAX_FRONT_ANGLE_DEG)
    )
    return horizontal, vertical, front_mask


def _axis_tangent_extent_from_rays(
    interpolator,
    positive_angle_rad: float,
    negative_angle_rad: float,
    level_db: float,
) -> tuple[float, float] | None:
    positive = _level_crossing_for_ray(interpolator, positive_angle_rad, level_db)
    negative = _level_crossing_for_ray(interpolator, negative_angle_rad, level_db)
    if positive is None or negative is None:
        return None
    return float(positive), float(negative)


def _signed_axis_extent(values: np.ndarray) -> tuple[float, float] | None:
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return None
    positive = float(np.nanmax(finite))
    negative = float(-np.nanmin(finite))
    if not np.isfinite(positive) or not np.isfinite(negative) or positive <= 0.0 or negative <= 0.0:
        return None
    return positive, negative


def _tangent_extent_to_beamwidth_deg(positive: float, negative: float) -> float:
    return float(np.rad2deg(np.arctan(max(float(positive), 0.0))) + np.rad2deg(np.arctan(max(float(negative), 0.0))))


def _level_crossing_for_ray(interpolator, angle_rad: float, level_db: float) -> float | None:
    limit = _front_ray_limit(angle_rad)
    angular_radii = np.linspace(0.0, np.arctan(limit), WAVEFRONT_RAY_SAMPLES, dtype=float)
    radii = np.tan(angular_radii)
    coords = np.column_stack((radii * np.cos(angle_rad), radii * np.sin(angle_rad)))
    values = np.asarray(interpolator(coords), dtype=float)
    finite = np.isfinite(values)
    if np.count_nonzero(finite) < 2:
        return None

    last_radius: float | None = None
    last_value: float | None = None
    for radius, value, is_finite in zip(radii, values, finite):
        if not is_finite:
            continue
        radius = float(radius)
        value = float(value)
        if last_radius is not None and last_value is not None:
            if last_value >= level_db and value <= level_db:
                span = value - last_value
                if np.isclose(span, 0.0):
                    return radius
                fraction = (level_db - last_value) / span
                return float(last_radius + np.clip(fraction, 0.0, 1.0) * (radius - last_radius))
        last_radius = radius
        last_value = value
    return None


def _front_ray_limit(angle_rad: float) -> float:
    tangent_limit = float(np.tan(np.deg2rad(WAVEFRONT_MAX_FRONT_ANGLE_DEG)))
    cosine = abs(float(np.cos(angle_rad)))
    sine = abs(float(np.sin(angle_rad)))
    limits = []
    if cosine > 1e-6:
        limits.append(tangent_limit / cosine)
    if sine > 1e-6:
        limits.append(tangent_limit / sine)
    return float(min(limits) if limits else tangent_limit)


def _wavefront_ray_sample_grid() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    global _WAVEFRONT_RAY_SAMPLE_CACHE
    if _WAVEFRONT_RAY_SAMPLE_CACHE is None:
        ray_angles = np.linspace(0.0, 2.0 * np.pi, WAVEFRONT_RAY_COUNT, endpoint=False, dtype=float)
        radii = np.empty((WAVEFRONT_RAY_COUNT, WAVEFRONT_RAY_SAMPLES), dtype=float)
        coords = np.empty((WAVEFRONT_RAY_COUNT, WAVEFRONT_RAY_SAMPLES, 2), dtype=float)
        for index, angle in enumerate(ray_angles):
            limit = _front_ray_limit(float(angle))
            angular_radii = np.linspace(0.0, np.arctan(limit), WAVEFRONT_RAY_SAMPLES, dtype=float)
            ray_radii = np.tan(angular_radii)
            radii[index] = ray_radii
            coords[index, :, 0] = ray_radii * np.cos(angle)
            coords[index, :, 1] = ray_radii * np.sin(angle)
        _WAVEFRONT_RAY_SAMPLE_CACHE = ray_angles, radii, coords.reshape(-1, 2)
    return _WAVEFRONT_RAY_SAMPLE_CACHE


def _level_crossings_for_rays(interpolator, level_db: float) -> tuple[np.ndarray, np.ndarray]:
    ray_angles, radii, coords = _wavefront_ray_sample_grid()
    values = np.asarray(interpolator(coords), dtype=float).reshape(radii.shape)
    finite = np.isfinite(values)
    crossings = finite[:, :-1] & finite[:, 1:] & (values[:, :-1] >= level_db) & (values[:, 1:] <= level_db)
    has_crossing = np.any(crossings, axis=1)
    if not np.any(has_crossing):
        return np.empty(0, dtype=float), np.empty(0, dtype=float)

    rows = np.flatnonzero(has_crossing)
    columns = np.argmax(crossings[rows], axis=1)
    r0 = radii[rows, columns]
    r1 = radii[rows, columns + 1]
    v0 = values[rows, columns]
    v1 = values[rows, columns + 1]
    span = v1 - v0
    fraction = np.divide(level_db - v0, span, out=np.ones_like(span), where=~np.isclose(span, 0.0))
    crossing_radii = r0 + np.clip(fraction, 0.0, 1.0) * (r1 - r0)
    return ray_angles[rows], crossing_radii.astype(float, copy=False)


def _superellipse_radius(
    angle_rad: np.ndarray, horizontal_radius: float, vertical_radius: float, exponent: float
) -> np.ndarray:
    p = max(float(exponent), 1e-6)
    a = max(float(horizontal_radius), 1e-6)
    b = max(float(vertical_radius), 1e-6)
    denom = (np.abs(np.cos(angle_rad)) / a) ** p + (np.abs(np.sin(angle_rad)) / b) ** p
    return np.power(np.maximum(denom, 1e-12), -1.0 / p)
