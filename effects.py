"""Procedural field generation and visual effect helpers."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from utils import clamp, golden_spiral_sphere, hsv_to_rgb, lerp_vec, normalize_rows


_PERM_REPEAT = 1024


def _fade(t: np.ndarray) -> np.ndarray:
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def _lerp(a: np.ndarray, b: np.ndarray, t: np.ndarray) -> np.ndarray:
    return a + t * (b - a)


def _build_permutation(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    perm = np.arange(_PERM_REPEAT, dtype=np.int32)
    rng.shuffle(perm)
    return np.concatenate([perm, perm])


def _smooth_wrap(volume: np.ndarray, iterations: int = 2) -> np.ndarray:
    """Lightweight wrapped blur for scalar noise volumes."""

    smoothed = volume.astype(np.float32, copy=True)
    for _ in range(iterations):
        center = smoothed * 0.5
        neighbors = (
            np.roll(smoothed, 1, axis=0)
            + np.roll(smoothed, -1, axis=0)
            + np.roll(smoothed, 1, axis=1)
            + np.roll(smoothed, -1, axis=1)
            + np.roll(smoothed, 1, axis=2)
            + np.roll(smoothed, -1, axis=2)
        )
        smoothed = center + neighbors * (0.5 / 6.0)
    return smoothed.astype(np.float32)


def _trilinear_sample(volume: np.ndarray, coords: np.ndarray) -> np.ndarray:
    """Sample a wrapped 3D scalar volume at floating-point coordinates."""

    size = volume.shape[0]
    coords = np.mod(coords, size).astype(np.float32, copy=False)
    x0 = np.floor(coords[:, 0]).astype(np.int32)
    y0 = np.floor(coords[:, 1]).astype(np.int32)
    z0 = np.floor(coords[:, 2]).astype(np.int32)
    x1 = (x0 + 1) % size
    y1 = (y0 + 1) % size
    z1 = (z0 + 1) % size

    xd = coords[:, 0] - x0
    yd = coords[:, 1] - y0
    zd = coords[:, 2] - z0

    c000 = volume[x0, y0, z0]
    c100 = volume[x1, y0, z0]
    c010 = volume[x0, y1, z0]
    c110 = volume[x1, y1, z0]
    c001 = volume[x0, y0, z1]
    c101 = volume[x1, y0, z1]
    c011 = volume[x0, y1, z1]
    c111 = volume[x1, y1, z1]

    c00 = c000 * (1.0 - xd) + c100 * xd
    c10 = c010 * (1.0 - xd) + c110 * xd
    c01 = c001 * (1.0 - xd) + c101 * xd
    c11 = c011 * (1.0 - xd) + c111 * xd
    c0 = c00 * (1.0 - yd) + c10 * yd
    c1 = c01 * (1.0 - yd) + c11 * yd
    return (c0 * (1.0 - zd) + c1 * zd).astype(np.float32)


def _gradient(hash_values: np.ndarray, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    h = hash_values & 15
    u = np.where(h < 8, x, y)
    v = np.where(h < 4, y, np.where((h == 12) | (h == 14), x, z))
    return np.where((h & 1) == 0, u, -u) + np.where((h & 2) == 0, v, -v)


def _perlin3(x: np.ndarray, y: np.ndarray, z: np.ndarray, perm: np.ndarray, repeat: int = _PERM_REPEAT) -> np.ndarray:
    """Vectorized 3D gradient noise with periodic boundaries."""

    x = np.mod(x, repeat)
    y = np.mod(y, repeat)
    z = np.mod(z, repeat)

    xi0 = np.floor(x).astype(np.int32)
    yi0 = np.floor(y).astype(np.int32)
    zi0 = np.floor(z).astype(np.int32)

    xf = x - np.floor(x)
    yf = y - np.floor(y)
    zf = z - np.floor(z)

    u = _fade(xf)
    v = _fade(yf)
    w = _fade(zf)

    xi1 = (xi0 + 1) % repeat
    yi1 = (yi0 + 1) % repeat
    zi1 = (zi0 + 1) % repeat

    aa = perm[perm[xi0] + yi0]
    ab = perm[perm[xi0] + yi1]
    ba = perm[perm[xi1] + yi0]
    bb = perm[perm[xi1] + yi1]

    aaa = perm[aa + zi0]
    aab = perm[aa + zi1]
    aba = perm[ab + zi0]
    abb = perm[ab + zi1]
    baa = perm[ba + zi0]
    bab = perm[ba + zi1]
    bba = perm[bb + zi0]
    bbb = perm[bb + zi1]

    x1 = _lerp(
        _gradient(aaa, xf, yf, zf),
        _gradient(baa, xf - 1.0, yf, zf),
        u,
    )
    x2 = _lerp(
        _gradient(aba, xf, yf - 1.0, zf),
        _gradient(bba, xf - 1.0, yf - 1.0, zf),
        u,
    )
    y1 = _lerp(x1, x2, v)

    x3 = _lerp(
        _gradient(aab, xf, yf, zf - 1.0),
        _gradient(bab, xf - 1.0, yf, zf - 1.0),
        u,
    )
    x4 = _lerp(
        _gradient(abb, xf, yf - 1.0, zf - 1.0),
        _gradient(bbb, xf - 1.0, yf - 1.0, zf - 1.0),
        u,
    )
    y2 = _lerp(x3, x4, v)

    return _lerp(y1, y2, w).astype(np.float32)


def _fbm_noise_3d(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    perm: np.ndarray,
    *,
    octaves: int,
    persistence: float,
    lacunarity: float,
) -> np.ndarray:
    total = np.zeros_like(x, dtype=np.float32)
    amplitude = 1.0
    frequency = 1.0
    for _ in range(octaves):
        total += amplitude * _perlin3(x * frequency, y * frequency, z * frequency, perm)
        amplitude *= persistence
        frequency *= lacunarity
    return total


def generate_sphere_positions(count: int, radius: float, seed: int = 1337) -> np.ndarray:
    """Generate base particle positions around a sphere shell."""

    rng = np.random.default_rng(seed)
    shell = golden_spiral_sphere(count, radius, seed=seed)
    jitter = rng.normal(0.0, radius * 0.04, size=shell.shape).astype(np.float32)
    return (shell + jitter).astype(np.float32)


def generate_sphere_velocities(positions: np.ndarray, speed: float, seed: int = 1337) -> np.ndarray:
    """Generate initial velocities tangential to the sphere."""

    rng = np.random.default_rng(seed)
    radial = normalize_rows(positions)
    tangent = np.cross(radial, np.roll(radial, 1, axis=1))
    tangent = normalize_rows(tangent)
    random_spin = rng.normal(0.0, 1.0, size=positions.shape).astype(np.float32)
    vel = normalize_rows(tangent + 0.35 * random_spin)
    return (vel * speed).astype(np.float32)


@dataclass(slots=True)
class NoiseField:
    """Cached 3D noise volumes for curl-noise sampling."""

    size: int
    scale: float
    seed: int = 0
    _coords: np.ndarray = field(init=False, repr=False)
    _perm: np.ndarray = field(init=False, repr=False)
    _scalar_a: np.ndarray = field(init=False, repr=False)
    _scalar_b: np.ndarray = field(init=False, repr=False)
    _scalar_c: np.ndarray = field(init=False, repr=False)
    _curl: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.size < 4:
            raise RuntimeError("NoiseField size must be at least 4.")
        grid = np.linspace(-1.0, 1.0, self.size, dtype=np.float32)
        self._coords = grid
        self._perm = _build_permutation(self.seed)
        self._scalar_a = self._build_scalar_volume(0.0)
        self._scalar_b = self._build_scalar_volume(13.37)
        self._scalar_c = self._build_scalar_volume(27.71)
        self._scalar_a = _smooth_wrap(self._scalar_a, iterations=2)
        self._scalar_b = _smooth_wrap(self._scalar_b, iterations=2)
        self._scalar_c = _smooth_wrap(self._scalar_c, iterations=2)
        self._curl = self._build_curl_field()

    def _build_scalar_volume(self, offset: float) -> np.ndarray:
        coords = self._coords
        x, y, z = np.meshgrid(
            coords * self.scale + self.seed * 0.01 + offset,
            coords * self.scale + offset * 0.5,
            coords * self.scale - offset * 0.25,
            indexing="ij",
        )
        return _fbm_noise_3d(
            x.astype(np.float32),
            y.astype(np.float32),
            z.astype(np.float32),
            self._perm,
            octaves=3,
            persistence=0.52,
            lacunarity=2.1,
        )

    def _build_curl_field(self) -> np.ndarray:
        dx_a, dy_a, dz_a = np.gradient(self._scalar_a, edge_order=2)
        dx_b, dy_b, dz_b = np.gradient(self._scalar_b, edge_order=2)
        dx_c, dy_c, dz_c = np.gradient(self._scalar_c, edge_order=2)
        curl_x = dz_b - dy_c
        curl_y = dx_c - dz_a
        curl_z = dy_a - dx_b
        curl = np.stack((curl_x, curl_y, curl_z), axis=-1).astype(np.float32)
        magnitude = np.linalg.norm(curl, axis=-1, keepdims=True)
        return curl / np.maximum(magnitude, 1e-6)

    def _map_points(self, points: np.ndarray) -> np.ndarray:
        coords = np.clip((points + 1.0) * 0.5 * (self.size - 1), 0.0, self.size - 1.0)
        return coords

    def sample_scalar(self, points: np.ndarray) -> np.ndarray:
        """Sample the first scalar field at the given positions."""

        return _trilinear_sample(self._scalar_a, self._map_points(points))

    def sample_vector(self, points: np.ndarray) -> np.ndarray:
        """Sample the curl field at the given positions."""

        coords = self._map_points(points)
        samples = np.empty((coords.shape[0], 3), dtype=np.float32)
        for axis in range(3):
            samples[:, axis] = _trilinear_sample(self._curl[..., axis], coords)
        return samples


def tint_palette(base: np.ndarray, hue: float, amount: float) -> np.ndarray:
    """Blend a base RGB color toward a hue-based target."""

    target = np.array(hsv_to_rgb(hue, 0.72, 1.0), dtype=np.float32)
    return lerp_vec(base.astype(np.float32), target, clamp(amount, 0.0, 1.0))
