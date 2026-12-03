"""Read uncompressed Graphdeco/FastGS 3D Gaussian PLY files without altering them."""

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyHeaderParseError, PlyListProperty
from scipy.spatial.transform import Rotation
from scipy.special import expit

DC_FACTOR = 0.28209479177387814
XYZ = ("x", "y", "z")
DC = tuple(f"f_dc_{i}" for i in range(3))
SCALE = tuple(f"scale_{i}" for i in range(3))
ROTATION = tuple(f"rot_{i}" for i in range(4))
REQUIRED = {*XYZ, *DC, *SCALE, *ROTATION, "opacity"}
FORMATS = {"graphdeco", "fastgs", "graphdeco-compatible"}


@dataclass
class GaussianCloud:
    positions: np.ndarray
    scales: np.ndarray
    alpha: np.ndarray
    quaternion_wxyz: np.ndarray
    dc: np.ndarray
    sh_rest: np.ndarray
    rgb: np.ndarray
    file_bytes: int
    estimated_peak_bytes: int
    format: str

    def covariance(self, selection: slice | np.ndarray) -> np.ndarray:
        """Compute R diag(scale²) Rᵀ for a caller-selected batch."""
        quaternion = self.quaternion_wxyz[selection]
        rotation = Rotation.from_quat(quaternion[:, [1, 2, 3, 0]]).as_matrix()
        scaled = rotation * self.scales[selection, None, :]
        return scaled @ scaled.swapaxes(1, 2)

    def summary(self) -> dict:
        return {
            "format": self.format, "gaussians": len(self.positions),
            "file_bytes": self.file_bytes, "estimated_peak_bytes": self.estimated_peak_bytes,
            "bounds": [self.positions.min(axis=0).tolist(), self.positions.max(axis=0).tolist()],
            "scale_range": [float(self.scales.min()), float(self.scales.max())],
            "alpha_range": [float(self.alpha.min()), float(self.alpha.max())],
            "sh_rest_coefficients": self.sh_rest.shape[1],
            "color": "clamped SH DC approximation; higher SH preserved in source coefficient order",
        }


def _header(stream) -> PlyData:
    lines = []
    size = 0
    while size < 65_536:
        line = stream.readline(65_536 - size)
        if not line:
            break
        lines.append(line)
        size += len(line)
        if line.strip() == b"end_header":
            try:
                # The library's public read API materializes the declared vertex data.
                return PlyData._parse_header(BytesIO(b"".join(lines)))
            except PlyHeaderParseError as error:
                raise ValueError(f"Invalid PLY header: {error}") from error
    raise ValueError("Missing PLY end_header or header exceeds 64 KiB.")


def _classify(header: PlyData) -> tuple[str, list[str]]:
    names = {element.name for element in header.elements}
    if "face" in names:
        return "mesh PLY", []
    if "vertex" not in names:
        return "unknown PLY", []
    properties = {prop.name for prop in header["vertex"].properties}
    if "chunk" in names or any(prop.startswith("packed_") for prop in properties):
        return "compressed Gaussian PLY", []
    rest = sorted(prop for prop in properties if prop.startswith("f_rest_"))
    canonical = [f"f_rest_{i}" for i in range(len(rest))]
    extras = REQUIRED - set(XYZ)
    if not (properties & extras or rest):
        return ("RGB point cloud PLY" if {"red", "green", "blue"} <= properties
                else "ordinary point cloud PLY"), []
    if (REQUIRED <= properties and set(rest) == set(canonical)
            and len(rest) in {0, 9, 24, 45} and names == {"vertex"}):
        return "graphdeco-compatible", canonical
    return "incomplete or unsupported Gaussian PLY", []


def load_gaussians(path: Path, manifest: dict | None = None, *,
                   max_working_bytes: int = 1_500_000_000,
                   max_file_bytes: int = 2_000_000_000) -> GaussianCloud:
    manifest = {} if manifest is None else manifest
    file_bytes = path.stat().st_size
    if not 0 < file_bytes <= max_file_bytes:
        raise ValueError(f"PLY file size exceeds limit or is empty: {file_bytes:,} bytes.")
    with path.open("rb") as stream:
        header = _header(stream)
        detected, rest = _classify(header)
        if detected != "graphdeco-compatible":
            raise ValueError(f"Detected {detected}. Supply an uncompressed FastGS/Graphdeco Gaussian PLY.")
        declared = manifest.get("ply_format", detected)
        if not isinstance(declared, str) or declared not in FORMATS:
            raise ValueError(f"Manifest declares an unsupported or conflicting PLY format: {declared!r}.")
        for field, expected in {"scale_encoding": "log", "opacity_encoding": "logit",
                                "quaternion_order": "wxyz", "color_encoding": "sh_dc"}.items():
            if manifest.get(field, expected) != expected:
                raise ValueError(f"Manifest {field} must be {expected!r} for this PLY format.")
        vertex = header["vertex"]
        if any(isinstance(prop, PlyListProperty) for prop in vertex.properties):
            raise ValueError("Gaussian vertex properties must use scalar fields.")
        dtype = vertex.dtype(header.byte_order)
        if any(dtype[name].kind != "f" for name in (*REQUIRED, *rest)):
            raise ValueError("Gaussian properties must use floating-point scalar fields.")
        peak = vertex.count * (dtype.itemsize + 400 + 8 * len(rest))
        if not 0 < vertex.count or peak > max_working_bytes or (header.text and file_bytes > max_working_bytes):
            raise ValueError(f"Invalid vertex count or estimated work memory exceeds limit: {peak:,} bytes.")
        if not header.text and file_bytes - stream.tell() != vertex.count * dtype.itemsize:
            raise ValueError("PLY binary size disagrees with its vertex header.")
        stream.seek(0)
        data = PlyData.read(stream, mmap="r")["vertex"].data

    positions, dc, log_scales, quaternion, sh_rest = (
        _columns(data, names, dtype)
        for names, dtype in [(XYZ, "f8"), (DC, "f8"), (SCALE, "f8"), (ROTATION, "f8"), (rest, "f8")]
    )
    opacity = np.asarray(data["opacity"], dtype="f8")
    if not np.isfinite(opacity).all():
        raise ValueError("PLY opacity contains NaN or Inf.")
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        scales = np.exp(log_scales)
        norms = np.linalg.norm(quaternion, axis=1)
        extent = np.ptp(positions, axis=0)
    if not ((scales > 0) & (scales < np.sqrt(np.finfo(float).max / 4))).all():
        raise ValueError("PLY log scales decode outside the positive finite covariance range.")
    if not np.isfinite(norms).all() or np.any(norms <= 1e-12):
        raise ValueError("PLY contains a zero or invalid WXYZ quaternion.")
    if not np.isfinite(extent).all():
        raise ValueError("PLY coordinates have an unrepresentable bounding box.")
    quaternion /= norms[:, None]
    return GaussianCloud(positions, scales, expit(opacity), quaternion, dc, sh_rest,
                         np.clip(0.5 + DC_FACTOR * dc, 0, 1), file_bytes, peak, declared)


def _columns(data: np.ndarray, names, dtype: str) -> np.ndarray:
    columns = np.empty((len(data), len(names)), dtype=dtype)
    for index, name in enumerate(names):
        columns[:, index] = data[name]
        if not np.isfinite(columns[:, index]).all():
            raise ValueError(f"PLY property {name} contains a non-finite value.")
    return columns
