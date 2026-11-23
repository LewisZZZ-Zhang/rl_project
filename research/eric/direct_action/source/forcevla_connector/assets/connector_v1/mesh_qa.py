#!/usr/bin/env python3
"""Dependency-free QA for the generated connector-insertion v1 OBJ package."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import tempfile

try:
    from .generate_assets import generate
except ImportError:  # Direct execution: python mesh_qa.py
    from generate_assets import generate


ROOT = Path(__file__).resolve().parent
AABB_TOLERANCE_M = 5e-10
DEGENERATE_TWICE_AREA_M2 = 1e-14
CONVEX_PLANE_TOLERANCE_M = 2e-9


class QAError(RuntimeError):
    """Raised for a mesh-package validation failure."""


Vec3 = tuple[float, float, float]


@dataclass
class ObjData:
    vertices: list[Vec3]
    faces: list[tuple[int, int, int]]
    material_libraries: set[str]
    used_materials: set[str]


def _subtract(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _norm(vector: Vec3) -> float:
    return math.sqrt(_dot(vector, vector))


def parse_obj(path: Path) -> ObjData:
    vertices: list[Vec3] = []
    faces: list[tuple[int, int, int]] = []
    material_libraries: set[str] = set()
    used_materials: set[str] = set()

    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.split()
        directive = fields[0]
        if directive == "v":
            if len(fields) != 4:
                raise QAError(f"{path}:{line_number}: vertex must have exactly three coordinates")
            try:
                vertex = tuple(float(value) for value in fields[1:4])
            except ValueError as exc:
                raise QAError(f"{path}:{line_number}: invalid vertex") from exc
            vertices.append(vertex)  # type: ignore[arg-type]
        elif directive == "f":
            if len(fields) != 4:
                raise QAError(f"{path}:{line_number}: only triangulated faces are allowed")
            indices: list[int] = []
            for token in fields[1:]:
                vertex_token = token.split("/", 1)[0]
                try:
                    obj_index = int(vertex_token)
                except ValueError as exc:
                    raise QAError(f"{path}:{line_number}: invalid face index") from exc
                if obj_index == 0:
                    raise QAError(f"{path}:{line_number}: OBJ index zero is invalid")
                index = obj_index - 1 if obj_index > 0 else len(vertices) + obj_index
                if not 0 <= index < len(vertices):
                    raise QAError(f"{path}:{line_number}: face index is out of range")
                indices.append(index)
            faces.append(tuple(indices))  # type: ignore[arg-type]
        elif directive == "mtllib":
            if len(fields) != 2:
                raise QAError(f"{path}:{line_number}: exactly one MTL path is required")
            material_libraries.add(fields[1])
        elif directive == "usemtl":
            if len(fields) != 2:
                raise QAError(f"{path}:{line_number}: malformed usemtl")
            used_materials.add(fields[1])

    if not vertices:
        raise QAError(f"{path}: no vertices")
    if not faces:
        raise QAError(f"{path}: no faces")
    return ObjData(vertices, faces, material_libraries, used_materials)


def parse_mtl_materials(path: Path) -> set[str]:
    materials: set[str] = set()
    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        fields = raw_line.strip().split()
        if fields and fields[0] == "newmtl":
            if len(fields) != 2:
                raise QAError(f"{path}:{line_number}: malformed newmtl")
            if fields[1] in materials:
                raise QAError(f"{path}:{line_number}: duplicate material {fields[1]}")
            materials.add(fields[1])
    if not materials:
        raise QAError(f"{path}: no materials declared")
    return materials


def aabb(vertices: list[Vec3]) -> tuple[Vec3, Vec3]:
    return (
        tuple(min(vertex[axis] for vertex in vertices) for axis in range(3)),
        tuple(max(vertex[axis] for vertex in vertices) for axis in range(3)),
    )  # type: ignore[return-value]


def signed_volume(vertices: list[Vec3], faces: list[tuple[int, int, int]]) -> float:
    volume_six = 0.0
    for i0, i1, i2 in faces:
        volume_six += _dot(vertices[i0], _cross(vertices[i1], vertices[i2]))
    return volume_six / 6.0


def validate_finite_and_nondegenerate(path: Path, data: ObjData) -> None:
    for index, vertex in enumerate(data.vertices, 1):
        if not all(math.isfinite(value) for value in vertex):
            raise QAError(f"{path}: vertex {index} has NaN or infinity")
    for index, (i0, i1, i2) in enumerate(data.faces, 1):
        edge_a = _subtract(data.vertices[i1], data.vertices[i0])
        edge_b = _subtract(data.vertices[i2], data.vertices[i0])
        twice_area = _norm(_cross(edge_a, edge_b))
        if not math.isfinite(twice_area) or twice_area <= DEGENERATE_TWICE_AREA_M2:
            raise QAError(f"{path}: triangle {index} is degenerate ({twice_area:.3e} m^2)")


def validate_watertight_and_winding(path: Path, data: ObjData) -> float:
    undirected: Counter[tuple[int, int]] = Counter()
    directed: Counter[tuple[int, int]] = Counter()
    for face in data.faces:
        for start, end in zip(face, (face[1], face[2], face[0]), strict=True):
            undirected[tuple(sorted((start, end)))] += 1
            directed[(start, end)] += 1

    bad_edges = {edge: count for edge, count in undirected.items() if count != 2}
    if bad_edges:
        sample = list(bad_edges.items())[:5]
        raise QAError(f"{path}: not watertight/manifold; bad edge incidences {sample}")

    same_direction = []
    for first, second in undirected:
        if directed[(first, second)] != 1 or directed[(second, first)] != 1:
            same_direction.append((first, second))
    if same_direction:
        raise QAError(f"{path}: inconsistent face winding at edges {same_direction[:5]}")

    volume = signed_volume(data.vertices, data.faces)
    if not math.isfinite(volume) or volume <= 0.0:
        raise QAError(f"{path}: expected outward winding and positive volume, got {volume:.9e} m^3")
    return volume


def validate_convex(path: Path, data: ObjData) -> None:
    """Require every vertex to lie on or behind every outward face plane."""
    for face_number, (i0, i1, i2) in enumerate(data.faces, 1):
        origin = data.vertices[i0]
        normal = _cross(
            _subtract(data.vertices[i1], origin),
            _subtract(data.vertices[i2], origin),
        )
        normal_length = _norm(normal)
        unit_normal = tuple(component / normal_length for component in normal)
        maximum = max(_dot(unit_normal, _subtract(vertex, origin)) for vertex in data.vertices)
        if maximum > CONVEX_PLANE_TOLERANCE_M:
            raise QAError(f"{path}: non-convex against face {face_number}; vertex is {maximum:.3e} m outside its plane")


def validate_aabb(path: Path, data: ObjData, expected: list[list[float]]) -> tuple[Vec3, Vec3]:
    actual = aabb(data.vertices)
    for kind, actual_corner, expected_corner in zip(("min", "max"), actual, expected, strict=True):
        for axis, (actual_value, expected_value) in enumerate(zip(actual_corner, expected_corner, strict=True)):
            if abs(actual_value - expected_value) > AABB_TOLERANCE_M:
                raise QAError(f"{path}: AABB {kind} axis {axis} is {actual_value:.9f}, expected {expected_value:.9f} m")
    return actual


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_checksums(root: Path) -> list[str]:
    checksum_path = root / "CHECKSUMS.sha256"
    if not checksum_path.is_file():
        raise QAError(f"Missing {checksum_path}")
    checked: list[str] = []
    for line_number, line in enumerate(checksum_path.read_text(encoding="utf-8").splitlines(), 1):
        fields = line.split(maxsplit=1)
        if len(fields) != 2 or len(fields[0]) != 64:
            raise QAError(f"{checksum_path}:{line_number}: malformed checksum line")
        expected, relative_text = fields
        relative = Path(relative_text.strip())
        if relative.is_absolute() or ".." in relative.parts:
            raise QAError(f"{checksum_path}:{line_number}: unsafe relative path")
        path = root / relative
        if not path.is_file():
            raise QAError(f"Checksum target is missing: {relative}")
        actual = _sha256(path)
        if actual != expected:
            raise QAError(f"Checksum mismatch: {relative}")
        checked.append(relative.as_posix())
    if len(checked) != len(set(checked)):
        raise QAError("CHECKSUMS.sha256 contains duplicate paths")
    return checked


def validate_dimensions(manifest: dict) -> None:
    dimensions = manifest["dimensions_m"]
    cavity_x, cavity_y = dimensions["socket"]["nominal_cavity_xy"]
    connector_x, connector_y, connector_z = dimensions["connector"]["envelope_xyz"]
    clearance = ((cavity_x - connector_x) / 2.0, (cavity_y - connector_y) / 2.0)
    declared_clearance = tuple(dimensions["connector"]["nominal_throat_clearance_per_side_xy"])
    if any(value <= 0.0 for value in clearance):
        raise QAError(f"Non-positive nominal insertion clearance: {clearance}")
    if any(abs(a - b) > 1e-12 for a, b in zip(clearance, declared_clearance, strict=True)):
        raise QAError(f"Declared clearance {declared_clearance} does not match geometry {clearance}")
    cavity_depth = dimensions["socket"]["cavity_depth_from_face"]
    if cavity_depth <= connector_z:
        raise QAError("Cavity is not deeper than the connector nose")


def validate_regeneration(root: Path, checksum_paths: list[str]) -> None:
    with tempfile.TemporaryDirectory(prefix="connector-v1-qa-") as temp_directory:
        regenerated_root = Path(temp_directory)
        generate(regenerated_root)
        comparison_paths = [*checksum_paths, "CHECKSUMS.sha256"]
        for relative in comparison_paths:
            committed = root / relative
            regenerated = regenerated_root / relative
            if not regenerated.is_file():
                raise QAError(f"Generator did not reproduce {relative}")
            if committed.read_bytes() != regenerated.read_bytes():
                raise QAError(f"Generated output is stale or nondeterministic: {relative}")


def _format_aabb(bounds: tuple[Vec3, Vec3]) -> str:
    return "[" + ", ".join("(" + ", ".join(f"{value:.3f}" for value in corner) + ")" for corner in bounds) + "]"


def run(root: Path, *, check_regeneration: bool) -> None:
    manifest_path = root / "ASSET_MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("units") != "metre":
        raise QAError("Manifest unit must be metre")
    validate_dimensions(manifest)

    declared_paths: set[str] = set()
    total_vertices = 0
    total_triangles = 0
    for asset in manifest["assets"]:
        relative = asset["path"]
        if relative in declared_paths:
            raise QAError(f"Duplicate manifest asset: {relative}")
        declared_paths.add(relative)
        path = root / relative
        data = parse_obj(path)
        if len(data.vertices) != asset["vertices"]:
            raise QAError(f"{relative}: vertex count changed")
        if len(data.faces) != asset["triangles"]:
            raise QAError(f"{relative}: triangle count changed")
        validate_finite_and_nondegenerate(path, data)
        bounds = validate_aabb(path, data, asset["expected_aabb_m"])

        volume = math.nan
        if asset["watertight_required"]:
            volume = validate_watertight_and_winding(path, data)
        if asset["convex_required"]:
            validate_convex(path, data)

        if asset["role"] == "visual":
            expected_mtl = asset["material_library"]
            if data.material_libraries != {expected_mtl}:
                raise QAError(f"{relative}: expected mtllib {expected_mtl}")
            available = parse_mtl_materials(root / expected_mtl)
            missing = data.used_materials - available
            if missing:
                raise QAError(f"{relative}: undefined materials {sorted(missing)}")
            if not data.used_materials:
                raise QAError(f"{relative}: visual mesh does not assign a material")
        elif asset["role"] == "collision":
            if data.material_libraries or data.used_materials:
                raise QAError(f"{relative}: collision mesh must be material-free")
        else:
            raise QAError(f"{relative}: unsupported role {asset['role']}")

        total_vertices += len(data.vertices)
        total_triangles += len(data.faces)
        convex_label = "convex" if asset["convex_required"] else "concave"
        print(
            f"PASS {relative}: V={len(data.vertices)} T={len(data.faces)} "
            f"volume={volume:.9e} m^3 {convex_label} AABB={_format_aabb(bounds)}"
        )

    actual_obj_paths = {path.relative_to(root).as_posix() for path in root.rglob("*.obj")}
    if actual_obj_paths != declared_paths:
        missing = declared_paths - actual_obj_paths
        extra = actual_obj_paths - declared_paths
        raise QAError(f"Manifest/OBJ inventory mismatch; missing={sorted(missing)}, extra={sorted(extra)}")

    checksum_paths = validate_checksums(root)
    expected_checksum_paths = declared_paths | {"connector_v1.mtl"}
    if set(checksum_paths) != expected_checksum_paths:
        raise QAError("Checksum inventory does not match generated mesh/material inventory")
    print(f"PASS checksums: {len(checksum_paths)} generated files")

    if check_regeneration:
        validate_regeneration(root, checksum_paths)
        print("PASS deterministic regeneration: committed outputs match generator byte-for-byte")

    print(f"PASS package: {len(declared_paths)} meshes, {total_vertices} vertices, {total_triangles} triangles")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=ROOT,
        help="Asset package root (default: directory containing this script)",
    )
    parser.add_argument(
        "--skip-regeneration-check",
        action="store_true",
        help="Skip byte-for-byte comparison against a temporary regeneration",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    try:
        run(
            args.root.resolve(),
            check_regeneration=not args.skip_regeneration_check,
        )
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError, QAError) as exc:
        print(f"FAIL {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
