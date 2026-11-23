#!/usr/bin/env python3
"""Deterministically generate the connector-insertion v1 OBJ assets.

All dimensions are expressed in metres. The generated OBJ files are plain
triangulated meshes with no external Python dependencies.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from dataclasses import field
import hashlib
from pathlib import Path

SPDX = "SPDX-License-Identifier: Apache-2.0"

# Socket coordinate convention and nominal dimensions (metres).
SOCKET_OUTER_HALF = (0.035, 0.040)
SOCKET_DEPTH = 0.085
SOCKET_CAVITY_HALF = (0.017, 0.021)
SOCKET_CAVITY_DEPTH = 0.075
SOCKET_MOUTH_HALF = (0.018, 0.022)
SOCKET_CHAMFER_DEPTH = 0.002

# Connector coordinate convention and nominal dimensions (metres).
CONNECTOR_HALF = (0.008, 0.012, 0.035)
CONNECTOR_CORNER_CHAMFER = 0.0012
CONNECTOR_TIP_LENGTH = 0.003
CONNECTOR_TIP_INSET = 0.0015
CONNECTOR_REAR_BEVEL = 0.0008


Vec3 = tuple[float, float, float]


@dataclass(frozen=True)
class Face:
    indices: tuple[int, int, int]
    material: str | None = None


@dataclass
class Mesh:
    name: str
    vertices: list[Vec3] = field(default_factory=list)
    faces: list[Face] = field(default_factory=list)
    _vertex_index: dict[Vec3, int] = field(default_factory=dict)

    def vertex(self, xyz: Vec3) -> int:
        """Return a stable, one-based OBJ index, welding equal coordinates."""
        key = tuple(0.0 if abs(value) < 1e-15 else float(value) for value in xyz)
        if key not in self._vertex_index:
            self.vertices.append(key)
            self._vertex_index[key] = len(self.vertices)
        return self._vertex_index[key]

    def triangle(
        self,
        a: Vec3,
        b: Vec3,
        c: Vec3,
        material: str | None = None,
    ) -> None:
        self.faces.append(Face((self.vertex(a), self.vertex(b), self.vertex(c)), material))

    def quad(
        self,
        a: Vec3,
        b: Vec3,
        c: Vec3,
        d: Vec3,
        material: str | None = None,
    ) -> None:
        self.triangle(a, b, c, material)
        self.triangle(a, c, d, material)


def _rect(x0: float, x1: float, y0: float, y1: float, z: float) -> list[Vec3]:
    """Rectangle vertices in counter-clockwise order as viewed from +Z."""
    return [(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)]


def _cap(
    mesh: Mesh,
    ring: list[Vec3],
    *,
    positive_z: bool,
    material: str | None,
) -> None:
    center = (
        sum(point[0] for point in ring) / len(ring),
        sum(point[1] for point in ring) / len(ring),
        ring[0][2],
    )
    for index, point in enumerate(ring):
        next_point = ring[(index + 1) % len(ring)]
        if positive_z:
            mesh.triangle(center, point, next_point, material)
        else:
            mesh.triangle(center, next_point, point, material)


def _connect_rings(
    mesh: Mesh,
    lower: list[Vec3],
    upper: list[Vec3],
    material: str | None,
) -> None:
    if len(lower) != len(upper):
        raise ValueError("Rings must have the same vertex count")
    for index, lower_point in enumerate(lower):
        next_index = (index + 1) % len(lower)
        mesh.quad(
            lower_point,
            lower[next_index],
            upper[next_index],
            upper[index],
            material,
        )


def _frustum_box(
    name: str,
    lower_bounds: tuple[float, float, float, float],
    upper_bounds: tuple[float, float, float, float],
    z_lower: float,
    z_upper: float,
) -> Mesh:
    """Create a convex rectangular frustum, including both end caps."""
    mesh = Mesh(name)
    lower = _rect(*lower_bounds, z_lower)
    upper = _rect(*upper_bounds, z_upper)
    _cap(mesh, lower, positive_z=False, material=None)
    _connect_rings(mesh, lower, upper, material=None)
    _cap(mesh, upper, positive_z=True, material=None)
    return mesh


def _box(
    name: str,
    minimum: Vec3,
    maximum: Vec3,
) -> Mesh:
    x0, y0, z0 = minimum
    x1, y1, z1 = maximum
    return _frustum_box(name, (x0, x1, y0, y1), (x0, x1, y0, y1), z0, z1)


def build_socket_visual() -> Mesh:
    """Build a watertight housing with an open, chamfered, blind cavity."""
    mesh = Mesh("socket_housing")
    ox, oy = SOCKET_OUTER_HALF
    ix, iy = SOCKET_CAVITY_HALF
    mx, my = SOCKET_MOUTH_HALF
    z_front = 0.0
    z_bevel = -SOCKET_CHAMFER_DEPTH
    z_cavity = -SOCKET_CAVITY_DEPTH
    z_back = -SOCKET_DEPTH

    outer = "socket_anodized"
    edge = "socket_machined_edge"
    cavity = "socket_cavity"

    # Front annulus. The four pieces share the aperture perimeter exactly.
    mesh.quad(
        (-ox, -oy, z_front),
        (ox, -oy, z_front),
        (mx, -my, z_front),
        (-mx, -my, z_front),
        outer,
    )
    mesh.quad(
        (mx, -my, z_front),
        (ox, -oy, z_front),
        (ox, oy, z_front),
        (mx, my, z_front),
        outer,
    )
    mesh.quad(
        (-mx, my, z_front),
        (mx, my, z_front),
        (ox, oy, z_front),
        (-ox, oy, z_front),
        outer,
    )
    mesh.quad(
        (-ox, -oy, z_front),
        (-mx, -my, z_front),
        (-mx, my, z_front),
        (-ox, oy, z_front),
        outer,
    )

    # Exterior sides and rear surface.
    mesh.quad((ox, -oy, z_back), (ox, oy, z_back), (ox, oy, z_front), (ox, -oy, z_front), outer)
    mesh.quad((-ox, -oy, z_back), (-ox, -oy, z_front), (-ox, oy, z_front), (-ox, oy, z_back), outer)
    mesh.quad((-ox, oy, z_back), (-ox, oy, z_front), (ox, oy, z_front), (ox, oy, z_back), outer)
    mesh.quad((-ox, -oy, z_back), (ox, -oy, z_back), (ox, -oy, z_front), (-ox, -oy, z_front), outer)
    mesh.quad((-ox, -oy, z_back), (-ox, oy, z_back), (ox, oy, z_back), (ox, -oy, z_back), outer)

    # Four lead-in chamfer surfaces, with normals pointing into the void.
    mesh.quad((-mx, -my, z_front), (mx, -my, z_front), (ix, -iy, z_bevel), (-ix, -iy, z_bevel), edge)
    mesh.quad((-mx, my, z_front), (-ix, iy, z_bevel), (ix, iy, z_bevel), (mx, my, z_front), edge)
    mesh.quad((mx, -my, z_front), (mx, my, z_front), (ix, iy, z_bevel), (ix, -iy, z_bevel), edge)
    mesh.quad((-mx, -my, z_front), (-ix, -iy, z_bevel), (-ix, iy, z_bevel), (-mx, my, z_front), edge)

    # Nominal 22 x 30 mm cavity and its blind end 55 mm behind the face.
    mesh.quad((-ix, -iy, z_bevel), (ix, -iy, z_bevel), (ix, -iy, z_cavity), (-ix, -iy, z_cavity), cavity)
    mesh.quad((-ix, iy, z_bevel), (-ix, iy, z_cavity), (ix, iy, z_cavity), (ix, iy, z_bevel), cavity)
    mesh.quad((ix, -iy, z_bevel), (ix, iy, z_bevel), (ix, iy, z_cavity), (ix, -iy, z_cavity), cavity)
    mesh.quad((-ix, -iy, z_bevel), (-ix, -iy, z_cavity), (-ix, iy, z_cavity), (-ix, iy, z_bevel), cavity)
    mesh.quad((-ix, -iy, z_cavity), (ix, -iy, z_cavity), (ix, iy, z_cavity), (-ix, iy, z_cavity), cavity)
    return mesh


def _chamfered_rectangle(
    half_x: float,
    half_y: float,
    corner: float,
    z: float,
) -> list[Vec3]:
    if not 0.0 < corner < min(half_x, half_y):
        raise ValueError("Corner chamfer must fit inside the rectangle")
    return [
        (-half_x + corner, -half_y, z),
        (half_x - corner, -half_y, z),
        (half_x, -half_y + corner, z),
        (half_x, half_y - corner, z),
        (half_x - corner, half_y, z),
        (-half_x + corner, half_y, z),
        (-half_x, half_y - corner, z),
        (-half_x, -half_y + corner, z),
    ]


def build_connector_visual() -> Mesh:
    """Build a watertight chamfered metal nose with a tapered insertion tip."""
    mesh = Mesh("connector_nose")
    hx, hy, hz = CONNECTOR_HALF
    corner = CONNECTOR_CORNER_CHAMFER
    material = "connector_brushed_nickel"

    tip = _chamfered_rectangle(
        hx - CONNECTOR_TIP_INSET,
        hy - CONNECTOR_TIP_INSET,
        max(0.0005, corner - 0.0003),
        -hz,
    )
    tip_shoulder = _chamfered_rectangle(hx, hy, corner, -hz + CONNECTOR_TIP_LENGTH)
    rear_shoulder = _chamfered_rectangle(hx, hy, corner, hz - CONNECTOR_REAR_BEVEL)
    rear = _chamfered_rectangle(
        hx - CONNECTOR_REAR_BEVEL,
        hy - CONNECTOR_REAR_BEVEL,
        max(0.0005, corner - 0.0002),
        hz,
    )

    _cap(mesh, tip, positive_z=False, material=material)
    _connect_rings(mesh, tip, tip_shoulder, material)
    _connect_rings(mesh, tip_shoulder, rear_shoulder, material)
    _connect_rings(mesh, rear_shoulder, rear, material)
    _cap(mesh, rear, positive_z=True, material=material)
    return mesh


def build_connector_collision() -> Mesh:
    """Build a low-polygon convex collision proxy for the connector."""
    mesh = Mesh("connector_nose_collision")
    hx, hy, hz = CONNECTOR_HALF
    corner = CONNECTOR_CORNER_CHAMFER
    tip = _chamfered_rectangle(
        hx - CONNECTOR_TIP_INSET,
        hy - CONNECTOR_TIP_INSET,
        max(0.0005, corner - 0.0003),
        -hz,
    )
    shoulder = _chamfered_rectangle(hx, hy, corner, -hz + CONNECTOR_TIP_LENGTH)
    rear = _chamfered_rectangle(hx, hy, corner, hz)
    _cap(mesh, tip, positive_z=False, material=None)
    _connect_rings(mesh, tip, shoulder, material=None)
    _connect_rings(mesh, shoulder, rear, material=None)
    _cap(mesh, rear, positive_z=True, material=None)
    return mesh


def build_socket_collision_parts() -> dict[str, Mesh]:
    """Return a convex decomposition matching the cavity and lead-in bevel."""
    ox, oy = SOCKET_OUTER_HALF
    ix, iy = SOCKET_CAVITY_HALF
    mx, my = SOCKET_MOUTH_HALF
    z_back = -SOCKET_DEPTH
    z_bevel = -SOCKET_CHAMFER_DEPTH
    z_cavity = -SOCKET_CAVITY_DEPTH

    return {
        # Straight housing pieces behind the 2 mm lead-in.
        "socket_left_collision.obj": _box("socket_left_collision", (-ox, -oy, z_back), (-ix, oy, z_bevel)),
        "socket_right_collision.obj": _box("socket_right_collision", (ix, -oy, z_back), (ox, oy, z_bevel)),
        "socket_bottom_collision.obj": _box("socket_bottom_collision", (-ix, -oy, z_back), (ix, -iy, z_bevel)),
        "socket_top_collision.obj": _box("socket_top_collision", (-ix, iy, z_back), (ix, oy, z_bevel)),
        # Blind cavity end, leaving a 10 mm rear wall.
        "socket_back_collision.obj": _box("socket_back_collision", (-ix, -iy, z_back), (ix, iy, z_cavity)),
        # Four convex pieces reproduce the 2 mm rectangular lead-in chamfer.
        "socket_left_bevel_collision.obj": _frustum_box(
            "socket_left_bevel_collision",
            (-ox, -ix, -oy, oy),
            (-ox, -mx, -oy, oy),
            z_bevel,
            0.0,
        ),
        "socket_right_bevel_collision.obj": _frustum_box(
            "socket_right_bevel_collision",
            (ix, ox, -oy, oy),
            (mx, ox, -oy, oy),
            z_bevel,
            0.0,
        ),
        "socket_bottom_bevel_collision.obj": _frustum_box(
            "socket_bottom_bevel_collision",
            (-ix, ix, -oy, -iy),
            (-mx, mx, -oy, -my),
            z_bevel,
            0.0,
        ),
        "socket_top_bevel_collision.obj": _frustum_box(
            "socket_top_bevel_collision",
            (-ix, ix, iy, oy),
            (-mx, mx, my, oy),
            z_bevel,
            0.0,
        ),
    }


MTL_TEXT = f"""# {SPDX}
# GENERATED by generate_assets.py; do not edit by hand.
# No external textures are required.

newmtl socket_anodized
Ka 0.018000 0.020000 0.023000
Kd 0.085000 0.095000 0.110000
Ks 0.280000 0.300000 0.330000
Ns 180.000000
illum 2

newmtl socket_machined_edge
Ka 0.080000 0.085000 0.090000
Kd 0.430000 0.455000 0.480000
Ks 0.620000 0.650000 0.680000
Ns 260.000000
illum 2

newmtl socket_cavity
Ka 0.004000 0.005000 0.006000
Kd 0.018000 0.021000 0.025000
Ks 0.080000 0.090000 0.100000
Ns 80.000000
illum 2

newmtl connector_brushed_nickel
Ka 0.100000 0.105000 0.110000
Kd 0.560000 0.585000 0.610000
Ks 0.760000 0.790000 0.820000
Ns 320.000000
illum 2
"""


def _format_float(value: float) -> str:
    if abs(value) < 0.5e-9:
        value = 0.0
    return f"{value:.9f}"


def _write_obj(path: Path, mesh: Mesh, material_library: str | None = None) -> None:
    lines = [
        f"# {SPDX}",
        "# GENERATED by generate_assets.py; do not edit by hand.",
        "# units: metre; right-handed; +Z is socket withdrawal direction.",
    ]
    if material_library:
        lines.append(f"mtllib {material_library}")
    lines.extend((f"o {mesh.name}", "s off"))
    lines.extend("v " + " ".join(_format_float(component) for component in vertex) for vertex in mesh.vertices)

    active_material: str | None = None
    for face in mesh.faces:
        if face.material != active_material:
            if face.material:
                lines.append(f"usemtl {face.material}")
            active_material = face.material
        lines.append("f " + " ".join(str(index) for index in face.indices))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def generate(output_root: Path) -> list[Path]:
    """Generate every distributable mesh/material file under ``output_root``."""
    output_root = output_root.resolve()
    generated: list[Path] = []

    material_path = output_root / "connector_v1.mtl"
    material_path.parent.mkdir(parents=True, exist_ok=True)
    material_path.write_text(MTL_TEXT, encoding="utf-8")
    generated.append(material_path)

    visual_meshes = {
        "socket_housing.obj": build_socket_visual(),
        "connector_nose.obj": build_connector_visual(),
    }
    for relative_path, mesh in visual_meshes.items():
        path = output_root / relative_path
        _write_obj(path, mesh, material_library="connector_v1.mtl")
        generated.append(path)

    collision_meshes = build_socket_collision_parts()
    collision_meshes["connector_nose_collision.obj"] = build_connector_collision()
    for filename, mesh in collision_meshes.items():
        path = output_root / "collision" / filename
        _write_obj(path, mesh)
        generated.append(path)

    generated.sort(key=lambda path: path.relative_to(output_root).as_posix())
    checksum_path = output_root / "CHECKSUMS.sha256"
    checksum_lines = [f"{_sha256(path)}  {path.relative_to(output_root).as_posix()}" for path in generated]
    checksum_path.write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")
    generated.append(checksum_path)
    return generated


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Output directory (default: directory containing this script)",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    paths = generate(args.output)
    for path in paths:
        print(path.relative_to(args.output.resolve()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
