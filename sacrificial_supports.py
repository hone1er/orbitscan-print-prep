# SPDX-License-Identifier: AGPL-3.0-or-later
"""Breakaway bracing fins that let a part print at a better angle than it could hold by itself.

Each fin is a thin upright buttress with a wide foot. It follows the part at a small gap and
touches it only through narrow tabs, always on a surface that stays hidden once installed.
Fins exist only in the print file; the CAD model is never changed.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import trimesh
from scipy.spatial import ConvexHull
from shapely.geometry import Point, Polygon, box
from shapely.ops import unary_union

MAX_FINS = 4
FIN_SPACING_MM = 55.0
GAP_MM = 0.35  # wide enough to snap off, narrow enough to hold the part still
TAB_HEIGHT_MM = 0.8
TAB_SPACING_MM = 12.0
TAB_BITE_MM = 0.15
FOOT_WIDTH_MM = 9.0
FOOT_HEIGHT_MM = 0.6
REACH_RATIO = 0.42  # foot length relative to part height
HOLE_MM = 13.0  # diamond holes save filament and print without support
MIN_HIDDEN_SHARE = 0.75  # share of a side that must be hidden before a fin may lean on it


def _polygons(geom: Any) -> List[Polygon]:
    if geom is None or geom.is_empty:
        return []
    parts = geom.geoms if hasattr(geom, "geoms") else [geom]
    return [g for g in parts if isinstance(g, Polygon) and g.area > 1e-6]


def _section(mesh: trimesh.Trimesh, origin: np.ndarray, normal: np.ndarray, to_2d: np.ndarray) -> Any:
    """Cut the solid with a plane and return its filled outline in the given 2D frame."""
    path = mesh.section(plane_origin=origin, plane_normal=normal)
    if path is None:
        return Polygon()
    planar, _ = path.to_2D(to_2D=to_2d)
    return unary_union([p.buffer(0) for p in planar.polygons_full if p is not None])


def _under_outside_edge(solid: Any, rim: float, side: int) -> Any:
    """Area below the part on the outside of the edge it stands on, which fins must stay out of."""
    strips = []
    for poly in _polygons(solid):
        edge = poly.bounds[0] if side > 0 else poly.bounds[2]
        for u in np.arange(min(edge, rim), max(edge, rim), 1.0):
            column = solid.intersection(box(u, -1.0, u + 1.0, 1e4))
            if not column.is_empty:
                strips.append(box(u, -1.0, u + 1.0, column.bounds[1]))
    return unary_union(strips) if strips else Polygon()


def _diamond_holes(web: Polygon) -> Any:
    left, bottom, right, top = web.bounds
    half, pitch = HOLE_MM / 2, HOLE_MM + 5.0
    holes = []
    for row, z in enumerate(np.arange(bottom + pitch * 0.6, top, pitch / 2)):
        for u in np.arange(left + (row % 2) * pitch / 2, right, pitch):
            holes.append(Polygon([(u - half, z), (u, z - half), (u + half, z), (u, z + half)]))
    return unary_union([h for h in holes if web.buffer(-3.0).contains(h)])


def _narrow_axis(oriented: trimesh.Trimesh) -> np.ndarray:
    """Horizontal direction in which the part is thinnest, which is how it would tip over."""
    xy = oriented.vertices[:, :2]
    hull = xy[ConvexHull(xy).vertices]
    angles = np.radians(np.arange(0.0, 180.0, 3.0))
    axes = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    return axes[int(np.argmin(np.ptp(hull @ axes.T, axis=0)))]


def _hidden_sides(oriented: trimesh.Trimesh, outside: np.ndarray, axis: np.ndarray) -> List[int]:
    facing = oriented.face_normals[:, :2] @ axis
    areas = oriented.area_faces
    sides = []
    for side in (1, -1):
        mask = facing * side > 0.35
        total = float(areas[mask].sum())
        if total > 1.0 and float(areas[mask & ~outside].sum()) / total >= MIN_HIDDEN_SHARE:
            sides.append(side)
    return sides


def _fin(
    oriented: trimesh.Trimesh,
    outside: np.ndarray,
    frame: np.ndarray,
    side: int,
    along: float,
    thickness: float,
) -> Optional[trimesh.Trimesh]:
    """Build one fin in the local frame (x: lean direction, y: up, z: along the part)."""
    height = float(oriented.bounds[1, 2])
    u_axis, w_axis = frame[0, :3], frame[2, :3]
    cuts = [
        _section(oriented, w_axis * (along + off), w_axis, frame)
        for off in (-thickness / 2, 0.0, thickness / 2)
    ]
    solid = unary_union(cuts)
    if solid.is_empty:
        return None
    u_vals = [b for p in _polygons(solid) for b in (p.bounds[0], p.bounds[2])]
    near, far = (min(u_vals), max(u_vals)) if side > 0 else (max(u_vals), min(u_vals))
    tip = far + side * height * REACH_RATIO
    wedge = Polygon([(near, 0.0), (tip, 0.0), (far, height * 0.85), (near, height * 0.85)]).buffer(0)
    lowest = min((c for p in _polygons(solid) for c in p.exterior.coords), key=lambda c: c[1])
    free = wedge.difference(solid.buffer(GAP_MM)).difference(_under_outside_edge(solid, lowest[0], side))
    probe = Point(tip - side * 1.5, 0.5)
    web = next((p for p in _polygons(free) if p.buffer(1e-6).contains(probe)), None)
    if web is None:
        return None

    # Tabs: narrow strips that cross the gap and bite slightly into hidden faces only.
    reach = web.buffer(GAP_MM + TAB_BITE_MM, join_style=2)
    tabs: List[Polygon] = []
    for z in np.arange(TAB_SPACING_MM * 0.7, height * 0.85, TAB_SPACING_MM):
        strip = box(-1e4, z - TAB_HEIGHT_MM / 2, 1e4, z + TAB_HEIGHT_MM / 2)
        for tab in _polygons(reach.intersection(strip).intersection(solid.buffer(GAP_MM + 0.02))):
            touch = tab.intersection(solid)
            if touch.is_empty or tab.area > TAB_HEIGHT_MM * 6.0:
                continue
            contact = touch.representative_point()
            world = u_axis * contact.x + np.array([0.0, 0.0, contact.y]) + w_axis * along
            _, _, face = trimesh.proximity.closest_point(oriented, [world])
            if not outside[int(face[0])]:
                tabs.append(tab)
    if not tabs:
        return None
    profile = max(_polygons(unary_union([web, *[t.buffer(0.02) for t in tabs]])), key=lambda p: p.area)
    fin = trimesh.creation.extrude_polygon(profile.difference(_diamond_holes(web)), thickness)
    fin.apply_translation([0.0, 0.0, along - thickness / 2])

    # Foot: a flat pad on the bed, trimmed clear of the part's own first layer.
    u0, u1 = sorted((lowest[0], tip))
    bed_frame = np.array([[*u_axis, 0.0], [*w_axis, 0.0], [*np.cross(u_axis, w_axis), 0.0], [0.0, 0.0, 0.0, 1.0]])
    first_layer = _section(oriented, np.array([0.0, 0.0, FOOT_HEIGHT_MM / 2]), np.array([0.0, 0.0, 1.0]), bed_frame)
    pad = box(u0, along - FOOT_WIDTH_MM / 2, u1, along + FOOT_WIDTH_MM / 2).difference(first_layer.buffer(GAP_MM))
    pad = next((p for p in _polygons(pad) if p.contains(Point(tip - side * 1.5, along))), None)
    solids = [fin]
    if pad is not None:
        foot = trimesh.creation.extrude_polygon(pad, FOOT_HEIGHT_MM)
        # Pad is drawn in (lean, along); swap it into the fin frame (lean, up, along).
        foot.apply_transform(np.array([[1.0, 0, 0, 0], [0, 0, 1.0, 0], [0, 1.0, 0, 0], [0, 0, 0, 1.0]]))
        foot.fix_normals()
        solids.append(foot)
    fin = trimesh.boolean.union(solids, engine="manifold") if len(solids) > 1 else fin
    fin.apply_transform(np.linalg.inv(frame))
    fin.fix_normals()
    return fin


def lean_axes(oriented: trimesh.Trimesh, outside: np.ndarray) -> List[np.ndarray]:
    """Horizontal axes that tip the part back over the hidden side, where fins can carry it."""
    axis = _narrow_axis(oriented)
    return [
        np.array([-side * axis[1], side * axis[0], 0.0]) for side in _hidden_sides(oriented, outside, axis)
    ]


def build_fins(
    oriented: trimesh.Trimesh,
    outside: np.ndarray,
    *,
    nozzle_mm: float = 0.4,
) -> List[trimesh.Trimesh]:
    """Return breakaway fins for a part resting on Z=0, or an empty list when none can be hidden."""
    if not oriented.is_watertight:
        return []
    axis = _narrow_axis(oriented)
    u_axis = np.array([axis[0], axis[1], 0.0])
    w_axis = np.cross(u_axis, [0.0, 0.0, 1.0])
    frame = np.eye(4)
    frame[0, :3], frame[1, :3], frame[2, :3] = u_axis, [0.0, 0.0, 1.0], w_axis
    span = oriented.vertices @ w_axis
    low, high = float(span.min()), float(span.max())
    count = int(np.clip(math.ceil((high - low) / FIN_SPACING_MM), 2, MAX_FINS))
    thickness = max(1.2, 2.1 * float(nozzle_mm))
    fins = []
    for side in _hidden_sides(oriented, outside, axis):
        for frac in np.linspace(0.16, 0.84, count):
            try:
                fin = _fin(oriented, outside, frame, side, low + frac * (high - low), thickness)
            except (ValueError, IndexError):
                fin = None
            if fin is not None and fin.is_watertight:
                fins.append(fin)
    return fins


def braced_base(oriented: trimesh.Trimesh, fins: List[trimesh.Trimesh]) -> np.ndarray:
    """XY points that touch the bed once the fins are printed."""
    points = np.vstack([oriented.vertices, *[f.vertices for f in fins]])
    return points[points[:, 2] <= 0.8, :2]


def merge_fins(oriented: trimesh.Trimesh, fins: List[trimesh.Trimesh]) -> trimesh.Trimesh:
    """Join part and fins into one printable solid."""
    try:
        merged = trimesh.boolean.union([oriented, *fins], engine="manifold")
        if merged.is_watertight and merged.volume > oriented.volume:
            return merged
    except Exception:
        pass
    return trimesh.util.concatenate([oriented, *fins])


def fins_summary(fins: List[trimesh.Trimesh]) -> Dict[str, Any]:
    return {"count": len(fins), "volume_cm3": round(float(sum(f.volume for f in fins)) / 1000.0, 2)}


__all__: Tuple[str, ...] = ("braced_base", "build_fins", "fins_summary", "lean_axes", "merge_fins")
