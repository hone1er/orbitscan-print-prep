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
TOP_RATIO = 0.85  # how far up the part fins reach
HOLE_MM = 13.0  # diamond holes save filament and print without support
# Stabilisers hold the part with no help from the supports: closer tabs, but a shorter foot and
# bigger holes, because they stand as tall as the part and every layer of them costs time.
STURDY_TAB_SPACING_MM = 7.0
STURDY_REACH_RATIO = 0.28
STURDY_TOP_RATIO = 0.6  # above the centre of mass; higher costs hours and holds no better
STURDY_HOLE_MM = 24.0

# A deliberately rough machine: hard direction changes plus the nozzle catching a curled edge.
ROCK_ACCEL_G = 0.35
NOZZLE_DRAG_N = 5.0
BED_GRIP_N_MM2 = 0.05
TAB_STRENGTH_N_MM2 = 8.0  # cautious strength of a printed tab pulled across its layers
MIN_ROCKING_SAFETY = 3.0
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


def _behind_part(solid: Any, top: float, side: int, limit: float) -> Any:
    """Everything that is not open space behind the part: fins must never enter it.

    Openings such as vents count as closed, or a fin would reach through them to the visible side.
    """
    edges = np.arange(0.0, top + 1.0, 1.0)
    walls = np.full(len(edges), np.nan)
    for i, z in enumerate(edges):
        row = solid.intersection(box(-1e4, z, 1e4, z + 1.0))
        if not row.is_empty:
            walls[i] = row.bounds[2] if side > 0 else row.bounds[0]
    known = np.flatnonzero(~np.isnan(walls))
    if not len(known):
        return box(-1e4, -1.0, 1e4, top + 2.0)
    walls = np.interp(np.arange(len(edges)), known, walls[known])
    return unary_union([box(min(wall, limit), z, max(wall, limit), z + 1.0) for wall, z in zip(walls, edges)])


def _diamond_holes(web: Polygon, hole: float) -> Any:
    left, bottom, right, top = web.bounds
    half, pitch = hole / 2, hole + 5.0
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
    *,
    tab_spacing: float,
    reach_ratio: float,
    top_ratio: float,
    hole: float,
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
    tip = far + side * height * reach_ratio
    wedge = Polygon([(near, 0.0), (tip, 0.0), (far, height * top_ratio), (near, height * top_ratio)]).buffer(0)
    lowest = min((c for p in _polygons(solid) for c in p.exterior.coords), key=lambda c: c[1])
    free = wedge.difference(solid.buffer(GAP_MM)).difference(_behind_part(solid, height * top_ratio, side, near - side * 1.0))
    probe = Point(tip - side * 1.5, 0.5)
    web = next((p for p in _polygons(free) if p.buffer(1e-6).contains(probe)), None)
    if web is None:
        return None

    # Tabs: narrow strips that cross the gap and bite slightly into hidden faces only.
    reach = web.buffer(GAP_MM + TAB_BITE_MM, join_style=2)
    tabs: List[Polygon] = []
    for z in np.arange(tab_spacing * 0.7, height * top_ratio, tab_spacing):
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
    fin = trimesh.creation.extrude_polygon(profile.difference(_diamond_holes(web, hole)), thickness)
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
    fin.metadata["tab_heights_mm"] = [float(t.centroid.y) for t in tabs]
    fin.metadata["tab_area_mm2"] = thickness * TAB_HEIGHT_MM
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
    sturdy: bool = False,
) -> List[trimesh.Trimesh]:
    """Return breakaway fins for a part resting on Z=0, or an empty list when none can be hidden.

    `sturdy` fins have more tabs and follow the part closely. They hold a part whose supports may let go mid-print.
    """
    if not oriented.is_watertight:
        return []
    axis = _narrow_axis(oriented)
    u_axis = np.array([axis[0], axis[1], 0.0])
    w_axis = np.cross(u_axis, [0.0, 0.0, 1.0])
    frame = np.eye(4)
    frame[0, :3], frame[1, :3], frame[2, :3] = u_axis, [0.0, 0.0, 1.0], w_axis
    span = oriented.vertices @ w_axis
    low, high = float(span.min()), float(span.max())
    count = 2 if sturdy else int(np.clip(math.ceil((high - low) / FIN_SPACING_MM), 2, MAX_FINS))
    # An even number of printed lines: an odd one leaves a middle line that prints very slowly.
    line = float(nozzle_mm) + 0.02
    thickness = 2 * math.ceil(1.2 / (2 * line)) * line
    shape = {
        "tab_spacing": STURDY_TAB_SPACING_MM if sturdy else TAB_SPACING_MM,
        "reach_ratio": STURDY_REACH_RATIO if sturdy else REACH_RATIO,
        "top_ratio": STURDY_TOP_RATIO if sturdy else TOP_RATIO,
        "hole": STURDY_HOLE_MM if sturdy else HOLE_MM,
    }
    fins = []
    for side in _hidden_sides(oriented, outside, axis):
        for frac in np.linspace(0.16, 0.84, count):
            # Near the ends the part may curve away, so a fin may move inward until it finds a hold.
            for shift in (0.0, 0.05, 0.1):
                spot = low + (frac + math.copysign(shift, 0.5 - frac)) * (high - low)
                try:
                    fin = _fin(oriented, outside, frame, side, spot, thickness, **shape)
                except (ValueError, IndexError):
                    fin = None
                if fin is not None and fin.is_watertight:
                    fins.append(fin)
                    break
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


def rocking_safety(
    oriented: trimesh.Trimesh,
    fins: List[trimesh.Trimesh],
    *,
    density_g_cm3: float = 1.27,
    brim_mm: float = 5.0,
) -> float:
    """How many times over the part, held only by its base and fins, survives a badly rocking machine.

    Supports in another material are ignored on purpose: this is the case where they have let go.
    """
    solids = [oriented, *fins]
    height = float(oriented.bounds[1, 2])
    mass_kg = sum(abs(float(s.volume)) for s in solids) * density_g_cm3 * 1e-6
    shake_n = mass_kg * 9.81 * ROCK_ACCEL_G
    com = sum(s.center_mass * abs(float(s.volume)) for s in solids) / sum(abs(float(s.volume)) for s in solids)
    load = NOZZLE_DRAG_N * height + shake_n * float(com[2])

    feet = braced_base(oriented, fins)
    if len(feet) < 3:
        return 0.0
    try:
        hull = Polygon(feet[ConvexHull(feet).vertices])
    except Exception:  # a single line of contact has no width to stand on
        return 0.0
    contact = 0.0
    for solid in solids:
        down = (solid.triangles_center[:, 2] <= 0.1) & (solid.face_normals[:, 2] <= -0.9)
        contact += float(solid.area_faces[down].sum())
    contact += brim_mm * hull.length * 0.5  # a brim follows the outline only where something touches the bed
    base = np.asarray(hull.buffer(brim_mm * 0.5).exterior.coords)
    safety = math.inf
    for angle in np.radians(np.arange(0.0, 360.0, 15.0)):
        way = np.array([math.cos(angle), math.sin(angle)])
        reach = float((base @ way).max())
        to_edge = max(0.0, reach - float(com[:2] @ way))
        half_width = (reach - float((base @ way).min())) * 0.5
        hold = mass_kg * 9.81 * to_edge + BED_GRIP_N_MM2 * contact * half_width
        safety = min(safety, hold / load)
    if fins:
        # The tabs must carry the same load, working around the bed line.
        tabs = sum(f.metadata["tab_area_mm2"] * TAB_STRENGTH_N_MM2 * z for f in fins for z in f.metadata["tab_heights_mm"])
        safety = min(safety, tabs / load)
    return round(float(safety), 1)


def fins_summary(fins: List[trimesh.Trimesh]) -> Dict[str, Any]:
    return {"count": len(fins), "volume_cm3": round(float(sum(f.volume for f in fins)) / 1000.0, 2)}


__all__: Tuple[str, ...] = ("braced_base", "build_fins", "fins_summary", "lean_axes", "merge_fins", "rocking_safety")
