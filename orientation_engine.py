# SPDX-License-Identifier: AGPL-3.0-or-later
"""Multi-objective FDM build orientation solver.

Scores candidate orientations across:
- Cosmetic surface protection (keeping support scars off visible installed faces)
- Tall-part anti-wobble stability (base hull contact, min rotated width, CoM ratio & containment)
- Support strength vs. waste (overhang area >45°/>60°, floating islands, estimated support column volume)
- Print height efficiency and build-plate fit

The search is bounded: basic directions and flat faces, then a fixed fan of tilts, then one
refinement around the leaders, and last a few poses held by breakaway fins. It never evaluates
more than `MAX_ORIENTATIONS` free-standing and `MAX_BRACED_TRIALS * 3` braced rotations.
"""

from __future__ import annotations

import io
import json
import math
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import trimesh
from scipy.spatial import ConvexHull, cKDTree

from sacrificial_supports import (
    MIN_ROCKING_SAFETY,
    braced_base,
    build_fins,
    fins_summary,
    lean_axes,
    merge_fins,
    rocking_safety,
)

PRINTER_BEDS_MM: Dict[str, Tuple[float, float, float]] = {
    "Bambu Lab H2D / H2C (325x320)": (325.0, 320.0, 325.0),
    "Bambu Lab X1C / P1S / P1P (256x256)": (256.0, 256.0, 256.0),
    "Bambu Lab A1 (256x256)": (256.0, 256.0, 256.0),
    "Bambu Lab A1 Mini (180x180)": (180.0, 180.0, 180.0),
    "Generic 220x220 Bed": (220.0, 220.0, 220.0),
}

DEFAULT_BED_MM = (325.0, 320.0, 325.0)
VISIBLE_FACE_MODES = ("auto", "outside", "top", "front", "top_and_front", "outer_sides", "none_functional")

MAX_ORIENTATIONS = 48
TILT_ANGLES_DEG = (15.0, 30.0, 45.0, 60.0, 75.0)
REFINE_STEP_DEG = 8.0
MIN_DISTINCT_DEG = 7.0  # closer build directions than this are the same choice to an operator
MAX_BRACED_TRIALS = 4
LEAN_ANGLES_DEG = (0.0, 12.0, 24.0)
OUTSIDE_SUPPORT_OK_PCT = 3.0  # "minimal or zero" support on the outside surface
RELEASE_OUTSIDE_SUPPORT_OK_PCT = 8.0  # the same, when the contact layers peel off cleanly
RELEASE_COSMETIC_FACTOR = 0.5
TALL_MM = 80.0
# Weight of visible layer steps on the outside; drafts and hidden structural parts do not care.
LAYER_STEP_WEIGHT = {"max_quality": 3.0, "balanced": 1.5, "structural": 0.3, "fast_draft": 0.2}
# What one hour and one unit of filament cost weigh against looks and stability.
HOUR_WEIGHT = {"max_quality": 5.0, "balanced": 12.0, "structural": 8.0, "fast_draft": 35.0}
COST_WEIGHT = {"max_quality": 4.0, "balanced": 10.0, "structural": 8.0, "fast_draft": 10.0}

_CARDINAL_CANDIDATES: Tuple[Tuple[str, np.ndarray], ...] = (
    ("upright_+Z", np.eye(3, dtype=np.float64)),
    ("flipped_-Z", trimesh.transformations.rotation_matrix(math.pi, [1.0, 0.0, 0.0])[:3, :3]),
    ("side_+X", trimesh.transformations.rotation_matrix(-math.pi / 2.0, [0.0, 1.0, 0.0])[:3, :3]),
    ("side_-X", trimesh.transformations.rotation_matrix(math.pi / 2.0, [0.0, 1.0, 0.0])[:3, :3]),
    ("side_+Y", trimesh.transformations.rotation_matrix(math.pi / 2.0, [1.0, 0.0, 0.0])[:3, :3]),
    ("side_-Y", trimesh.transformations.rotation_matrix(-math.pi / 2.0, [1.0, 0.0, 0.0])[:3, :3]),
)


def parse_bed_dims(printer_preset: str) -> Tuple[float, float, float]:
    key = str(printer_preset or "").strip()
    if key in PRINTER_BEDS_MM:
        return PRINTER_BEDS_MM[key]
    low = key.lower()
    if "h2d" in low or "h2c" in low:
        return (325.0, 320.0, 325.0)
    if "mini" in low:
        return (180.0, 180.0, 180.0)
    if "x1c" in low or "p1s" in low or "p1p" in low or "a1" in low:
        return (256.0, 256.0, 256.0)
    return DEFAULT_BED_MM


def infer_visible_faces(requested: str, install_notes: str = "") -> str:
    req = str(requested or "auto").strip().lower()
    if req in VISIBLE_FACE_MODES and req != "auto":
        return req
    notes = str(install_notes or "").lower()
    if any(k in notes for k in ("outside", "outer", "exterior", "cover", "sleeve", "housing", "shell", "enclosure")):
        return "outside"
    has_top = any(k in notes for k in ("top", "lid", "cap", "logo", "emblem", "text", "bezel"))
    has_front = any(k in notes for k in ("front", "faceplate", "panel", "facade", "display", "screen"))
    if any(k in notes for k in ("hidden", "internal", "bracket", "functional", "no cosmetic", "inside")):
        if not has_top and not has_front:
            return "none_functional"
    if has_top and has_front:
        return "top_and_front"
    if has_front:
        return "front"
    if has_top:
        return "top"
    if "sides" in notes:
        return "outer_sides"
    return "outside"


def _rotation_from_vectors(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ua = a / max(np.linalg.norm(a), 1e-12)
    ub = b / max(np.linalg.norm(b), 1e-12)
    dot = float(np.clip(np.dot(ua, ub), -1.0, 1.0))
    if dot > 0.999999:
        return np.eye(3, dtype=np.float64)
    if dot < -0.999999:
        ortho = np.array([1.0, 0.0, 0.0]) if abs(ua[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = np.cross(ua, ortho)
        axis /= max(np.linalg.norm(axis), 1e-12)
        return trimesh.transformations.rotation_matrix(math.pi, axis)[:3, :3]
    axis = np.cross(ua, ub)
    axis /= max(np.linalg.norm(axis), 1e-12)
    angle = math.acos(dot)
    return trimesh.transformations.rotation_matrix(angle, axis)[:3, :3]


def _min_rect_width_and_hull_area(pts_xy: np.ndarray) -> Tuple[float, float, Optional[ConvexHull]]:
    if len(pts_xy) < 3:
        if len(pts_xy) == 0:
            return 0.0, 0.0, None
        span = np.ptp(pts_xy, axis=0)
        return float(max(0.0, min(span))), 0.0, None
    try:
        hull = ConvexHull(pts_xy)
    except Exception:
        span = np.ptp(pts_xy, axis=0)
        return float(max(0.0, min(span))), 0.0, None
    hull_pts = pts_xy[hull.vertices]
    n = len(hull_pts)
    min_width = float("inf")
    for i in range(n):
        edge = hull_pts[(i + 1) % n] - hull_pts[i]
        elen = float(np.linalg.norm(edge))
        if elen < 1e-9:
            continue
        u = edge / elen
        v = np.array([-u[1], u[0]], dtype=np.float64)
        proj_u = hull_pts @ u
        proj_v = hull_pts @ v
        w = min(float(np.ptp(proj_u)), float(np.ptp(proj_v)))
        if w < min_width:
            min_width = w
    if not math.isfinite(min_width):
        span = np.ptp(hull_pts, axis=0)
        min_width = float(max(0.0, min(span)))
    return min_width, float(hull.volume), hull  # In 2D scipy ConvexHull.volume is area


def _point_in_hull_margin(pt_xy: np.ndarray, hull: Optional[ConvexHull]) -> float:
    """Return signed distance inside hull (>0 strictly inside, <0 outside)."""
    if hull is None:
        return -1.0
    # equations: [a, b, c] with a*x + b*y + c <= 0 inside
    eq = hull.equations
    vals = eq[:, :2] @ pt_xy + eq[:, 2]
    return float(-np.max(vals))


def _distance_to_hull_along_normal(points: np.ndarray, normals: np.ndarray, planes: np.ndarray) -> np.ndarray:
    """How far each point travels along its normal before leaving the convex hull."""
    out = np.empty(len(points))
    for i in range(0, len(points), 4000):
        gap = -(points[i : i + 4000] @ planes[:, :3].T + planes[:, 3])
        rate = normals[i : i + 4000] @ planes[:, :3].T
        with np.errstate(divide="ignore", invalid="ignore"):
            reach = np.where(rate > 1e-6, np.maximum(gap, 0.0) / rate, np.inf)
        out[i : i + 4000] = reach.min(axis=1)
    return out


def detect_outside_faces(mesh: trimesh.Trimesh) -> np.ndarray:
    """Mask the exterior surface of a shell, or the hull-side faces of a solid part.

    Across a thin wall, the side nearer the convex hull is the outside; the other faces the cavity.
    """
    normals = np.asarray(mesh.face_normals, dtype=np.float64)
    centers = np.asarray(mesh.triangles_center, dtype=np.float64)
    areas = np.asarray(mesh.area_faces, dtype=np.float64)
    fallback = (normals[:, 2] >= 0.60) | (normals[:, 1] <= -0.60)
    try:
        equations = ConvexHull(np.asarray(mesh.vertices, dtype=np.float64)).equations
    except Exception:
        return fallback
    planes = np.unique(np.round(equations, 2), axis=0)
    hull_dist = _distance_to_hull_along_normal(centers, normals, planes)
    diagonal = float(np.linalg.norm(mesh.extents))
    outside = hull_dist <= max(1.5, diagonal * 0.03)

    # Pair each face with the opposite side of its wall, using evenly spread surface samples.
    rng = np.random.default_rng(0)
    idx = rng.choice(len(areas), size=40_000, p=areas / areas.sum())
    tri = np.asarray(mesh.triangles)[idx]
    weights = rng.dirichlet((1.0, 1.0, 1.0), size=len(idx))
    tree = cKDTree((tri * weights[:, :, None]).sum(axis=1))
    unpaired = np.ones(len(centers), dtype=bool)
    for wall in (0.8, 1.6, 2.4, 3.2, 4.5, 6.0):
        todo = np.flatnonzero(unpaired)
        if len(todo) == 0:
            break
        dist, near = tree.query(centers[todo] - normals[todo] * wall, distance_upper_bound=max(1.2, wall * 0.4))
        hit = np.isfinite(dist)
        todo, opposite = todo[hit], idx[near[hit]]
        facing = np.einsum("ij,ij->i", normals[todo], normals[opposite]) < -0.7
        todo, opposite = todo[facing], opposite[facing]
        margin = hull_dist[opposite] - hull_dist[todo]
        tie = np.abs(margin) < 0.5  # a flat plate has no inside: assume the top or front shows
        outside[todo] = np.where(tie, fallback[todo], margin > 0)
        unpaired[todo] = False

    # Let neighbors outvote stray faces, comparing only faces that point the same way.
    _, near = tree.query(centers, k=15)
    same_way = np.einsum("ij,ikj->ik", normals, normals[idx[near]]) > 0.5
    votes = same_way.sum(axis=1)
    share = (outside[idx[near]] & same_way).sum(axis=1) / np.maximum(votes, 1)
    return np.where(votes >= 5, share > 0.5, outside)


def _compute_visible_face_mask(mesh: trimesh.Trimesh, visible_mode: str) -> np.ndarray:
    """Mask of original mesh faces treated as visible cosmetic surfaces after installation."""
    if visible_mode == "outside":
        return detect_outside_faces(mesh)
    orig_normals = np.asarray(mesh.face_normals, dtype=np.float64)
    if visible_mode == "none_functional":
        return np.zeros(len(orig_normals), dtype=bool)
    nz = orig_normals[:, 2]
    ny = orig_normals[:, 1]
    if visible_mode == "top":
        return nz >= 0.60
    if visible_mode == "front":
        return ny <= -0.60
    if visible_mode == "outer_sides":
        return np.abs(nz) < 0.55
    # top_and_front
    return (nz >= 0.60) | (ny <= -0.60)


def _rotation_signature(rot: np.ndarray) -> Tuple[int, ...]:
    return tuple(int(round(float(x) * 100)) for x in rot.reshape(-1))


def generate_candidate_orientations(
    mesh: trimesh.Trimesh,
    *,
    max_planar_faces: int = 4,
    include_tilts: bool = True,
) -> List[Tuple[str, np.ndarray]]:
    """Build deduplicated first-round rotations: 6 cardinals, large flat faces down, and a fan of tilts."""
    out: List[Tuple[str, np.ndarray]] = []
    seen: set[Tuple[int, ...]] = set()

    def _add(label: str, rot: np.ndarray) -> None:
        sig = _rotation_signature(rot)
        if sig not in seen:
            seen.add(sig)
            out.append((label, rot))

    for label, rot in _CARDINAL_CANDIDATES:
        _add(label, rot)

    # Top large planar normal clusters (area-weighted)
    fn = np.asarray(mesh.face_normals, dtype=np.float64)
    fa = np.asarray(mesh.area_faces, dtype=np.float64)
    if len(fn) > 0 and float(fa.sum()) > 0:
        # Quantize normals to ~10-degree bins to gather planar regions cheaply
        quant = np.round(fn * 6.0).astype(np.int64)
        area_by_bin: Dict[Tuple[int, int, int], float] = {}
        vec_by_bin: Dict[Tuple[int, int, int], np.ndarray] = {}
        step = max(1, len(fn) // 20000)
        for idx in range(0, len(fn), step):
            key = (int(quant[idx, 0]), int(quant[idx, 1]), int(quant[idx, 2]))
            area_by_bin[key] = area_by_bin.get(key, 0.0) + float(fa[idx])
            if key in vec_by_bin:
                vec_by_bin[key] += fn[idx] * float(fa[idx])
            else:
                vec_by_bin[key] = fn[idx] * float(fa[idx])
        top_bins = sorted(area_by_bin.items(), key=lambda kv: kv[1], reverse=True)[:max_planar_faces]
        down = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        for rank, (key, _area) in enumerate(top_bins, start=1):
            nvec = vec_by_bin[key]
            if np.linalg.norm(nvec) < 1e-9:
                continue
            rot = _rotation_from_vectors(nvec, down)
            _add(f"planar_face_{rank}", rot)

    if include_tilts:
        for deg in TILT_ANGLES_DEG:
            for axis, name in (((1.0, 0.0, 0.0), "X"), ((0.0, 1.0, 0.0), "Y")):
                for sign in (1, -1):
                    rot = trimesh.transformations.rotation_matrix(math.radians(sign * deg), axis)[:3, :3]
                    _add(f"tilt_{'-' if sign < 0 else ''}{name}_{int(deg)}deg", rot)

    return out


def _estimate_floating_islands(centers: np.ndarray, overhang_mask: np.ndarray, z_min: float) -> int:
    """Approximate count of disconnected elevated overhang clusters needing anchors."""
    if not np.any(overhang_mask):
        return 0
    oh_pts = centers[overhang_mask]
    # Keep regions significantly above the build plate
    elevated = oh_pts[oh_pts[:, 2] > z_min + 2.0]
    if len(elevated) == 0:
        return 0
    # Voxel cluster at 8 mm spacing (fast, deterministic)
    vox = np.floor(elevated / 8.0).astype(np.int64)
    unique_vox = {tuple(row) for row in vox}
    visited: set[Tuple[int, int, int]] = set()
    islands = 0
    for cell in unique_vox:
        if cell in visited:
            continue
        islands += 1
        stack = [cell]
        visited.add(cell)
        while stack:
            cx, cy, cz = stack.pop()
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        if dx == 0 and dy == 0 and dz == 0:
                            continue
                        nb = (cx + dx, cy + dy, cz + dz)
                        if nb in unique_vox and nb not in visited:
                            visited.add(nb)
                            stack.append(nb)
    return islands


def evaluate_orientation(
    mesh: trimesh.Trimesh,
    label: str,
    rot: np.ndarray,
    *,
    bed_dims_mm: Tuple[float, float, float],
    visible_mask: np.ndarray,
    quality_goal: str = "max_quality",
    release_support: bool = False,
) -> Dict[str, Any]:
    """Score one candidate rotation on cosmetic protection, layer steps, stability, support waste, and fit."""
    verts = np.asarray(mesh.vertices, dtype=np.float64) @ rot.T
    faces = np.asarray(mesh.faces, dtype=np.int64)
    normals = np.asarray(mesh.face_normals, dtype=np.float64) @ rot.T
    areas = np.asarray(mesh.area_faces, dtype=np.float64)
    total_area = max(float(areas.sum()), 1e-6)

    v_min = verts.min(axis=0)
    v_max = verts.max(axis=0)
    ext = v_max - v_min
    width_x, width_y, height_z = float(ext[0]), float(ext[1]), float(ext[2])
    z_min = float(v_min[2])

    # Shift to Z=0 and center XY in local evaluation frame
    shift = np.array([-(v_min[0] + v_max[0]) * 0.5, -(v_min[1] + v_max[1]) * 0.5, -z_min], dtype=np.float64)
    v_local = verts + shift
    centers = v_local[faces].mean(axis=1)

    # First-layer bed contact (faces near Z=0 with downward normal)
    bed_mask = (centers[:, 2] <= 0.6) & (normals[:, 2] <= -0.85)
    bed_contact_area = float(areas[bed_mask].sum())

    base_vert_mask = v_local[:, 2] <= 0.8
    if int(np.sum(base_vert_mask)) >= 3:
        base_pts_xy = v_local[base_vert_mask, :2]
    else:
        # Fallback to lowest 5% vertices for curved bottoms
        k = max(3, min(len(v_local), int(math.ceil(len(v_local) * 0.05))))
        low_idx = np.argpartition(v_local[:, 2], k - 1)[:k]
        base_pts_xy = v_local[low_idx, :2]
    min_base_width, hull_area, hull = _min_rect_width_and_hull_area(base_pts_xy)

    # Center of mass (watertight volume CoM if valid, else area-weighted centroid)
    try:
        if mesh.is_watertight and abs(float(mesh.volume)) > 1e-6:
            raw_com = np.asarray(mesh.center_mass, dtype=np.float64) @ rot.T + shift
            part_volume_mm3 = abs(float(mesh.volume))
        else:
            raw_com = (centers * areas[:, None]).sum(axis=0) / total_area
            part_volume_mm3 = max(float(width_x * width_y * height_z) * 0.25, 1.0)
    except Exception:
        raw_com = (centers * areas[:, None]).sum(axis=0) / total_area
        part_volume_mm3 = max(float(width_x * width_y * height_z) * 0.25, 1.0)

    com_z = float(max(0.1, raw_com[2]))
    com_inside_margin = _point_in_hull_margin(raw_com[:2], hull)
    com_inside = com_inside_margin >= 0.0
    eff_base = max(min_base_width, 1.0)
    height_to_base = height_z / eff_base
    com_to_base = com_z / eff_base

    # Overhangs & support contact above build plate
    elevated_mask = centers[:, 2] > 0.8
    overhang_45_mask = elevated_mask & (normals[:, 2] < -math.cos(math.radians(45.0)))
    overhang_60_mask = elevated_mask & (normals[:, 2] < -0.5)
    overhang_45_area = float(areas[overhang_45_mask].sum())
    overhang_60_area = float(areas[overhang_60_mask].sum())
    overhang_45_pct = (overhang_45_area / total_area) * 100.0
    overhang_60_pct = (overhang_60_area / total_area) * 100.0

    # Estimated support column volume (sparse tree/snug fill factor ~16%)
    support_col_mm3 = float(np.sum(areas[overhang_45_mask] * np.maximum(0.0, centers[overhang_45_mask, 2]))) * 0.16
    part_eff_mm3 = max(part_volume_mm3 * 0.45, 1.0)  # approximate walls + infill solid fraction
    support_waste_pct = float(min(300.0, (support_col_mm3 / (part_eff_mm3 + support_col_mm3)) * 100.0))

    # Cosmetic surface support contact
    vis_area = float(areas[visible_mask].sum())
    if vis_area > 1e-6:
        cosmetic_support_area = float(areas[visible_mask & overhang_45_mask].sum())
        cosmetic_support_pct = (cosmetic_support_area / vis_area) * 100.0
    else:
        cosmetic_support_area = 0.0
        cosmetic_support_pct = 0.0

    # Layer steps: none on upright walls, widest on shallow slopes. A truly flat top has no steps.
    rise = np.abs(normals[:, 2])
    sloped = visible_mask & (rise < 0.9995)
    layer_step_pct = float((areas[sloped] * rise[sloped]).sum()) / vis_area * 100.0 if vis_area > 1e-6 else 0.0

    floating_islands = _estimate_floating_islands(centers, overhang_45_mask, 0.0)

    bed_x, bed_y, bed_z = bed_dims_mm
    fits_bed = (
        height_z <= bed_z
        and ((width_x <= bed_x and width_y <= bed_y) or (width_y <= bed_x and width_x <= bed_y))
    )

    if (not com_inside and height_z > 20.0) or height_to_base >= 5.0 or (bed_contact_area < 25.0 and height_z > 40.0):
        wobble_risk = "high"
    elif height_to_base >= 2.8 or com_to_base >= 1.6 or bed_contact_area < 120.0:
        wobble_risk = "moderate"
    else:
        wobble_risk = "low"

    # Weighted multi-objective loss (lower is better)
    goal = str(quality_goal or "max_quality").lower()
    w_cosmetic = 8.0 if goal == "max_quality" else (5.0 if goal == "balanced" else (2.5 if goal == "structural" else 1.5))
    if release_support:
        w_cosmetic *= RELEASE_COSMETIC_FACTOR  # contact layers that peel off leave a much cleaner face
    w_step = LAYER_STEP_WEIGHT.get(goal, 1.5)
    w_wobble = 6.0 if goal in ("max_quality", "structural") else 4.0
    w_waste = 1.6 if goal == "fast_draft" else 1.1
    w_overhang = 2.0 if goal == "max_quality" else 1.3
    w_height = 0.14 if goal == "fast_draft" else 0.06

    score = (
        0.0 if fits_bed else 5000.0
    )
    score += cosmetic_support_pct * w_cosmetic + layer_step_pct * w_step
    score += overhang_45_pct * w_overhang + overhang_60_pct * (w_overhang * 0.9)
    score += support_waste_pct * w_waste
    score += floating_islands * 8.0
    score += max(0.0, height_to_base - 1.8) * w_wobble * 10.0
    score += max(0.0, com_to_base - 1.0) * w_wobble * 6.0
    score += 0.0 if com_inside else 140.0
    score += 0.0 if bed_contact_area >= 120.0 else (120.0 - bed_contact_area) * 0.45
    score += height_z * w_height

    # Tilt penalty unless it yields clear cosmetic/overhang gains
    if label.startswith("tilt_"):
        score += 18.0

    # Extra stability bonus for wide flat bases when goal is structural/max_quality
    score -= min(60.0, math.sqrt(max(0.0, bed_contact_area)) * 0.9)
    if goal == "structural":
        score -= min(25.0, math.sqrt(max(0.0, hull_area)) * 0.25)

    wobble_penalty = (
        max(0.0, height_to_base - 1.8) * w_wobble * 10.0
        + max(0.0, com_to_base - 1.0) * w_wobble * 6.0
        + (0.0 if com_inside else 140.0)
    )

    return {
        "label": label,
        "wobble_penalty": round(wobble_penalty, 3),
        "sacrificial_supports": False,
        "release_support": release_support,
        "rotation_3x3": [[round(float(x), 6) for x in row] for row in rot],
        "score": round(float(score), 3),
        "fits_bed": bool(fits_bed),
        "extents_mm": [round(width_x, 2), round(width_y, 2), round(height_z, 2)],
        "bed_contact_mm2": round(bed_contact_area, 2),
        "hull_area_mm2": round(hull_area, 2),
        "min_base_width_mm": round(min_base_width, 2),
        "com_xyz_mm": [round(float(x), 2) for x in raw_com],
        "com_inside_base": bool(com_inside),
        "com_margin_mm": round(com_inside_margin, 2),
        "height_to_base_ratio": round(height_to_base, 2),
        "com_to_base_ratio": round(com_to_base, 2),
        "wobble_risk": wobble_risk,
        "overhang_45_pct": round(overhang_45_pct, 2),
        "overhang_60_pct": round(overhang_60_pct, 2),
        "overhang_45_area_mm2": round(overhang_45_area, 2),
        "support_volume_cm3": round(support_col_mm3 / 1000.0, 2),
        "support_waste_pct": round(support_waste_pct, 2),
        "cosmetic_support_pct": round(cosmetic_support_pct, 2),
        "cosmetic_support_area_mm2": round(cosmetic_support_area, 2),
        "layer_step_pct": round(layer_step_pct, 1),
        "floating_islands": int(floating_islands),
        "part_volume_cm3": round(part_volume_mm3 / 1000.0, 2),
    }


def evaluate_custom_euler_orientation(
    mesh: trimesh.Trimesh,
    rotation_deg: Sequence[float],
    *,
    bed_dims_mm: Tuple[float, float, float],
    visible_mask: np.ndarray,
    quality_goal: str = "max_quality",
    release_support: bool = False,
) -> Dict[str, Any]:
    """Evaluate a custom Euler XYZ rotation `[rx, ry, rz]` (degrees) with the same physics scorer."""
    rx, ry, rz = [float(v) for v in rotation_deg[:3]]
    rot4 = trimesh.transformations.euler_matrix(
        math.radians(rx),
        math.radians(ry),
        math.radians(rz),
        axes="sxyz",
    )
    rot3 = np.asarray(rot4[:3, :3], dtype=np.float64)
    label = f"agent_euler_{rx:.0f}_{ry:.0f}_{rz:.0f}"
    return evaluate_orientation(
        mesh,
        label,
        rot3,
        bed_dims_mm=bed_dims_mm,
        visible_mask=visible_mask,
        quality_goal=quality_goal,
        release_support=release_support,
    )


def solve_orientations(
    mesh: trimesh.Trimesh,
    *,
    printer_preset: str = "Bambu Lab H2D / H2C (325x320)",
    visible_faces: str = "auto",
    install_notes: str = "",
    quality_goal: str = "max_quality",
    allow_sacrificial: bool = True,
    nozzle_mm: float = 0.4,
    release_support: bool = False,
) -> Tuple[str, List[Dict[str, Any]]]:
    """Evaluate candidate orientations and return `(effective_visible_mode, sorted_candidates)`."""
    bed_dims = parse_bed_dims(printer_preset)
    eff_vis = infer_visible_faces(visible_faces, install_notes)
    vis_mask = _compute_visible_face_mask(mesh, eff_vis)

    def _score(label: str, rot: np.ndarray) -> Dict[str, Any]:
        return evaluate_orientation(
            mesh,
            label,
            rot,
            bed_dims_mm=bed_dims,
            visible_mask=vis_mask,
            quality_goal=quality_goal,
            release_support=release_support,
        )

    scored = [_score(label, rot) for label, rot in generate_candidate_orientations(mesh)[:MAX_ORIENTATIONS]]
    scored.sort(key=_preference)
    for lead in distinct_orientations(scored)[:3]:
        base_rot = np.asarray(lead["rotation_3x3"], dtype=np.float64)
        for axis, name in (((1.0, 0.0, 0.0), "X"), ((0.0, 1.0, 0.0), "Y")):
            for sign in (1, -1):
                if len(scored) >= MAX_ORIENTATIONS:
                    break
                step = trimesh.transformations.rotation_matrix(math.radians(sign * REFINE_STEP_DEG), axis)[:3, :3]
                scored.append(_score(f"{lead['label']}{'+' if sign > 0 else '-'}{int(REFINE_STEP_DEG)}{name}", step @ base_rot))
    scored.sort(key=_preference)
    ranked = distinct_orientations(scored)
    if allow_sacrificial:
        # Angles that only fail because they would tip: try holding them with breakaway fins.
        # A tall part on easy-release supports needs them too, because those supports can let go mid-print.
        unstable = [
            c for c in ranked
            if c["fits_bed"] and ((c["wobble_risk"] != "low" and c["wobble_penalty"] > 0) or needs_stabilisers(c))
        ]
        unstable.sort(key=lambda c: (c["cosmetic_support_pct"] > outside_support_limit(c), c["score"] - c["wobble_penalty"]))
        for cand in unstable[:MAX_BRACED_TRIALS]:
            base_rot = np.asarray(cand["rotation_3x3"], dtype=np.float64)
            for axis in lean_axes(_rotate_to_bed(mesh, cand), vis_mask)[:1]:
                for lean in LEAN_ANGLES_DEG:
                    rot = trimesh.transformations.rotation_matrix(math.radians(lean), axis)[:3, :3] @ base_rot
                    pose = _score(f"{cand['label']}_lean{int(lean)}" if lean else cand["label"], rot)
                    braced = brace_candidate(mesh, pose, vis_mask, bed_dims_mm=bed_dims, nozzle_mm=nozzle_mm)
                    if braced is not None:
                        ranked.append(braced)
                        if needs_stabilisers(pose):
                            # The same pose without its stabilisers is never the better choice.
                            ranked = [c for c in ranked if c["rotation_3x3"] != pose["rotation_3x3"] or c is braced]
        ranked.sort(key=_preference)
        ranked = distinct_orientations(ranked)
    for cand in ranked:
        cand["visible_mode"] = eff_vis
    return eff_vis, ranked


def brace_candidate(
    mesh: trimesh.Trimesh,
    cand: Dict[str, Any],
    visible_mask: np.ndarray,
    *,
    bed_dims_mm: Tuple[float, float, float],
    nozzle_mm: float = 0.4,
) -> Optional[Dict[str, Any]]:
    """Return the candidate held by breakaway fins, or None when fins cannot make it stable."""
    oriented = _rotate_to_bed(mesh, cand)
    sturdy = needs_stabilisers(cand)
    fins = build_fins(oriented, visible_mask, nozzle_mm=nozzle_mm, sturdy=sturdy)
    if not fins:
        return None
    safety = rocking_safety(oriented, fins)
    if sturdy and (len(fins) < 2 or safety < MIN_ROCKING_SAFETY):  # one thin fin can still twist
        return None
    base_width, hull_area, hull = _min_rect_width_and_hull_area(braced_base(oriented, fins))
    com = np.asarray(cand["com_xyz_mm"], dtype=np.float64)
    margin = _point_in_hull_margin(com[:2], hull)
    height = float(cand["extents_mm"][2])
    ratio = height / max(base_width, 1.0)
    span = np.ptp(np.vstack([oriented.vertices, *[f.vertices for f in fins]]), axis=0)
    fits = span[2] <= bed_dims_mm[2] and sorted(span[:2]) <= sorted(bed_dims_mm[:2]) and max(span[:2]) <= max(bed_dims_mm[:2])
    if margin < 3.0 or ratio >= 2.8 or not fits:
        return None
    info = fins_summary(fins)
    return {
        **cand,
        "label": f"{cand['label']}+fins",
        "sacrificial_supports": True,
        "sacrificial_fins": info,
        "score": round(cand["score"] - cand["wobble_penalty"] + 15.0 + info["volume_cm3"], 3),
        "wobble_penalty": 0.0,
        "wobble_risk": "low",
        "extents_mm": [round(float(v), 2) for v in span],
        "hull_area_mm2": round(hull_area, 2),
        "min_base_width_mm": round(base_width, 2),
        "height_to_base_ratio": round(ratio, 2),
        "com_to_base_ratio": round(float(com[2]) / max(base_width, 1.0), 2),
        "com_inside_base": True,
        "com_margin_mm": round(margin, 2),
        "sturdy_fins": sturdy,
        "rocking_safety": safety,
    }


def needs_stabilisers(cand: Dict[str, Any]) -> bool:
    """Tall parts on easy-release supports must also be held by something that cannot peel away."""
    width = min(cand["extents_mm"][:2])
    return bool(cand.get("release_support")) and cand["extents_mm"][2] >= TALL_MM and (
        cand["extents_mm"][2] > width or cand["height_to_base_ratio"] > 1.5
    ) and cand["support_volume_cm3"] > 0.5


def outside_support_limit(cand: Dict[str, Any]) -> float:
    """Share of the outside that may touch supports before a pose counts as a poor one."""
    return RELEASE_OUTSIDE_SUPPORT_OK_PCT if cand.get("release_support") else OUTSIDE_SUPPORT_OK_PCT


def rank_sliced_poses(poses: List[Dict[str, Any]], sims: List[Dict[str, Any]], goal: str) -> List[int]:
    """Order poses again once real print time and cost are known. Poses the slicer refused go last."""

    def key(i: int) -> Tuple[bool, bool, bool, float]:
        cand, sim = poses[i], sims[i]
        total = (
            cand["score"]
            + sim["estimated_print_time_min"] / 60.0 * HOUR_WEIGHT.get(goal, 5.0)
            + float(sim.get("estimated_cost") or 0.0) * COST_WEIGHT.get(goal, 4.0)
        )
        return (sim.get("estimate_source") != "slicer", *_preference(cand)[:2], total)

    return sorted(range(len(poses)), key=key)


def put_smoothest_forward(ranked: List[Dict[str, Any]], within: int) -> List[Dict[str, Any]]:
    """Make sure the clean, stable pose with the finest layer steps is among the ones that get sliced."""
    good = [c for c in ranked if c["fits_bed"] and c["wobble_risk"] != "high" and c["cosmetic_support_pct"] <= outside_support_limit(c)]
    best = min(good, key=lambda c: c["layer_step_pct"], default=None)
    if best is None or any(c is best for c in ranked[:within]):
        return ranked
    rest = [c for c in ranked if c is not best]
    return [*rest[: within - 1], best, *rest[within - 1 :]]


def _preference(cand: Dict[str, Any]) -> Tuple[bool, bool, float]:
    """Fit first, then a clean and stable outside surface, then the weighted score."""
    clean = cand["cosmetic_support_pct"] <= outside_support_limit(cand) and cand["wobble_risk"] != "high"
    return (not cand["fits_bed"], not clean, cand["score"])


def distinct_orientations(ranked: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Drop rotations whose build direction nearly repeats a better-ranked one."""
    kept: List[Dict[str, Any]] = []
    ups: List[np.ndarray] = []
    limit = math.cos(math.radians(MIN_DISTINCT_DEG))
    for cand in ranked:
        up = np.asarray(cand["rotation_3x3"], dtype=np.float64)[2]
        if all(float(up @ other) < limit for other in ups):
            kept.append(cand)
            ups.append(up)
    return kept


def set_sacrificial_supports(
    mesh: trimesh.Trimesh,
    cand: Dict[str, Any],
    wanted: bool,
    *,
    printer_preset: str,
    quality_goal: str = "max_quality",
    nozzle_mm: float = 0.4,
) -> Dict[str, Any]:
    """Add or remove breakaway fins on a chosen pose; unchanged when fins cannot hold it."""
    if bool(cand.get("sacrificial_supports")) == wanted:
        return cand
    mode = str(cand.get("visible_mode") or "outside")
    mask = _compute_visible_face_mask(mesh, mode)
    bed = parse_bed_dims(printer_preset)
    if wanted:
        changed = brace_candidate(mesh, cand, mask, bed_dims_mm=bed, nozzle_mm=nozzle_mm) or cand
    else:
        changed = evaluate_orientation(
            mesh,
            str(cand["label"]).removesuffix("+fins"),
            np.asarray(cand["rotation_3x3"], dtype=np.float64),
            bed_dims_mm=bed,
            visible_mask=mask,
            quality_goal=quality_goal,
            release_support=bool(cand.get("release_support")),
        )
    return {**changed, "visible_mode": mode}


def apply_orientation(
    mesh: trimesh.Trimesh, candidate: Dict[str, Any], *, nozzle_mm: float = 0.4
) -> trimesh.Trimesh:
    """Return the part as it will be printed: rotated, resting on Z=0, with any breakaway fins joined."""
    out = _rotate_to_bed(mesh, candidate)
    if candidate.get("sacrificial_supports"):
        mask = _compute_visible_face_mask(mesh, str(candidate.get("visible_mode") or "outside"))
        fins = build_fins(out, mask, nozzle_mm=nozzle_mm, sturdy=bool(candidate.get("sturdy_fins")))
        if fins:
            out = merge_fins(out, fins)
    return out


def _rotate_to_bed(mesh: trimesh.Trimesh, candidate: Dict[str, Any]) -> trimesh.Trimesh:
    rot = np.asarray(candidate["rotation_3x3"], dtype=np.float64)
    out = mesh.copy()
    tf = np.eye(4, dtype=np.float64)
    tf[:3, :3] = rot
    out.apply_transform(tf)
    bounds = out.bounds
    shift = np.array([
        -(bounds[0, 0] + bounds[1, 0]) * 0.5,
        -(bounds[0, 1] + bounds[1, 1]) * 0.5,
        -bounds[0, 2],
    ], dtype=np.float64)
    out.apply_translation(shift)
    return out


def export_oriented_3mf(
    oriented_mesh: trimesh.Trimesh,
    out_path: Path,
    metadata: Dict[str, Any],
) -> None:
    """Export a valid .3mf archive with embedded `Metadata/orbitscan_print_prep.json`."""
    buf = io.BytesIO()
    oriented_mesh.export(buf, file_type="3mf")
    raw_3mf = buf.getvalue()
    if raw_3mf:
        with zipfile.ZipFile(io.BytesIO(raw_3mf), "r") as zin, zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as zout:
            for item in zin.infolist():
                zout.writestr(item, zin.read(item.filename))
            zout.writestr(
                "Metadata/orbitscan_print_prep.json",
                json.dumps(metadata, indent=2).encode("utf-8"),
            )
    else:
        raise RuntimeError("Failed to export oriented 3MF archive")
