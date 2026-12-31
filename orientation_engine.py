# SPDX-License-Identifier: AGPL-3.0-or-later
"""Multi-objective FDM build orientation solver.

Scores candidate orientations across:
- Cosmetic surface protection (keeping support scars off visible installed faces)
- Tall-part anti-wobble stability (base hull contact, min rotated width, CoM ratio & containment)
- Support strength vs. waste (overhang area >45°/>60°, floating islands, estimated support column volume)
- Print height efficiency and build-plate fit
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
from scipy.spatial import ConvexHull

PRINTER_BEDS_MM: Dict[str, Tuple[float, float, float]] = {
    "Bambu Lab H2D / H2C (325x320)": (325.0, 320.0, 325.0),
    "Bambu Lab X1C / P1S / P1P (256x256)": (256.0, 256.0, 256.0),
    "Bambu Lab A1 (256x256)": (256.0, 256.0, 256.0),
    "Bambu Lab A1 Mini (180x180)": (180.0, 180.0, 180.0),
    "Generic 220x220 Bed": (220.0, 220.0, 220.0),
}

DEFAULT_BED_MM = (325.0, 320.0, 325.0)
VISIBLE_FACE_MODES = ("auto", "top", "front", "top_and_front", "outer_sides", "none_functional")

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
    has_top = any(k in notes for k in ("top", "lid", "cap", "cover", "logo", "emblem", "text", "bezel"))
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
    if any(k in notes for k in ("outer", "exterior", "sleeve", "housing", "shell", "enclosure", "sides")):
        return "outer_sides"
    return "top_and_front"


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


def _compute_visible_face_mask(orig_normals: np.ndarray, visible_mode: str) -> np.ndarray:
    """Mask of original mesh faces treated as visible cosmetic surfaces after installation."""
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
    # top_and_front (default cosmetic assumption)
    return (nz >= 0.60) | (ny <= -0.60)


def _rotation_signature(rot: np.ndarray) -> Tuple[int, ...]:
    return tuple(int(round(float(x) * 100)) for x in rot.reshape(-1))


def generate_candidate_orientations(
    mesh: trimesh.Trimesh,
    *,
    max_planar_faces: int = 4,
    include_tilts: bool = True,
) -> List[Tuple[str, np.ndarray]]:
    """Build deduplicated candidate rotations: 6 cardinals, top planar faces -> -Z, plus cosmetic tilts."""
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
        for deg in (30.0, 45.0):
            rad = math.radians(deg)
            _add(f"tilt_X_{int(deg)}deg", trimesh.transformations.rotation_matrix(rad, [1.0, 0.0, 0.0])[:3, :3])
            _add(f"tilt_-X_{int(deg)}deg", trimesh.transformations.rotation_matrix(-rad, [1.0, 0.0, 0.0])[:3, :3])
            _add(f"tilt_Y_{int(deg)}deg", trimesh.transformations.rotation_matrix(rad, [0.0, 1.0, 0.0])[:3, :3])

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
) -> Dict[str, Any]:
    """Score one candidate rotation on cosmetic protection, stability, support waste, and fit."""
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
    w_wobble = 6.0 if goal in ("max_quality", "structural") else 4.0
    w_waste = 1.6 if goal == "fast_draft" else 1.1
    w_overhang = 2.0 if goal == "max_quality" else 1.3
    w_height = 0.14 if goal == "fast_draft" else 0.06

    score = (
        0.0 if fits_bed else 5000.0
    )
    score += cosmetic_support_pct * w_cosmetic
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

    return {
        "label": label,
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
    )


def solve_orientations(
    mesh: trimesh.Trimesh,
    *,
    printer_preset: str = "Bambu Lab H2D / H2C (325x320)",
    visible_faces: str = "auto",
    install_notes: str = "",
    quality_goal: str = "max_quality",
) -> Tuple[str, List[Dict[str, Any]]]:
    """Evaluate candidate orientations and return `(effective_visible_mode, sorted_candidates)`."""
    bed_dims = parse_bed_dims(printer_preset)
    eff_vis = infer_visible_faces(visible_faces, install_notes)
    vis_mask = _compute_visible_face_mask(np.asarray(mesh.face_normals, dtype=np.float64), eff_vis)
    raw_cands = generate_candidate_orientations(mesh)
    scored = [
        evaluate_orientation(
            mesh,
            label,
            rot,
            bed_dims_mm=bed_dims,
            visible_mask=vis_mask,
            quality_goal=quality_goal,
        )
        for label, rot in raw_cands
    ]
    scored.sort(key=lambda c: (not c["fits_bed"], c["score"]))
    return eff_vis, scored


def apply_orientation(mesh: trimesh.Trimesh, candidate: Dict[str, Any]) -> trimesh.Trimesh:
    """Return a copy rotated by `candidate["rotation_3x3"]`, centered in XY, resting on Z=0."""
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
