# SPDX-License-Identifier: AGPL-3.0-or-later
"""Pure-Python 4-panel dark-mode orientation & support preview PNG generator (Pillow + numpy)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import trimesh
from PIL import Image, ImageDraw

BG = (11, 17, 32)
CARD = (17, 24, 39)
BORDER = (45, 55, 72)
TEXT = (226, 232, 240)
MUTED = (148, 163, 184)
GREEN = (52, 211, 153)
CYAN = (34, 211, 238)
AMBER = (251, 191, 36)
RED = (248, 113, 113)
SLATE = (100, 116, 139)


def _project_points(
    verts: np.ndarray,
    view: str,
    box: Tuple[int, int, int, int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Project to unmirrored screen pixels; a larger depth is closer to the viewer."""
    x0, y0, x1, y1 = box
    w = max(1, x1 - x0 - 24)
    h = max(1, y1 - y0 - 40)
    if view == "front":
        px, py, depth = verts[:, 0], verts[:, 2], -verts[:, 1]
    elif view == "side":
        px, py, depth = verts[:, 1], verts[:, 2], verts[:, 0]
    elif view == "top":
        px, py, depth = verts[:, 0], verts[:, 1], verts[:, 2]
    else:  # iso, or iso_below to look up at overhangs and bed contact
        az, el = math.radians(38.0), math.radians(-28.0 if view == "iso_below" else 28.0)
        ca, sa = math.cos(az), math.sin(az)
        ce, se = math.cos(el), math.sin(el)
        rx = verts[:, 0] * ca - verts[:, 1] * sa
        ry = verts[:, 0] * sa + verts[:, 1] * ca
        px = rx
        py = verts[:, 2] * ce + ry * se
        depth = verts[:, 2] * se - ry * ce

    pmin_x, pmax_x = float(px.min()), float(px.max())
    pmin_y, pmax_y = float(py.min()), float(py.max())
    scale = min(w / max(pmax_x - pmin_x, 1e-3), h / max(pmax_y - pmin_y, 1e-3))
    cx = (x0 + x1) * 0.5
    cy = (y0 + y1 + 14) * 0.5
    sx = cx + (px - (pmin_x + pmax_x) * 0.5) * scale
    sy = cy - (py - (pmin_y + pmax_y) * 0.5) * scale
    return np.stack([sx, sy], axis=1), depth


def _sample_surface(verts: np.ndarray, faces: np.ndarray, count: int = 260_000) -> Tuple[np.ndarray, np.ndarray]:
    """Spread points evenly over the surface, so dense meshes draw as solids at a fixed cost."""
    tri = verts[faces]
    areas = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    if areas.sum() <= 0:
        return np.empty((0, 3)), np.empty(0, dtype=np.int64)
    rng = np.random.default_rng(0)
    idx = rng.choice(len(faces), size=count, p=areas / areas.sum())
    u, v = rng.random((2, count, 1))
    flip = (u + v) > 1
    u, v = np.where(flip, 1 - u, u), np.where(flip, 1 - v, v)
    picked = tri[idx]
    return picked[:, 0] + u * (picked[:, 1] - picked[:, 0]) + v * (picked[:, 2] - picked[:, 0]), idx


def _face_colors(normals: np.ndarray, center_z: np.ndarray) -> np.ndarray:
    """Color faces by print role, lightly shaded so the shape stays readable."""
    nz = normals[:, 2]
    colors = np.full((len(normals), 3), SLATE, dtype=np.float64)
    colors[nz >= 0.65] = CYAN
    needs_support = (center_z > 0.8) & (nz < -0.707)
    colors[needs_support] = AMBER
    colors[needs_support & (nz < -0.85)] = RED
    colors[(center_z <= 0.6) & (nz <= -0.85)] = GREEN
    light = np.array([0.35, -0.55, 0.76])
    shade = 0.62 + 0.38 * np.abs(normals @ (light / np.linalg.norm(light)))
    return np.clip(colors * shade[:, None], 0, 255).astype(np.uint8)


def _draw_surface(
    img: Image.Image,
    points: np.ndarray,
    normals: np.ndarray,
    colors: np.ndarray,
    view: str,
    box: Tuple[int, int, int, int],
) -> None:
    if len(points) == 0:
        return
    pts2d, depth = _project_points(points, view, box)
    facing = _project_points(normals, view, box)[1] > 0  # hide faces that point away
    order = np.argsort(depth, kind="stable")  # nearest points are written last
    order = order[facing[order]]
    px = np.round(pts2d[order]).astype(np.int64)
    canvas = np.array(img)
    for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
        x = np.clip(px[:, 0] + dx, box[0] + 1, box[2] - 1)
        y = np.clip(px[:, 1] + dy, box[1] + 1, box[3] - 1)
        canvas[y, x] = colors[order]
    img.paste(Image.fromarray(canvas))


def render_orientation_preview(
    oriented_mesh: trimesh.Trimesh,
    orientation: Dict[str, Any],
    settings: Dict[str, Any],
    sim_report: Dict[str, Any],
    out_path: Path,
) -> Path:
    """Render a 960×640 4-panel dark-mode PNG highlighting bed contact, overhangs, and cosmetic faces."""
    img = Image.new("RGB", (960, 640), BG)
    draw = ImageDraw.Draw(img)

    verts = np.asarray(oriented_mesh.vertices, dtype=np.float64)
    faces = np.asarray(oriented_mesh.faces, dtype=np.int64)
    points, face_idx = _sample_surface(verts, faces)
    normals = np.asarray(oriented_mesh.face_normals, dtype=np.float64)
    colors = _face_colors(normals, np.asarray(oriented_mesh.triangles_center)[:, 2])[face_idx]

    panels = [
        ("ISO (Oriented)", "iso", (16, 52, 472, 328)),
        ("FRONT (seen from -Y)", "front", (488, 52, 944, 328)),
        ("SIDE (seen from +X)", "side", (16, 344, 472, 620)),
        ("TOP (+Z Bed Footprint)", "top", (488, 344, 944, 620)),
    ]

    verdict = str(sim_report.get("verdict") or "PASS")
    v_color = GREEN if verdict == "PASS" else (AMBER if verdict == "WARN" else RED)
    header = (
        f"Print Prep: {orientation['label']} | Verdict: {verdict} | "
        f"{settings['material']} {settings['layer_height_mm']}mm · {settings['walls']}w · "
        f"{settings['infill_pct']}% {settings['infill_pattern']} · {settings['support_type']} · brim {settings['brim_mm']}mm"
    )
    draw.text((20, 18), header, fill=v_color)

    for title, view_key, box in panels:
        x0, y0, x1, y1 = box
        draw.rounded_rectangle(box, radius=10, fill=CARD, outline=BORDER, width=1)
        draw.text((x0 + 12, y0 + 8), title, fill=TEXT)
        _draw_surface(img, points, normals[face_idx], colors, view_key, box)
        draw = ImageDraw.Draw(img)

    legend = "GREEN: Bed Contact   CYAN: Upper Visible   AMBER/RED: Overhang / Support"
    draw.text((20, 622), legend, fill=MUTED)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, "PNG")
    return out_path


def render_orientation_comparison_sheet(
    mesh: trimesh.Trimesh,
    candidates: List[Dict[str, Any]],
    out_path: Path,
) -> Path:
    """Render a 960x640 2x2 dark-mode comparison grid of up to the top 4 candidate orientations."""
    img = Image.new("RGB", (960, 640), BG)
    draw = ImageDraw.Draw(img)
    draw.text(
        (20, 16),
        "Orientation Comparison (top candidates: left seen from above, right seen from below)",
        fill=CYAN,
    )

    quadrants = [
        (16, 48, 472, 326),
        (488, 48, 944, 326),
        (16, 342, 472, 620),
        (488, 342, 944, 620),
    ]
    base_verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    base_normals = np.asarray(mesh.face_normals, dtype=np.float64)
    points, face_idx = _sample_surface(base_verts, faces)

    for idx, box in enumerate(quadrants):
        x0, y0, x1, y1 = box
        draw.rounded_rectangle(box, radius=10, fill=CARD, outline=BORDER, width=1)
        if idx >= len(candidates):
            draw.text((x0 + 16, y0 + 16), f"#{idx} (no candidate)", fill=MUTED)
            continue
        cand = candidates[idx]
        ext = cand.get("extents_mm") or [0, 0, 0]
        label = str(cand.get("label") or f"cand_{idx}")
        draw.text((x0 + 10, y0 + 8), f"#{idx} {label}  {ext[0]:.0f}x{ext[1]:.0f}x{ext[2]:.0f} mm", fill=TEXT)
        draw.text(
            (x0 + 10, y0 + 24),
            f"height/base {cand.get('height_to_base_ratio', 0):.2f}   overhang {cand.get('overhang_45_pct', 0):.0f}%   "
            f"on visible faces {cand.get('cosmetic_support_pct', 0):.1f}%   support waste {cand.get('support_waste_pct', 0):.0f}%",
            fill=MUTED,
        )
        rot = np.asarray(cand.get("rotation_3x3") or np.eye(3), dtype=np.float64)
        floor_z = float((base_verts @ rot.T)[:, 2].min()) if len(base_verts) else 0.0
        center_z = (base_verts @ rot.T)[faces].mean(axis=1)[:, 2] - floor_z
        normals = base_normals @ rot.T
        colors = _face_colors(normals, center_z)[face_idx]
        mid = (x0 + x1) // 2
        for view_key, half in (("iso", (x0, y0 + 26, mid, y1)), ("iso_below", (mid, y0 + 26, x1, y1))):
            _draw_surface(img, points @ rot.T, normals[face_idx], colors, view_key, half)
        draw = ImageDraw.Draw(img)

    legend = "GREEN: Bed Contact   CYAN: Upper Visible   AMBER/RED: Overhang / Support"
    draw.text((20, 622), legend, fill=MUTED)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, "PNG")
    return out_path
