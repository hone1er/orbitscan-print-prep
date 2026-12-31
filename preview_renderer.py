# SPDX-License-Identifier: AGPL-3.0-or-later
"""Pure-Python 4-panel dark-mode orientation & support preview PNG generator (Pillow + numpy)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Tuple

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
    x0, y0, x1, y1 = box
    w = max(1, x1 - x0 - 24)
    h = max(1, y1 - y0 - 40)
    if view == "front":
        px, py, depth = verts[:, 0], verts[:, 2], verts[:, 1]
    elif view == "side":
        px, py, depth = verts[:, 1], verts[:, 2], -verts[:, 0]
    elif view == "top":
        px, py, depth = verts[:, 0], verts[:, 1], verts[:, 2]
    else:  # iso
        az, el = math.radians(38.0), math.radians(28.0)
        ca, sa = math.cos(az), math.sin(az)
        ce, se = math.cos(el), math.sin(el)
        rx = verts[:, 0] * ca - verts[:, 1] * sa
        ry = verts[:, 0] * sa + verts[:, 1] * ca
        px = rx
        py = verts[:, 2] * ce - ry * se
        depth = verts[:, 2] * se + ry * ce

    pmin_x, pmax_x = float(px.min()), float(px.max())
    pmin_y, pmax_y = float(py.min()), float(py.max())
    scale = min(w / max(pmax_x - pmin_x, 1e-3), h / max(pmax_y - pmin_y, 1e-3))
    cx = (x0 + x1) * 0.5
    cy = (y0 + y1 + 14) * 0.5
    sx = cx + (px - (pmin_x + pmax_x) * 0.5) * scale
    sy = cy - (py - (pmin_y + pmax_y) * 0.5) * scale
    return np.stack([sx, sy], axis=1), depth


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

    # Downsample faces if mesh is huge to keep rendering snappy
    verts = np.asarray(oriented_mesh.vertices, dtype=np.float64)
    faces = np.asarray(oriented_mesh.faces, dtype=np.int64)
    normals = np.asarray(oriented_mesh.face_normals, dtype=np.float64)
    centers = oriented_mesh.triangles_center
    if len(faces) > 2500:
        step = max(1, len(faces) // 2500)
        sel = np.arange(0, len(faces), step)
    else:
        sel = np.arange(len(faces))

    face_colors = []
    for idx in sel:
        nz = float(normals[idx, 2])
        cz = float(centers[idx, 2])
        if cz <= 0.6 and nz <= -0.85:
            face_colors.append(GREEN)  # Bed contact
        elif cz > 0.8 and nz < -0.707:
            face_colors.append(RED if nz < -0.85 else AMBER)  # Needs support
        elif nz >= 0.65:
            face_colors.append(CYAN)  # Upper visible cosmetic surface
        else:
            face_colors.append(SLATE)

    panels = [
        ("ISO (Oriented)", "iso", (16, 52, 472, 328)),
        ("FRONT (+Y View)", "front", (488, 52, 944, 328)),
        ("SIDE (+X View)", "side", (16, 344, 472, 620)),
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
        if len(verts) == 0 or len(sel) == 0:
            continue
        pts2d, depth = _project_points(verts, view_key, box)
        f_sel = faces[sel]
        f_depth = depth[f_sel].mean(axis=1)
        order = np.argsort(f_depth)
        for oidx in order:
            tri = f_sel[oidx]
            poly = [
                (float(pts2d[tri[0], 0]), float(pts2d[tri[0], 1])),
                (float(pts2d[tri[1], 0]), float(pts2d[tri[1], 1])),
                (float(pts2d[tri[2], 0]), float(pts2d[tri[2], 1])),
            ]
            col = face_colors[oidx]
            draw.polygon(poly, fill=col)

    legend = "GREEN: Bed Contact   CYAN: Upper Visible   AMBER/RED: Overhang / Support"
    draw.text((20, 622), legend, fill=MUTED)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, "PNG")
    return out_path
