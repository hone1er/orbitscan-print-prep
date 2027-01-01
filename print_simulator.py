# SPDX-License-Identifier: AGPL-3.0-or-later
"""Offline geometric layer-by-layer FDM print simulator + optional allowlisted slicer CLI dry-run."""

from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import trimesh

from orientation_engine import needs_stabilisers
from support_materials import release_spool_questions

# Fixed allowlist of local slicer binaries (never accept arbitrary paths over HTTP)
_SLICER_SPECS: Tuple[Dict[str, Any], ...] = (
    {
        "id": "bambu_studio",
        "name": "Bambu Studio",
        "mac_bins": (
            "/Applications/BambuStudio.app/Contents/MacOS/BambuStudio",
            "/Applications/Bambu Studio.app/Contents/MacOS/BambuStudio",
        ),
        "cli_names": ("bambu-studio", "BambuStudio"),
    },
    {
        "id": "orca_slicer",
        "name": "OrcaSlicer",
        "mac_bins": ("/Applications/OrcaSlicer.app/Contents/MacOS/OrcaSlicer",),
        "cli_names": ("orca-slicer", "OrcaSlicer"),
    },
    {
        "id": "prusa_slicer",
        "name": "PrusaSlicer",
        "mac_bins": (
            "/Applications/PrusaSlicer.app/Contents/MacOS/PrusaSlicer",
            "/Applications/Original Prusa Drivers/PrusaSlicer.app/Contents/MacOS/PrusaSlicer",
        ),
        "cli_names": ("prusa-slicer", "PrusaSlicer"),
    },
)

MATERIAL_DENSITY_G_CM3: Dict[str, float] = {
    "PLA": 1.24,
    "PLA+": 1.24,
    "PETG": 1.27,
    "PETG-CF": 1.29,
    "ASA": 1.07,
    "ABS": 1.04,
    "TPU": 1.21,
}


def detect_allowlisted_slicers() -> List[Dict[str, Any]]:
    found: List[Dict[str, Any]] = []
    for spec in _SLICER_SPECS:
        bin_path: Optional[str] = None
        if sys.platform == "darwin":
            for cand in spec["mac_bins"]:
                if Path(cand).is_file():
                    bin_path = cand
                    break
        if bin_path is None:
            for name in spec["cli_names"]:
                which = shutil.which(name)
                if which:
                    bin_path = which
                    break
        found.append({
            "id": spec["id"],
            "name": spec["name"],
            "installed": bin_path is not None,
            "path": bin_path,
        })
    return found


def _polygon_area_and_centroid(pts: np.ndarray) -> Tuple[float, np.ndarray]:
    if len(pts) < 3:
        return 0.0, pts.mean(axis=0) if len(pts) else np.zeros(2, dtype=np.float64)
    x = pts[:, 0]
    y = pts[:, 1]
    cross = x * np.roll(y, -1) - np.roll(x, -1) * y
    signed_area = 0.5 * float(np.sum(cross))
    if abs(signed_area) < 1e-6:
        return 0.0, pts.mean(axis=0)
    cx = float(np.sum((x + np.roll(x, -1)) * cross) / (6.0 * signed_area))
    cy = float(np.sum((y + np.roll(y, -1)) * cross) / (6.0 * signed_area))
    return abs(signed_area), np.array([cx, cy], dtype=np.float64)


def _sample_slab_metrics(
    mesh: trimesh.Trimesh,
    z_levels: np.ndarray,
) -> List[Dict[str, Any]]:
    """Slice mesh into horizontal planes and measure cross-section area + centroid cheaply."""
    layers: List[Dict[str, Any]] = []
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    v_z = verts[:, 2]
    f_z_min = v_z[faces].min(axis=1)
    f_z_max = v_z[faces].max(axis=1)

    for z in z_levels:
        zf = float(z)
        # Try exact planar section first on modest meshes; fallback to triangle-slab bounding estimate
        area = 0.0
        centroid = np.zeros(2, dtype=np.float64)
        span_xy = np.zeros(2, dtype=np.float64)
        active_mask = (f_z_min <= zf) & (f_z_max >= zf)
        if np.any(active_mask):
            active_verts = verts[faces[active_mask].reshape(-1)]
            pts_xy = active_verts[:, :2]
            span_xy = np.ptp(pts_xy, axis=0)
            centroid = pts_xy.mean(axis=0)
            if len(faces) <= 50_000:
                try:
                    sec = mesh.section(plane_origin=[0.0, 0.0, zf], plane_normal=[0.0, 0.0, 1.0])
                    if sec is not None:
                        p2d, _ = sec.to_2D()
                        for poly in p2d.polygons_full:
                            area += float(poly.area)
                except Exception:
                    area = 0.0
            if area <= 1e-3:
                # Fallback approximate cross-section area from active triangle XY hull/bbox
                area = max(0.0, float(span_xy[0] * span_xy[1]) * 0.55)
        layers.append({
            "z_mm": round(zf, 2),
            "area_mm2": round(area, 2),
            "centroid_xy": [round(float(centroid[0]), 2), round(float(centroid[1]), 2)],
            "span_xy_mm": [round(float(span_xy[0]), 2), round(float(span_xy[1]), 2)],
        })
    return layers


def _estimate_min_thin_wall_mm(mesh: trimesh.Trimesh) -> Optional[float]:
    """Quick inward ray check on a bounded face sample to detect walls narrower than 2 perimeters."""
    if len(mesh.faces) == 0:
        return None
    sample_n = min(64, len(mesh.faces))
    idx = np.linspace(0, len(mesh.faces) - 1, sample_n, dtype=int)
    centers = mesh.triangles_center[idx]
    normals = mesh.face_normals[idx]
    # Offset slightly inward so ray exits opposite wall
    origins = centers - normals * 0.05
    directions = -normals
    try:
        locs, ray_idx, _ = mesh.ray.intersects_location(
            ray_origins=origins,
            ray_directions=directions,
            multiple_hits=False,
        )
    except Exception:
        return None
    if len(locs) == 0:
        return None
    dists = np.linalg.norm(locs - origins[ray_idx], axis=1) + 0.05
    valid = dists[(dists >= 0.15) & (dists <= 200.0)]
    if len(valid) == 0:
        return None
    return round(float(np.percentile(valid, 10)), 2)


def _material_matches_spool(requested_material: str, tray_material: str) -> bool:
    req = str(requested_material or "").upper().strip()
    tray = str(tray_material or "").upper().strip()
    if not req or not tray:
        return False
    if req == tray:
        return True
    if req == "PLA" and tray == "PLA+":
        return True
    return req == "PLA+" and tray == "PLA"


def printer_readiness_questions(
    settings: Dict[str, Any],
    printer_context: Dict[str, Any],
    part_filament: Optional[Dict[str, Any]],
    needed_grams: float,
    release_grams: float = 20.0,
) -> List[str]:
    """Ask about anything the printer reports that conflicts with the planned filament or nozzle."""
    questions: List[str] = []
    material = str(settings.get("material") or "PETG").upper()
    nozzle_mm = float(settings.get("nozzle_mm") or 0.4)
    p_name = str(printer_context.get("printer_name") or "printer")
    synced_fils = [t for t in (printer_context.get("synced_filaments") or []) if isinstance(t, dict)]
    synced_nozs = [n for n in (printer_context.get("synced_nozzles") or []) if isinstance(n, dict)]

    if synced_fils:
        pf = part_filament if isinstance(part_filament, dict) else {}
        req_slot = str(pf.get("filament_slot") or settings.get("filament_slot") or "").strip()
        explicit_slot = req_slot and req_slot not in ("auto_match", "printer_default", "inherit_part")
        # Same preference as Studio's auto-match: the active spool, then the fullest.
        matching_trays = sorted(
            (t for t in synced_fils if _material_matches_spool(material, str(t.get("material") or ""))),
            key=lambda t: (not t.get("is_active"), -(t["remain_pct"] if t.get("remain_pct") is not None else 50)),
        )
        unidentified = {
            str(s.get("slot_key") or ""): str(s.get("slot_label") or s.get("slot_key") or "")
            for s in (printer_context.get("unidentified_slots") or [])
            if isinstance(s, dict)
        }

        def _fmt_tray(t: Dict[str, Any]) -> str:
            lbl = str(t.get("slot_label") or t.get("slot_key") or "?")
            nm = str(t.get("filament_name") or t.get("material") or "")
            col = str(t.get("color_name") or "").strip()
            rem = t.get("remain_pct")
            rem_s = f", {rem}%" if isinstance(rem, (int, float)) else ""
            col_s = f" {col}" if col else ""
            return f"{lbl} ({nm}{col_s}{rem_s})"

        matched_tray: Optional[Dict[str, Any]] = None
        if explicit_slot:
            matched_tray = next((t for t in synced_fils if str(t.get("slot_key") or "") == req_slot), None)
            if matched_tray is None:
                avail = ", ".join(_fmt_tray(t) for t in (matching_trays or synced_fils)[:4])
                hint_slot = str((matching_trays[0] if matching_trays else synced_fils[0]).get("slot_label") or "A1")
                if req_slot in unidentified:
                    q = (
                        f"Slot {unidentified[req_slot]} on {p_name} holds a spool, but the printer does not know its filament type. "
                        f"Reply 'approve' if it is {material} with at least {needed_grams * 1.15:.0f} g left, or 'use {hint_slot}' to switch. Identified spools: {avail}."
                    )
                else:
                    q = (
                        f"{p_name} does not report a spool in the selected slot '{req_slot}'. "
                        f"Available: {avail}. Load the spool, reply 'use {hint_slot}', or reply 'approve' to continue."
                    )
                questions.append(q)
            elif not _material_matches_spool(material, str(matched_tray.get("material") or "")):
                q = (
                    f"Loaded spool in {_fmt_tray(matched_tray)} is {matched_tray.get('material')}, "
                    f"not planned {material}. Swap spools, reply 'approve' to use it anyway, or pick another slot."
                )
                questions.append(q)
        elif not matching_trays:
            avail = ", ".join(_fmt_tray(t) for t in synced_fils[:4])
            q = (
                f"No {material} filament is loaded on {p_name} (available: {avail}). "
                f"Load {material} or reply 'approve' to continue with default."
            )
            questions.append(q)
        else:
            matched_tray = matching_trays[0]

        if matched_tray is not None:
            rem = matched_tray.get("remain_pct")
            if isinstance(rem, (int, float)):
                est_rem_g = (float(rem) / 100.0) * 1000.0
                if rem <= 10 or est_rem_g < needed_grams * 1.15:
                    others = [t for t in matching_trays if str(t.get("slot_key") or "") != str(matched_tray.get("slot_key") or "")]
                    alt_txt = f" Other loaded options: {', '.join(_fmt_tray(t) for t in others[:3])}." if others else ""
                    q = (
                        f"Spool {_fmt_tray(matched_tray)} is low (~{est_rem_g:.0f} g est. left vs ~{needed_grams:.0f} g needed)."
                        f"{alt_txt} Reply 'use <slot>' to switch, load a fuller spool, or reply 'approve'."
                    )
                    questions.append(q)

    release = settings.get("release_support")
    if release:
        questions.extend(release_spool_questions(release, printer_context, release_grams, material))

    if synced_nozs:
        installed_dias = sorted({
            round(float(n["diameter_mm"]), 2)
            for n in synced_nozs
            if n.get("installed", True) and n.get("diameter_mm") is not None
        })
        if installed_dias and all(abs(d - nozzle_mm) > 0.05 for d in installed_dias):
            inst_str = ", ".join(f"{d:.1f} mm" for d in installed_dias)
            nearest = min(installed_dias, key=lambda d: abs(d - nozzle_mm))
            q = (
                f"{p_name} reports no {nozzle_mm:.1f} mm nozzle (it reports: {inst_str}). "
                f"Swap the nozzle, reply 'use {nearest:.1f}mm' to re-prep for the installed nozzle, "
                "or reply 'approve' to proceed anyway."
            )
            questions.append(q)
    return questions


def _readiness_check(questions: List[str], printer_context: Dict[str, Any]) -> Dict[str, Any]:
    name = str(printer_context.get("printer_name") or "printer")
    return {
        "id": "printer_readiness",
        "label": "Printer Hardware & Filament Readiness",
        "status": "WARN" if questions else "PASS",
        "detail": " ".join(questions) or f"Loaded consumables and nozzle match on {name}.",
    }


def _use_measured_support_share(sim_report: Dict[str, Any], slicer_check: Dict[str, Any]) -> None:
    """Replace the support check guessed from the shape, which is often far too high for tall poses."""
    share, tower = slicer_check["support_share_pct"], slicer_check.get("tower_share_pct") or 0.0
    status = "FAIL" if share > 70.0 else ("WARN" if share > 50.0 else "PASS")
    detail = f"Supports use {share:.0f}% of the filament, measured by the slicer"
    detail += f", and the prime tower {tower:.0f}%." if tower >= 1.0 else "."
    sim_report["support_waste_pct"] = share
    label = "Support Efficiency"
    sim_report["checks"] = [
        {**c, "status": status, "detail": detail} if c.get("id") == "support_waste" else c for c in sim_report.get("checks", [])
    ]
    sim_report["issues"] = [i for i in sim_report.get("issues", []) if label not in i]
    if status != "PASS":
        sim_report["issues"].append(f"[{status}] {label}: {detail}")
    statuses = [c["status"] for c in sim_report["checks"]]
    sim_report["verdict"] = next((v for v in ("FAIL", "WARN") if v in statuses), "PASS")


def apply_slicer_estimate(
    sim_report: Dict[str, Any],
    slicer_check: Dict[str, Any],
    settings: Dict[str, Any],
    printer_context: Optional[Dict[str, Any]],
    part_filament: Optional[Dict[str, Any]],
) -> None:
    """Replace the rough geometric weight and time with the slicer's, then re-check the spool against them."""
    if not slicer_check.get("weight_g"):
        return
    sim_report["estimated_total_grams"] = slicer_check["weight_g"]
    if slicer_check.get("prediction_min"):
        sim_report["estimated_print_time_min"] = slicer_check["prediction_min"]
    sim_report["estimated_cost"] = slicer_check.get("cost")
    sim_report["estimate_source"] = "slicer"
    if slicer_check.get("support_share_pct") is not None:
        _use_measured_support_share(sim_report, slicer_check)
    if not printer_context:
        return
    grams = slicer_check.get("filament_grams") or [slicer_check["weight_g"]]
    questions = printer_readiness_questions(
        settings, printer_context, part_filament, grams[0], *(grams[1:2] if settings.get("release_support") else [])
    )
    sim_report["decision_questions"] = questions + list(sim_report.get("pose_questions") or [])
    check = _readiness_check(questions, printer_context)
    sim_report["checks"] = [c for c in sim_report.get("checks", []) if c.get("id") != check["id"]] + [check]
    sim_report["issues"] = [i for i in sim_report.get("issues", []) if check["label"] not in i]
    if questions:
        sim_report["issues"].append(f"[WARN] {check['label']}: {check['detail']}")
        if sim_report.get("verdict") == "PASS":
            sim_report["verdict"] = "WARN"


_EXTRUDE_RE = re.compile(rb" E(\d*\.?\d+)")


def _feature_shares(gcode: Iterable[bytes]) -> Dict[str, float]:
    """Share of the extruded filament that went into supports and into the prime tower, in percent."""
    used = {"support": 0.0, "tower": 0.0, "part": 0.0}
    kind = "part"
    for line in gcode:
        if line.startswith(b"; FEATURE:"):
            name = line[10:].strip()
            kind = "support" if name.startswith(b"Support") else ("tower" if name == b"Prime tower" else "part")
        elif line.startswith((b"G1 ", b"G2 ", b"G3 ")):
            match = _EXTRUDE_RE.search(line)
            if match:
                used[kind] += float(match.group(1))
    total = sum(used.values())
    if total <= 0:
        return {}
    return {
        "support_share_pct": round(used["support"] / total * 100.0, 1),
        "tower_share_pct": round(used["tower"] / total * 100.0, 1),
    }


def _read_slice_estimate(path_3mf: Path, cost_per_kg: Sequence[float] = ()) -> Dict[str, Any]:
    """Read filament weight, print time, and cost from a sliced `.gcode.3mf`."""
    out: Dict[str, Any] = {}
    try:
        with zipfile.ZipFile(path_3mf) as zf:
            root = ET.fromstring(zf.read("Metadata/slice_info.config"))
            gcode = next((n for n in zf.namelist() if n.endswith(".gcode")), None)
            if gcode:
                with zf.open(gcode) as lines:
                    out.update(_feature_shares(lines))
        meta = {e.get("key"): e.get("value") for e in root.findall(".//plate/metadata")}
        out["weight_g"] = round(float(meta["weight"]), 1)
        out["prediction_min"] = round(float(meta["prediction"]) / 60.0, 1)
        used = {int(e.get("id")): float(e.get("used_g")) for e in root.findall(".//plate/filament")}
        out["filament_grams"] = [round(used.get(i + 1, 0.0), 1) for i in range(max(used, default=1))]
        if cost_per_kg and all(c > 0 for c in cost_per_kg):
            out["cost"] = round(sum(used.get(i + 1, 0.0) * c / 1000.0 for i, c in enumerate(cost_per_kg)), 2)
    except (KeyError, TypeError, ValueError, OSError, zipfile.BadZipFile, ET.ParseError):
        pass
    return out


def simulate_print_geometry(
    oriented_mesh: trimesh.Trimesh,
    orientation: Dict[str, Any],
    settings: Dict[str, Any],
    *,
    printer_context: Optional[Dict[str, Any]] = None,
    part_filament: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run an offline adaptive layer-by-layer FDM simulation and return `PASS | WARN | FAIL`."""
    bounds = oriented_mesh.bounds
    ext = bounds[1] - bounds[0]
    height_z = max(float(ext[2]), 0.1)
    layer_h = max(0.08, float(settings.get("layer_height_mm") or 0.20))
    nozzle_mm = max(0.15, float(settings.get("nozzle_mm") or 0.40))
    walls = int(settings.get("walls") or 4)
    infill_pct = float(settings.get("infill_pct") or 20)
    brim_mm = float(settings.get("brim_mm") or 0)
    support_type = str(settings.get("support_type") or "none")
    material = str(settings.get("material") or "PETG").upper()

    layer_count_est = int(math.ceil(height_z / layer_h))
    n_samples = min(64, max(8, layer_count_est))
    z_levels = np.linspace(min(0.4, height_z * 0.05), max(height_z - 0.2, height_z * 0.95), n_samples)
    slabs = _sample_slab_metrics(oriented_mesh, z_levels)

    # First-layer effective support width (bed base width + brim on both sides)
    min_base_w = float(orientation.get("min_base_width_mm") or 1.0)
    eff_base_w = min_base_w + 2.0 * brim_mm
    eff_h_to_b = height_z / max(eff_base_w, 1.0)

    # Track cumulative CoM trajectory drift across layers vs effective base radius
    cum_mass = 0.0
    cum_xy = np.zeros(2, dtype=np.float64)
    max_com_drift_mm = 0.0
    max_overhang_jump_ratio = 1.0
    base_xy = np.asarray(slabs[0]["centroid_xy"], dtype=np.float64) if slabs else np.zeros(2)
    prev_area = slabs[0]["area_mm2"] if slabs else 0.0

    for slab in slabs:
        a = max(0.0, float(slab["area_mm2"]))
        c = np.asarray(slab["centroid_xy"], dtype=np.float64)
        if a > 0.0:
            cum_xy = (cum_xy * cum_mass + c * a) / (cum_mass + a)
            cum_mass += a
            drift = float(np.linalg.norm(cum_xy - base_xy))
            if drift > max_com_drift_mm:
                max_com_drift_mm = drift
        if prev_area > 5.0 and a > prev_area * 1.15:
            ratio = a / prev_area
            if ratio > max_overhang_jump_ratio:
                max_overhang_jump_ratio = ratio
        if a > 0.0:
            prev_area = a

    com_margin_with_brim = float(orientation.get("com_margin_mm") or 0.0) + brim_mm
    com_inside_eff = com_margin_with_brim >= 0.0
    tip_over_risk = (not com_inside_eff and height_z > 20.0) or (eff_h_to_b >= 5.5 and support_type != "tree_strong")

    # Filament & time estimates
    part_vol_cm3 = float(orientation.get("part_volume_cm3") or 1.0)
    shell_frac = min(0.85, max(0.22, walls * nozzle_mm / max(min_base_w, 4.0) * 1.35))
    part_solid_cm3 = part_vol_cm3 * (shell_frac + (1.0 - shell_frac) * (infill_pct / 100.0))
    support_vol_cm3 = 0.0 if support_type == "none" else float(orientation.get("support_volume_cm3") or 0.0)
    if support_type == "tree_strong":
        support_vol_cm3 *= 1.18
    elif support_type == "tree_slim":
        support_vol_cm3 *= 0.80
    elif support_type == "normal_snug":
        support_vol_cm3 *= 0.92
    density = MATERIAL_DENSITY_G_CM3.get(material, 1.24)
    part_grams = part_solid_cm3 * density
    support_grams = support_vol_cm3 * density
    total_grams = part_grams + support_grams
    waste_pct = (support_grams / max(total_grams, 1e-6)) * 100.0
    vol_rate_mm3_s = max(4.0, (nozzle_mm * layer_h * float(settings.get("outer_wall_speed_mm_s") or 80.0)) * 0.72)
    est_time_min = max(1.0, ((part_solid_cm3 + support_vol_cm3) * 1000.0) / vol_rate_mm3_s / 60.0)

    thin_wall_mm = _estimate_min_thin_wall_mm(oriented_mesh)
    min_recommended_wall_mm = round(nozzle_mm * 2.0, 2)

    checks: List[Dict[str, Any]] = []
    issues: List[str] = []

    def _add_check(cid: str, label: str, status: str, detail: str) -> None:
        checks.append({"id": cid, "label": label, "status": status, "detail": detail})
        if status in ("WARN", "FAIL"):
            issues.append(f"[{status}] {label}: {detail}")

    # 1. Build plate fit
    fits = bool(orientation.get("fits_bed", True))
    _add_check(
        "bed_fit",
        "Build Plate Fit",
        "PASS" if fits else "FAIL",
        f"Part {orientation['extents_mm'][0]}×{orientation['extents_mm'][1]}×{orientation['extents_mm'][2]} mm fits bed."
        if fits
        else f"Part {orientation['extents_mm'][0]}×{orientation['extents_mm'][1]}×{orientation['extents_mm'][2]} mm exceeds printer build volume.",
    )

    # 2. Watertightness / manifold
    wt = bool(oriented_mesh.is_watertight)
    _add_check(
        "manifold",
        "Watertight Mesh",
        "PASS" if wt else "WARN",
        "Mesh is watertight." if wt else "Mesh is not strictly watertight; slicer repair recommended.",
    )

    # 3. Stability & wobble (factoring in brim + tree_strong support bracing)
    if tip_over_risk:
        stab_status = "FAIL"
        stab_detail = f"High tip-over/wobble risk (effective H/B={eff_h_to_b:.2f}, CoM drift={max_com_drift_mm:.1f} mm, brim={brim_mm:.0f} mm)."
    elif eff_h_to_b >= 3.0 or max_com_drift_mm > max(eff_base_w * 0.42, 8.0):
        stab_status = "WARN"
        stab_detail = f"Moderate wobble risk (effective H/B={eff_h_to_b:.2f}, CoM drift={max_com_drift_mm:.1f} mm); brim={brim_mm:.0f} mm + {settings.get('tall_part_accel_cap_mm_s2')} mm/s² accel cap."
    else:
        stab_status = "PASS"
        stab_detail = f"Stable (effective H/B={eff_h_to_b:.2f}, CoM margin={com_margin_with_brim:.1f} mm w/ {brim_mm:.0f} mm brim)."
    _add_check("stability_wobble", "Tall-Part Stability & Wobble", stab_status, stab_detail)

    # 4. Support waste (thin low-profile cosmetic covers naturally use more tree support mass than solid blocks)
    cos_pct = float(orientation.get("cosmetic_support_pct") or 0.0)
    waste_fail_pct = 75.0 if (part_grams < 80.0 and cos_pct <= 5.0 and stab_status == "PASS") else 45.0
    if waste_pct > waste_fail_pct:
        w_status = "FAIL"
        w_detail = f"Excessive support waste (roughly {waste_pct:.0f}% of the filament, estimated from the shape)."
    elif waste_pct > 28.0:
        w_status = "WARN"
        w_detail = f"Elevated support waste (roughly {waste_pct:.0f}% of the filament, estimated from the shape)."
    else:
        w_status = "PASS"
        w_detail = f"Support filament share {waste_pct:.1f}% ({support_grams:.1f} g supports / {part_grams:.1f} g part)."
    _add_check("support_waste", "Support Efficiency", w_status, w_detail)

    # 5. Cosmetic surface exposure
    # Contact layers in a release material peel off cleanly, so a little more of the outside may use them.
    release = settings.get("release_support")
    cos_warn, cos_fail = (12.0, 30.0) if release else (5.0, 20.0)
    if cos_pct > cos_fail:
        c_status = "FAIL"
        c_detail = f"{cos_pct:.1f}% of visible cosmetic area touches supports."
    elif cos_pct > cos_warn:
        c_status = "WARN"
        c_detail = f"{cos_pct:.1f}% of visible cosmetic area touches supports; use fine tree interface."
    else:
        c_status = "PASS"
        c_detail = f"Only {cos_pct:.1f}% of visible cosmetic faces face support contact."
    _add_check("cosmetic_surfaces", "Cosmetic Surface Protection", c_status, c_detail)

    # 6. Thin wall reliability
    if thin_wall_mm is not None and thin_wall_mm < nozzle_mm * 1.1:
        t_status = "WARN"
        t_detail = (
            f"Detected thin wall ~{thin_wall_mm:.2f} mm (< {min_recommended_wall_mm:.2f} mm recommended "
            f"for {nozzle_mm:.2f} mm nozzle); consider a smaller nozzle or confirming wall strength."
        )
    else:
        t_status = "PASS"
        t_detail = (
            f"Thin-wall check OK (min sampled ~{thin_wall_mm:.2f} mm)."
            if thin_wall_mm is not None
            else f"Thin-wall check skipped (using {walls} wall loops)."
        )
    _add_check("thin_walls", "Wall Thickness", t_status, t_detail)

    # 7. Overhang jump / unanchored islands
    islands = int(orientation.get("floating_islands") or 0)
    if support_type == "none" and (float(orientation.get("overhang_45_pct") or 0.0) > 8.0 or islands > 0):
        o_status = "FAIL"
        o_detail = f"Unsupported overhangs ({orientation['overhang_45_pct']:.1f}%) / {islands} separate area(s) with supports disabled."
    elif max_overhang_jump_ratio > 3.5 and support_type == "none":
        o_status = "WARN"
        o_detail = f"Sharp layer area expansion ({max_overhang_jump_ratio:.1f}×) detected with no supports."
    else:
        o_status = "PASS"
        o_detail = f"Supports ({support_type}) cover {orientation['overhang_45_pct']:.1f}% overhang area in {islands} separate area(s)."
    _add_check("overhang_support", "Overhang Support Coverage", o_status, o_detail)

    # 8. Bed adhesion & warping risk (thin-rim hollow covers, large PETG/ASA/ABS footprints)
    bed_contact = float(orientation.get("bed_contact_mm2") or 0.0)
    hull_area = float(orientation.get("hull_area_mm2") or 0.0)
    bed_fill_ratio = (bed_contact / hull_area) if hull_area > 1.0 else 1.0
    ext_xy = [float(x) for x in (orientation.get("extents_mm") or [0.0, 0.0, 0.0])[:2]]
    max_xy = max(ext_xy) if ext_xy else 0.0
    brim_type = str(settings.get("brim_type") or ("outer_only" if brim_mm > 0 else "no_brim"))
    warp_mat = material in ("ABS", "ASA", "PETG", "PETG-CF")
    if hull_area > 500.0 and bed_fill_ratio < 0.35 and brim_type != "outer_and_inner":
        b_status = "WARN"
        b_detail = (
            f"Thin-rim/hollow bed contact ({bed_fill_ratio * 100:.0f}% of hull area) benefits from "
            f"outer_and_inner brim (>=5 mm); currently {brim_type} ({brim_mm:.0f} mm)."
        )
    elif max_xy > 120.0 and warp_mat and brim_mm < 4.0:
        b_status = "WARN"
        b_detail = f"Large {max_xy:.0f} mm {material} footprint with only {brim_mm:.0f} mm brim risks corner warping."
    else:
        b_status = "PASS"
        b_detail = f"Bed adhesion configured ({brim_type}, {brim_mm:.0f} mm brim; fill={bed_fill_ratio * 100:.0f}%)."
    _add_check("bed_adhesion_warp", "Bed Adhesion & Warping", b_status, b_detail)

    # 9. Extra support needs (build-plate-only risk on concave shells / high overhang % / weak angle)
    oh60 = float(orientation.get("overhang_60_pct") or 0.0)
    on_plate_only = bool(settings.get("support_on_build_plate_only", True))
    sup_thresh = int(settings.get("support_threshold_deg") or 30)
    if (oh60 > 8.0 or islands >= 2) and on_plate_only and support_type != "none":
        es_status = "WARN"
        es_detail = (
            f"Steep undersides ({oh60:.1f}% of the surface, in {islands} separate area(s)) are supported from the bed only. "
            "Tree branches usually bend around to them; check in the slicer preview that every slot and recess is reached."
            if support_type.startswith("tree")
            else f"Steep undersides ({oh60:.1f}% of the surface, in {islands} separate area(s)) are supported from the bed only. "
            "Ledges above another part of the model stay unsupported unless supports may also start on the part."
        )
    elif oh60 > 12.0 and support_type == "tree_slim" and sup_thresh > 32:
        es_status = "WARN"
        es_detail = (
            f"Steep overhangs ({oh60:.1f}% >60°) with relaxed threshold ({sup_thresh}°) on tree_slim; "
            "consider tightening to <=30° or tree_auto/normal_snug."
        )
    else:
        es_status = "PASS"
        es_detail = f"Support policy looks balanced (type={support_type}, threshold={sup_thresh}°, plate_only={on_plate_only})."
    _add_check("extra_support_needs", "Extra Support Needs", es_status, es_detail)

    # 10. Printer hardware & consumables readiness (filament slot, material, remaining %, installed nozzle)
    decision_questions: List[str] = []
    pose_questions: List[str] = []
    if release and (orientation.get("sturdy_fins") or needs_stabilisers(orientation)):
        fins = orientation.get("sacrificial_fins")
        if fins and orientation.get("sturdy_fins"):
            _add_check(
                "stabilisers",
                "Stabilisers",
                "PASS",
                f"{fins['count']} {material} stabilisers hold the part {orientation['rocking_safety']:.0f}x over the assumed rocking, even if the {release['material']} contact layers let go.",
            )
        else:
            _add_check(
                "stabilisers",
                "Stabilisers",
                "WARN",
                f"Only the {release['material']} contact layers hold this tall pose, and no {material} stabiliser is in place.",
            )
            pose_questions.append(
                f"This tall pose rests on {release['material']} contact layers that can let go if the printer shakes, and it has no {material} stabiliser. "
                "Reply 'one material' for supports that grip, describe another pose, or reply 'approve' to print it anyway."
            )
    if printer_context:
        decision_questions = printer_readiness_questions(settings, printer_context, part_filament, total_grams)
        readiness = _readiness_check(decision_questions, printer_context)
        _add_check(readiness["id"], readiness["label"], readiness["status"], readiness["detail"])

    decision_questions = decision_questions + pose_questions

    statuses = [c["status"] for c in checks]
    if "FAIL" in statuses:
        verdict = "FAIL"
    elif "WARN" in statuses:
        verdict = "WARN"
    else:
        verdict = "PASS"

    return {
        "engine": "offline_geometric_layer_sim",
        "verdict": verdict,
        "layer_count_est": layer_count_est,
        "sampled_layers": len(slabs),
        "effective_height_to_base": round(eff_h_to_b, 2),
        "max_com_drift_mm": round(max_com_drift_mm, 2),
        "max_overhang_jump_ratio": round(max_overhang_jump_ratio, 2),
        "min_wall_sampled_mm": thin_wall_mm,
        "estimated_part_grams": round(part_grams, 1),
        "estimated_support_grams": round(support_grams, 1),
        "estimated_total_grams": round(total_grams, 1),
        "support_waste_pct": round(waste_pct, 1),
        "estimated_print_time_min": round(est_time_min, 1),
        "checks": checks,
        "issues": issues,
        "decision_questions": decision_questions,
        "pose_questions": pose_questions,
        "layer_samples": slabs[:: max(1, len(slabs) // 16)],
    }


def simulate_with_local_slicer_cli(
    model_path: Path,
    work_dir: Path,
    *,
    settings: Optional[Dict[str, Any]] = None,
    printer_preset: str = "",
    part_filament: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Optional dry-run verification using an allowlisted local slicer CLI (`shell=False`) with full profiles."""
    if os.environ.get("ORBITSCAN_SKIP_SLICER_LAUNCH") == "1" or "PYTEST_CURRENT_TEST" in os.environ:
        return {"ran": False, "reason": "skipped_in_test_mode"}
    from bambu_3mf_exporter import _ensure_bambu_headless_prefs_macos, prepare_bambu_cli_profiles

    eff_settings: Dict[str, Any] = dict(settings) if isinstance(settings, dict) else {}
    eff_settings.setdefault("material", (part_filament or {}).get("material") or "PETG")
    eff_settings.setdefault("nozzle_mm", 0.4)
    eff_settings.setdefault("layer_height_mm", "0.20")
    eff_preset = printer_preset or "Bambu Lab H2D / H2C (325x320)"

    with tempfile.TemporaryDirectory(prefix="orbitscan_sim_slice_", dir=str(work_dir)) as td:
        tdir = Path(td)
        prof = prepare_bambu_cli_profiles(
            tdir,
            settings=eff_settings,
            printer_preset=eff_preset,
            part_filament=part_filament,
        )
        if prof is None:
            return {"ran": False, "reason": "no_matching_slicer_profiles"}
        _ensure_bambu_headless_prefs_macos()
        out_3mf = tdir / "dryrun.gcode.3mf"
        cmd = [
            str(prof["slicer_bin"]),
            "--allow-mix-temp",
            "--arrange", "1",
            "--ensure-on-bed",
            "--load-settings", f"{prof['machine_json']};{prof['process_json']}",
            "--load-filaments", prof["filament_arg"],
            "--slice", "0",
            "--outputdir", str(tdir),
            "--export-3mf", "dryrun.gcode.3mf",
            str(model_path),
        ]
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(tdir),
                capture_output=True,
                text=True,
                timeout=90,
                shell=False,
                check=False,
            )
            if proc.returncode == 0 and out_3mf.is_file() and out_3mf.stat().st_size > 0:
                return {
                    "ran": True,
                    "slicer": prof["slicer_name"],
                    "sliced_bytes": out_3mf.stat().st_size,
                    "ok": True,
                    "filament_cost_per_kg": prof["filament_cost_per_kg"],
                    **_read_slice_estimate(out_3mf, prof["filament_cost_per_kg"]),
                }
            return {
                "ran": True,
                "slicer": prof["slicer_name"],
                "ok": False,
                "reason": (proc.stderr or proc.stdout or f"exit {proc.returncode}")[:240],
            }
        except Exception as exc:
            return {"ran": True, "slicer": prof["slicer_name"], "ok": False, "reason": str(exc)[:240]}
