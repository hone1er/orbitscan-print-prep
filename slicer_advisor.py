# SPDX-License-Identifier: AGPL-3.0-or-later
"""Physics-based FDM slicer settings advisor and simulation feedback tuner."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from support_materials import apply_release_support

VALID_INFILL_PATTERNS = ("gyroid", "cubic", "adaptive_cubic", "rectilinear")
VALID_SUPPORT_TYPES = ("none", "tree_slim", "tree_auto", "tree_strong", "normal_snug")
VALID_BRIM_TYPES = ("no_brim", "outer_only", "outer_and_inner")
VALID_LAYER_HEIGHTS = ("0.12", "0.16", "0.20", "0.24", "0.28")
VALID_NOZZLES = (0.2, 0.4, 0.6, 0.8)


def select_optimal_nozzle(
    orientation: Dict[str, Any],
    *,
    requested_nozzle: Any = 0.4,
    quality_goal: str = "max_quality",
    notes: str = "",
) -> float:
    """Resolve requested nozzle diameter or auto-select for cost × quality × repeatability."""
    raw = str(requested_nozzle or "0.4").strip().lower()
    if raw == "auto":
        extents = [float(x) for x in (orientation.get("extents_mm") or [50.0, 50.0, 20.0])]
        max_dim = max(extents)
        low_notes = str(notes or "").lower()
        if any(k in low_notes for k in ("micro", "miniature", "fine text", "tiny gear", "0.2mm", "0.2 mm")):
            return 0.2
        if (
            max_dim > 120.0
            and str(quality_goal or "").lower() in ("structural", "fast_draft")
            and not any(k in low_notes for k in ("fine", "logo", "text", "snap", "thin", "emboss"))
        ):
            return 0.6
        return 0.4
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return 0.4
    return min(VALID_NOZZLES, key=lambda n: abs(n - val))

MATERIAL_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "PLA": {"support_top_z_mm": 0.20, "interface_layers": 3, "outer_wall_speed": 120, "bed_temp_c": 60, "nozzle_temp_c": 220},
    "PLA+": {"support_top_z_mm": 0.20, "interface_layers": 3, "outer_wall_speed": 120, "bed_temp_c": 60, "nozzle_temp_c": 220},
    "PETG": {"support_top_z_mm": 0.24, "interface_layers": 2, "outer_wall_speed": 90, "bed_temp_c": 80, "nozzle_temp_c": 250},
    "PETG-CF": {"support_top_z_mm": 0.26, "interface_layers": 2, "outer_wall_speed": 80, "bed_temp_c": 80, "nozzle_temp_c": 255},
    "ASA": {"support_top_z_mm": 0.24, "interface_layers": 2, "outer_wall_speed": 90, "bed_temp_c": 100, "nozzle_temp_c": 260},
    "ABS": {"support_top_z_mm": 0.24, "interface_layers": 2, "outer_wall_speed": 90, "bed_temp_c": 100, "nozzle_temp_c": 260},
    "TPU": {"support_top_z_mm": 0.28, "interface_layers": 2, "outer_wall_speed": 45, "bed_temp_c": 45, "nozzle_temp_c": 225},
}


def recommend_slicer_settings(
    orientation: Dict[str, Any],
    *,
    material: str = "PETG",
    quality_goal: str = "max_quality",
    nozzle_mm: Any = 0.4,
    notes: str = "",
    part_filament: Dict[str, Any] | None = None,
    release: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compute reliable, waste-conscious FDM slicer settings from orientation geometry."""
    pf = part_filament if isinstance(part_filament, dict) else {}
    mat = str(pf.get("material") or material or "PETG").upper().strip()
    mat_info = MATERIAL_DEFAULTS.get(mat, MATERIAL_DEFAULTS["PETG"])
    goal = str(quality_goal or "max_quality").lower().strip()
    nozzle = select_optimal_nozzle(orientation, requested_nozzle=nozzle_mm, quality_goal=goal, notes=notes)
    height_z = float(orientation["extents_mm"][2])
    h_to_b = float(orientation["height_to_base_ratio"])
    wobble_risk = str(orientation["wobble_risk"])
    oh45 = float(orientation["overhang_45_pct"])
    oh60 = float(orientation["overhang_60_pct"])
    bed_contact = float(orientation["bed_contact_mm2"])
    waste = float(orientation["support_waste_pct"])
    cosmetic = float(orientation["cosmetic_support_pct"])

    # Layer height scaled conservatively to nozzle diameter & goal
    if nozzle <= 0.22:
        layer_h = 0.12 if goal != "fast_draft" else 0.14
    elif nozzle >= 0.75:
        layer_h = 0.28 if goal != "max_quality" else 0.24
    elif nozzle >= 0.55:
        layer_h = 0.20 if goal == "max_quality" else 0.24
    else:
        layer_h = {
            "max_quality": 0.16,
            "balanced": 0.20,
            "structural": 0.20,
            "fast_draft": 0.24,
        }.get(goal, 0.20)
    if height_z > 140.0 and goal != "max_quality":
        layer_h = max(layer_h, 0.24)

    # Walls & infill pattern/density
    if goal == "structural":
        walls = 5
        infill_pct = 35
        infill_pattern = "cubic"
    elif goal == "max_quality":
        walls = 4
        infill_pct = 20
        infill_pattern = "gyroid"
    elif goal == "fast_draft":
        walls = 3
        infill_pct = 15
        infill_pattern = "adaptive_cubic"
    else:
        walls = 4
        infill_pct = 20
        infill_pattern = "gyroid"

    if mat == "TPU":
        walls = max(walls, 3)
        infill_pattern = "gyroid"
    if any(k in str(notes or "").lower() for k in ("load", "mount", "bracket", "structural", "bolt", "clamp")):
        walls = max(walls, 5)
        infill_pct = max(infill_pct, 35)
        infill_pattern = "gyroid" if mat == "TPU" else "cubic"

    # Support strength vs waste balance (wobble bracing on tall parts takes priority over zero-overhang skip)
    if wobble_risk == "high" or (oh60 > 10.0 and height_z > 70.0):
        support_type = "tree_strong"
        support_threshold_deg = 32
    elif oh45 < 1.5 and int(orientation["floating_islands"]) == 0:
        support_type = "none"
        support_threshold_deg = 30
    elif waste > 30.0 or cosmetic > 5.0:
        support_type = "tree_slim"
        support_threshold_deg = 35
    elif oh45 > 12.0:
        support_type = "tree_auto"
        support_threshold_deg = 30
    elif oh60 > 2.0:
        support_type = "normal_snug"
        support_threshold_deg = 30
    else:
        support_type = "tree_slim"
        support_threshold_deg = 30

    # Brim width & type for tall / narrow-base / thin-rim hollow shells / warping materials
    ext_xy = [float(x) for x in (orientation.get("extents_mm") or [0.0, 0.0, 0.0])[:2]]
    max_xy = max(ext_xy) if ext_xy else 0.0
    hull_area = float(orientation.get("hull_area_mm2") or 0.0)
    bed_fill_ratio = (bed_contact / hull_area) if hull_area > 1.0 else 1.0

    brim_mm = 0
    if wobble_risk == "high" or h_to_b >= 4.0:
        brim_mm = 10
    elif wobble_risk == "moderate" or bed_contact < 250.0 or mat in ("ASA", "ABS"):
        brim_mm = 6
    elif bed_contact < 600.0 or mat in ("PETG", "PETG-CF"):
        brim_mm = 4
    if brim_mm == 0 and max_xy > 120.0 and mat in ("PETG", "PETG-CF", "ASA", "ABS"):
        brim_mm = 4

    if brim_mm > 0 and hull_area > 500.0 and bed_fill_ratio < 0.35:
        brim_type = "outer_and_inner"
        brim_mm = max(brim_mm, 5)
    elif brim_mm > 0:
        brim_type = "outer_only"
    else:
        brim_type = "no_brim"

    outer_speed = int(mat_info["outer_wall_speed"])
    if goal == "max_quality":
        outer_speed = min(outer_speed, 80)
    if wobble_risk == "high":
        outer_speed = min(outer_speed, 60)
        accel_cap = 2000
    elif wobble_risk == "moderate" or height_z > 100.0:
        accel_cap = 3500
    else:
        accel_cap = 5000

    bed_temp_c = int(mat_info["bed_temp_c"])
    if isinstance(pf.get("bed_temp"), (int, float)) and 20 <= float(pf["bed_temp"]) <= 130:
        bed_temp_c = int(round(float(pf["bed_temp"])))
    nozzle_temp_c = int(mat_info["nozzle_temp_c"])
    t_min, t_max = pf.get("nozzle_temp_min"), pf.get("nozzle_temp_max")
    if isinstance(t_min, (int, float)) and isinstance(t_max, (int, float)) and 150 <= t_min <= t_max <= 350:
        nozzle_temp_c = int(round((float(t_min) + float(t_max)) * 0.5))

    settings = {
        "material": mat,
        "filament_name": str(pf.get("filament_name") or "").strip(),
        "filament_id": str(pf.get("filament_id") or "").strip(),
        "filament_slot": str(pf.get("filament_slot") or "").strip(),
        "color_hex": str(pf.get("color_hex") or "").strip(),
        "nozzle_mm": round(nozzle, 2),
        "layer_height_mm": f"{layer_h:.2f}",
        "walls": int(walls),
        "infill_pattern": infill_pattern,
        "infill_pct": int(infill_pct),
        "support_type": support_type,
        "support_threshold_deg": int(support_threshold_deg),
        "support_on_build_plate_only": cosmetic > 0.5 or support_type.startswith("tree_"),
        "support_top_z_mm": round(float(mat_info["support_top_z_mm"]), 2),
        "support_interface_layers": int(mat_info["interface_layers"]),
        "brim_type": brim_type,
        "brim_mm": int(brim_mm),
        "outer_wall_speed_mm_s": int(outer_speed),
        "tall_part_accel_cap_mm_s2": int(accel_cap),
        "elephant_foot_comp_mm": 0.15 if bed_contact >= 150.0 else 0.05,
        "bed_temp_c": bed_temp_c,
        "nozzle_temp_c": nozzle_temp_c,
        "rationale": _build_rationale(orientation, support_type, brim_mm, walls, infill_pattern, infill_pct, accel_cap),
    }
    return apply_release_support(settings, release)


def _build_rationale(
    orientation: Dict[str, Any],
    support_type: str,
    brim_mm: int,
    walls: int,
    infill_pattern: str,
    infill_pct: int,
    accel_cap: int,
) -> List[str]:
    notes: List[str] = []
    if float(orientation["cosmetic_support_pct"]) <= 1.0:
        notes.append("Visible faces kept virtually support-free (<=1% contact).")
    else:
        notes.append(f"Visible faces carry {orientation['cosmetic_support_pct']:.1f}% overhang area; use fine tree tips + build-plate-only supports.")
    if orientation["wobble_risk"] in ("moderate", "high"):
        notes.append(
            f"Tall/narrow stability ({orientation['height_to_base_ratio']:.2f} H/B ratio): added {brim_mm} mm brim and {accel_cap} mm/s² upper-Z accel cap."
        )
    if support_type == "none":
        notes.append("Overhangs are self-supporting — disabled supports to avoid scars and waste.")
    elif support_type == "tree_strong":
        notes.append("Selected tree_strong supports to brace elevated mass and prevent wobble.")
    else:
        notes.append(f"Selected {support_type} supports to balance contact strength against filament waste ({orientation['support_waste_pct']:.1f}%).")
    notes.append(f"Using {walls} wall loops with {infill_pct}% {infill_pattern} infill for consistent shell strength.")
    return notes


def tune_settings_from_simulation(
    settings: Dict[str, Any],
    sim_report: Dict[str, Any],
    candidates: List[Dict[str, Any]],
    current_idx: int,
    *,
    orientation_chosen: bool = False,
    support_chosen: bool = False,
) -> Tuple[int, Dict[str, Any], List[str]]:
    """Iteratively adjust orientation/settings when simulation detects wobble, waste, or cosmetic risk."""
    updated = dict(settings)
    actions: List[str] = []
    next_idx = current_idx
    checks = {c["id"]: c for c in sim_report.get("checks", [])}
    # Saving filament or height never justifies moving supports onto the outside surface.
    alternative = candidates[current_idx + 1] if current_idx + 1 < len(candidates) and not orientation_chosen else None
    if alternative and not (
        alternative["fits_bed"]
        and float(alternative["cosmetic_support_pct"]) <= max(1.0, float(candidates[current_idx]["cosmetic_support_pct"]))
    ):
        alternative = None

    # If bed fit failed or severe wobble and an alternative candidate has much lower H/B, try it
    wobble_chk = checks.get("stability_wobble", {})
    if wobble_chk.get("status") in ("WARN", "FAIL"):
        if alternative:
            cur_hb = float(candidates[current_idx]["height_to_base_ratio"])
            alt_hb = float(candidates[current_idx + 1]["height_to_base_ratio"])
            if alt_hb < cur_hb * 0.78:
                next_idx = current_idx + 1
                actions.append(f"Switched orientation to {candidates[next_idx]['label']} (H/B {cur_hb:.2f} -> {alt_hb:.2f}).")
        if int(updated["brim_mm"]) < 10:
            updated["brim_mm"] = min(10, int(updated["brim_mm"]) + 4)
            if updated.get("brim_type") not in ("outer_only", "outer_and_inner"):
                updated["brim_type"] = "outer_only"
            actions.append(f"Widened brim to {updated['brim_mm']} mm to stabilize tall part.")
        if updated["support_type"] in ("none", "tree_slim", "tree_auto"):
            updated["support_type"] = "tree_strong"
            actions.append("Upgraded supports to tree_strong for lateral anti-wobble bracing.")
        if int(updated["tall_part_accel_cap_mm_s2"]) > 1500:
            updated["tall_part_accel_cap_mm_s2"] = 1500
            actions.append("Lowered upper-Z acceleration cap to 1500 mm/s².")
        updated["outer_wall_speed_mm_s"] = min(int(updated["outer_wall_speed_mm_s"]), 55)

    # Support waste tuning
    waste_chk = checks.get("support_waste", {})
    if waste_chk.get("status") in ("WARN", "FAIL"):
        if alternative:
            cur_w = float(candidates[current_idx]["support_waste_pct"])
            alt_w = float(candidates[current_idx + 1]["support_waste_pct"])
            if alt_w + 5.0 < cur_w and next_idx == current_idx:
                next_idx = current_idx + 1
                actions.append(f"Switched to {candidates[next_idx]['label']} to cut support waste ({cur_w:.1f}% -> {alt_w:.1f}%).")
        if updated["support_type"] in ("tree_auto", "normal_snug") and not support_chosen:
            updated["support_type"] = "tree_slim"
            actions.append("Switched to tree_slim supports to trim waste.")

    # Thin wall reinforcement
    thin_chk = checks.get("thin_walls", {})
    if thin_chk.get("status") in ("WARN", "FAIL") and int(updated["walls"]) < 6:
        updated["walls"] = min(6, int(updated["walls"]) + 1)
        actions.append(f"Increased wall loops to {updated['walls']} for thin-wall reliability.")

    # Cosmetic face avoidance
    cos_chk = checks.get("cosmetic_surfaces", {})
    if cos_chk.get("status") in ("WARN", "FAIL") and next_idx == current_idx and not orientation_chosen:
        for alt_i in range(current_idx + 1, min(len(candidates), current_idx + 6)):
            alt = candidates[alt_i]
            if alt["fits_bed"] and float(alt["cosmetic_support_pct"]) + 5.0 < float(candidates[current_idx]["cosmetic_support_pct"]):
                next_idx = alt_i
                actions.append(f"Rotated to {alt['label']} to move supports off visible cosmetic faces.")
                break

    if int(updated.get("brim_mm") or 0) <= 0:
        updated["brim_type"] = "no_brim"
    elif updated.get("brim_type") not in ("outer_only", "outer_and_inner"):
        updated["brim_type"] = "outer_only"

    return next_idx, updated, actions
