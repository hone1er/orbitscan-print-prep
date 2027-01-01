# SPDX-License-Identifier: AGPL-3.0-or-later
"""Easy-release supports: a second material for the layers where supports touch the part.

PLA and PETG do not weld to each other, so either one can carry the other with no gap at all and
still peel off by hand. The slicer settings for each pair come from Bambu Studio's own
`support_recommended_params.json` when it is installed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

CHOICES = ("off", "auto", "PLA", "PETG", "SUPPORT")
SUPPORT_SPOOL_NAME = "Bambu Support For PLA-PETG"
_RELEASE_FOR = {"PLA": "PETG", "PETG": "PLA"}
_NAMES = {"SUPPORT": "Support for PLA/PETG"}

INTERFACE_LAYERS = 3
# Bambu slows its own release filament to this on H2-series printers, so the layers grip each other.
INTERFACE_SPEED_MM_S = 20
ZERO_GAP = {
    "support_top_z_distance": "0",
    "support_interface_spacing": "0",
    "support_interface_pattern": "rectilinear_interlaced",
    "independent_support_layer_height": "0",
}
_PAIR_KEYS = (*ZERO_GAP, "support_bottom_z_distance", "support_interface_speed", "support_object_xy_distance")

# A base in the release material must save more than this to be worth the extra hours.
BASE_MIN_SAVING = 1.0
BASE_MIN_SAVING_SHARE = 0.15


def material_family(material: Any, name: Any = "") -> str:
    """PLA, PETG, SUPPORT (releases from both), SUPPORT-PLA (from PLA only), or the material itself."""
    mat = str(material or "").upper().strip()
    label = f"{mat} {str(name or '').upper()}"
    if "SUPPORT" in label or mat.endswith("-S"):
        if "PETG" in label or mat == "SUPPORT":
            return "SUPPORT"
        return "SUPPORT-PLA" if "PLA" in label else "OTHER"
    if mat.startswith("PLA"):
        return "PLA"
    return "PETG" if mat.startswith("PETG") else mat


def normalize_choice(raw: Any) -> str:
    text = str(raw or "").strip()
    return next((c for c in CHOICES if c.lower() == text.lower()), "off")


def _trays(printer_context: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [t for t in ((printer_context or {}).get("synced_filaments") or []) if isinstance(t, dict)]


def tray_family(tray: Dict[str, Any]) -> str:
    return material_family(tray.get("material"), tray.get("filament_name"))


def releases(family: str, part_family: str) -> bool:
    return family in (_RELEASE_FOR.get(part_family), "SUPPORT") or (family == "SUPPORT-PLA" and part_family == "PLA")


def plan_release_support(
    choice: Any,
    part_filament: Dict[str, Any],
    printer_context: Optional[Dict[str, Any]] = None,
    *,
    slot: str = "",
) -> Tuple[Optional[Dict[str, Any]], str]:
    """Return the release material to use and, when it cannot be used, the reason in plain words."""
    wanted = normalize_choice(choice)
    if wanted == "off":
        return None, ""
    part_family = material_family(part_filament.get("material"), part_filament.get("filament_name"))
    if part_family not in _RELEASE_FOR:
        return None, f"Easy-release supports work with PLA and PETG parts, so this {part_family} part prints in one material."
    if wanted == part_family:
        return None, f"{wanted} supports weld to a {part_family} part, so this prints in one material. Choose {_RELEASE_FOR[part_family]} instead."
    want_family = _RELEASE_FOR[part_family] if wanted == "auto" else wanted

    trays = _trays(printer_context)
    chosen = next((t for t in trays if slot and str(t.get("slot_key") or "") == slot and releases(tray_family(t), part_family)), None)
    if chosen is None and not slot:
        usable = [t for t in trays if tray_family(t) == want_family]
        if not usable and wanted in ("auto", "SUPPORT"):
            usable = [t for t in trays if tray_family(t).startswith("SUPPORT") and releases(tray_family(t), part_family)]
        # The fullest spool is the least likely to run out between two support layers.
        chosen = max(usable, key=lambda t: t["remain_pct"] if t.get("remain_pct") is not None else 50, default=None)
    family = tray_family(chosen) if chosen else want_family
    chosen = chosen or {}
    return {
        "material": _NAMES.get(family, "Support for PLA" if family == "SUPPORT-PLA" else family),
        "family": family,
        "filament_name": str(chosen.get("filament_name") or (SUPPORT_SPOOL_NAME if family == "SUPPORT" else "")),
        "filament_id": str(chosen.get("filament_id") or ""),
        "color_hex": str(chosen.get("color_hex") or ""),
        "slot": str(chosen.get("slot_key") or slot),
        "slot_label": str(chosen.get("slot_label") or ""),
        "remain_pct": chosen.get("remain_pct"),
        "loaded": bool(chosen),
        "base": "part",
    }, ""


def release_spool_questions(
    release: Dict[str, Any],
    printer_context: Optional[Dict[str, Any]],
    needed_grams: float,
    part_material: str,
) -> List[str]:
    """Ask about the release spool when it is missing or nearly empty."""
    trays = _trays(printer_context)
    unknown = [s for s in ((printer_context or {}).get("unidentified_slots") or []) if isinstance(s, dict)]
    if not trays and not unknown:
        return []
    printer = str((printer_context or {}).get("printer_name") or "the printer")
    material = release["material"]
    fallback = f"or reply 'one material' to print the supports in {part_material}"
    if release["loaded"]:
        remain = release.get("remain_pct")
        if isinstance(remain, (int, float)) and (remain <= 5 or remain * 10.0 < needed_grams * 1.15):
            return [
                f"The {material} spool for the support contact layers ({release['slot_label'] or release['slot']}) has about "
                f"{remain * 10:.0f} g left and about {needed_grams:.0f} g is needed. Load a fuller one and reply with its slot, "
                f"reply 'approve' to go ahead, {fallback}."
            ]
        return []
    if release["slot"]:
        return []  # The operator named this slot for a spool the printer cannot identify.
    question = f"Easy-release supports need a {material} spool and {printer} does not report one. Load it and reply 'use' with its slot, {fallback}."
    if unknown:
        label = str(unknown[0].get("slot_label") or unknown[0].get("slot_key"))
        question += f" Slot {label} holds a spool the printer does not recognise: reply 'use {label}' if that is {material}."
    return [question]


def _text(value: Any) -> str:
    if isinstance(value, bool):
        return "1" if value else "0"
    return f"{value:g}" if isinstance(value, (int, float)) else str(value)


def _fits(entry_list: Any, kind: str, names: Tuple[str, str]) -> bool:
    """Match a table entry against (material type, preset name)."""
    if kind == "any":
        return True
    wanted = [str(x).upper() for x in (entry_list if isinstance(entry_list, list) else [entry_list])]
    mat, name = names[0].upper(), names[1].upper().replace("PLA-PETG", "PLA/PETG")
    if kind == "type":
        return mat in wanted
    return kind == "name" and any(name.startswith(w) for w in wanted)


def release_process_settings(
    bbl_root: Optional[Path],
    *,
    printer_model: str,
    part: Tuple[str, str],
    support: Tuple[str, str],
) -> Dict[str, str]:
    """Process settings for this pair from Bambu's own table, or its zero-gap defaults without the table."""
    out = dict(ZERO_GAP)
    try:
        table = json.loads((Path(bbl_root or "") / "filament" / "support_recommended_params.json").read_text(encoding="utf-8"))
        sets, combos = table["param_sets"], table["combinations"]
        is_support = material_family(*support).startswith("SUPPORT")
        hits = [
            c for c in combos
            if _fits(c.get("model_material"), str(c.get("model_material_type")), part)
            and (
                is_support if c.get("support_material_type") == "support"
                else _fits(c.get("support_material_list"), str(c.get("support_material_type")), support)
            )
            and (not c.get("printer_models") or printer_model in c["printer_models"])
        ]
        # Entries for this exact printer win over general ones, then the table's own priority decides.
        best = max(hits, key=lambda c: (bool(c.get("printer_models")), c.get("priority", 0)), default=None)
        if best:
            found: Dict[str, Any] = {}
            for name in best.get("inherits") or []:
                found.update(sets.get(name) or {})
            found.update(best.get("recommended_params") or {})
            out.update({k: _text(v) for k, v in found.items() if k in _PAIR_KEYS})
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    out.setdefault("support_bottom_z_distance", "0")
    out.setdefault("support_interface_speed", str(INTERFACE_SPEED_MM_S))
    return out


def apply_release_support(settings: Dict[str, Any], release: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Put the release material into the settings. Called last, so no later advice can reopen the gap."""
    out = {k: v for k, v in settings.items() if k != "release_support"}
    if release and str(out.get("support_type") or "none") != "none":
        out["release_support"] = dict(release)
        out["support_top_z_mm"] = 0.0
        out["support_interface_layers"] = max(INTERFACE_LAYERS, int(out.get("support_interface_layers") or 0))
    return out


def cheaper_base(part_base: Dict[str, Any], release_base: Dict[str, Any]) -> str:
    """Keep the support body in the part material unless the release material is clearly cheaper."""
    a, b = part_base.get("cost"), release_base.get("cost")
    if not a or not b:
        return "part"
    return "release" if a - b > max(BASE_MIN_SAVING, a * BASE_MIN_SAVING_SHARE) else "part"
