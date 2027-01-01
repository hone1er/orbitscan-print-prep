# SPDX-License-Identifier: AGPL-3.0-or-later
"""Slicer-native Bambu Studio / OrcaSlicer `.3mf` exporter with full embedded print settings.

Supports two paths:
  1. Local allowlisted Bambu Studio / OrcaSlicer CLI (`shell=False`) with flattened `inherits`
     chains so machine, nozzle, exact filament profile/color, layer height, walls, infill,
     supports, brim, outer-wall speed, and acceleration limits are baked natively into
     `Metadata/project_settings.config` (plus `Metadata/orbitscan_print_prep.json`).
  2. Portable fallback using trimesh `.3mf` export + embedded `Metadata/project_settings.config`
     and `Metadata/orbitscan_print_prep.json` when no local slicer CLI is installed or during tests.
"""

from __future__ import annotations

import functools
import io
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import trimesh

from support_materials import ZERO_GAP, release_process_settings

_logger = logging.getLogger(__name__)
_BAMBU_PREFS_CONFIGURED = False
_HEX_RGB_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")


def _ensure_bambu_headless_prefs_macos() -> None:
    """Best-effort guard disabling macOS persistent-UI crash dialogs before headless BambuStudio CLI runs."""
    global _BAMBU_PREFS_CONFIGURED
    if _BAMBU_PREFS_CONFIGURED:
        return
    if sys.platform != "darwin" or "PYTEST_CURRENT_TEST" in os.environ:
        return
    if os.environ.get("ORBITSCAN_SKIP_SLICER_LAUNCH") == "1":
        return
    _BAMBU_PREFS_CONFIGURED = True
    try:
        subprocess.run(
            ["defaults", "write", "com.bambulab.bambu-studio", "ApplePersistenceIgnoreState", "-bool", "YES"],
            capture_output=True,
            timeout=5,
            check=False,
        )
    except Exception:
        pass


def prepare_bambu_cli_profiles(
    tdir: Path,
    *,
    settings: Dict[str, Any],
    printer_preset: str,
    part_filament: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Detect an allowlisted Bambu/Orca slicer and write flattened machine/process/filament JSONs."""
    slicer = _detect_bbl_slicer()
    if slicer is None:
        return None
    slicer_name, slicer_bin, bbl_root = slicer
    tags, model_name = _resolve_preset_tags(printer_preset)
    if not tags:
        return None
    nozzle_s = _nozzle_str(settings.get("nozzle_mm", 0.4))
    material = str(settings.get("material") or (part_filament or {}).get("material") or "PETG").upper()
    layer_h = str(settings.get("layer_height_mm") or "0.20")

    mach_leaf = _pick_machine_profile(bbl_root, tags, model_name, nozzle_s)
    proc_leaf = _pick_process_profile(bbl_root, tags, layer_h, nozzle_s)
    fil_leaf = _pick_filament_profile(bbl_root, tags, material, part_filament, nozzle_s=nozzle_s)
    if not (mach_leaf and proc_leaf and fil_leaf):
        return None

    release = active_release(settings)
    rel_leaf = None
    if release:
        rel_leaf = _pick_filament_profile(bbl_root, tags, _profile_material(release), release, nozzle_s=nozzle_s)
        if rel_leaf is None:
            return None

    mach_flat = _flatten_bbl_profile(mach_leaf, bbl_root / "machine")
    base_mach_bed = mach_flat.get("curr_bed_type")
    _seed_multi_extruder_nozzles(mach_flat)
    base_proc_flat = _flatten_bbl_profile(proc_leaf, bbl_root / "process")
    proc_flat = dict(base_proc_flat)
    fil_flat = _flatten_bbl_profile(fil_leaf, bbl_root / "filament")
    rel_flat = _flatten_bbl_profile(rel_leaf, bbl_root / "filament") if rel_leaf else {}
    pair: Dict[str, str] = {}
    if release:
        pair = release_process_settings(
            bbl_root,
            printer_model=model_name,
            part=(_first(fil_flat.get("filament_type")), str(fil_flat.get("name") or "")),
            support=(_first(rel_flat.get("filament_type")), str(rel_flat.get("name") or "")),
        )
        pair.update(_shared_tower_position(mach_flat))
    proc_overrides = build_process_overrides(base_proc_flat, settings, pair=pair)
    proc_flat.update(proc_overrides)
    mach_diff_keys: List[str] = []
    if release or material not in ("PLA", "PVA"):
        if base_mach_bed != "Textured PEI Plate":
            mach_diff_keys.append("curr_bed_type")
        mach_flat["curr_bed_type"] = "Textured PEI Plate"
    safe_color = _safe_hex_color((part_filament or {}).get("color_hex"))
    if safe_color:
        fil_flat["default_filament_colour"] = [safe_color]
    filaments = [fil_flat]
    if release:
        filaments.append(rel_flat)
        # The slicer's command line crashes on a second filament unless the project lists a colour for each.
        mach_flat["filament_colour"] = filament_colors(part_filament, release)
        mach_flat["filament_map"] = ["1", "1"]

    proc_diff_keys = sorted(
        k for k in proc_overrides
        if k in base_proc_flat and _norm_cfg_val(proc_overrides[k]) != _norm_cfg_val(base_proc_flat[k])
        or k not in base_proc_flat
    )

    mp, pp = tdir / "machine.json", tdir / "process.json"
    mp.write_text(json.dumps(mach_flat), encoding="utf-8")
    pp.write_text(json.dumps(proc_flat), encoding="utf-8")
    fil_paths = []
    for i, flat in enumerate(filaments, start=1):
        fil_paths.append(tdir / f"filament_{i}.json")
        fil_paths[-1].write_text(json.dumps(flat), encoding="utf-8")
    return {
        "slicer_name": slicer_name,
        "slicer_bin": slicer_bin,
        "machine_json": mp,
        "process_json": pp,
        "filament_arg": ";".join(str(p) for p in fil_paths),
        "filament_cost_per_kg": [float(_first(f.get("filament_cost")) or 0) for f in filaments],
        "machine_preset": mach_leaf.name,
        "process_preset": proc_leaf.name,
        "filament_preset": " + ".join(leaf.name for leaf in (fil_leaf, rel_leaf) if leaf),
        "process_overrides": proc_overrides,
        "process_diff_keys": proc_diff_keys,
        "machine_diff_keys": mach_diff_keys,
    }

def active_release(settings: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The second support material, when supports are on and one was chosen."""
    release = settings.get("release_support")
    return release if isinstance(release, dict) and str(settings.get("support_type") or "") != "none" else None


def _profile_material(release: Dict[str, Any]) -> str:
    return release["family"] if release["family"] in ("PLA", "PETG") else "PLA"


def filament_colors(part_filament: Optional[Dict[str, Any]], release: Optional[Dict[str, Any]]) -> List[str]:
    colors = [_safe_hex_color((part_filament or {}).get("color_hex")) or "#64748B"]
    if release:
        second = _safe_hex_color(release.get("color_hex")) or "#F59E0B"
        # Two equal colours would make supports and part impossible to tell apart in the preview.
        colors.append(second if second.upper() != colors[0].upper() else "#F59E0B")
    return colors


def _shared_tower_position(mach_flat: Dict[str, Any]) -> Dict[str, Any]:
    """Place the prime tower where both nozzles of a two-nozzle printer can reach it."""
    areas = mach_flat.get("extruder_printable_area")
    if not isinstance(areas, list) or len(areas) < 2:
        return {}
    corners = [[tuple(float(v) for v in pt.split("x")) for pt in str(a).split(",")] for a in areas]
    left = max(min(x for x, _ in c) for c in corners)
    back = min(max(y for _, y in c) for c in corners)
    return {"wipe_tower_x": [f"{left + 10:g}"], "wipe_tower_y": [f"{back - 90:g}"]}


_INFILL_PATTERN_TO_BBL = {
    "gyroid": "gyroid",
    "cubic": "cubic",
    "adaptive_cubic": "adaptivecubic",
    "rectilinear": "zig-zag",
}

_SUPPORT_STYLE_MAP = {
    "none": ("tree(auto)", "default", "0"),
    "tree_slim": ("tree(auto)", "tree_slim", "1"),
    "tree_auto": ("tree(auto)", "default", "1"),
    "tree_strong": ("tree(auto)", "tree_strong", "1"),
    "normal_snug": ("normal(auto)", "snug", "1"),
}

_PRESET_TO_BBL_TAG: Tuple[Tuple[str, Tuple[str, ...], str], ...] = (
    ("h2c", ("H2C", "H2D"), "Bambu Lab H2C"),
    ("h2d", ("H2D", "H2C"), "Bambu Lab H2D"),
    ("h2s", ("H2S",), "Bambu Lab H2S"),
    ("x1c", ("X1C", "X1 Carbon", "P1S"), "Bambu Lab X1 Carbon"),
    ("p1s", ("P1S", "X1C"), "Bambu Lab P1S"),
    ("p1p", ("P1P",), "Bambu Lab P1P"),
    ("a1 mini", ("A1 mini", "A1M"), "Bambu Lab A1 mini"),
    ("a1", ("A1",), "Bambu Lab A1"),
)

_SLICER_SPECS = (
    (
        "Bambu Studio",
        ("/Applications/BambuStudio.app/Contents/MacOS/BambuStudio", "/Applications/Bambu Studio.app/Contents/MacOS/BambuStudio"),
        ("bambu-studio", "BambuStudio"),
    ),
    (
        "OrcaSlicer",
        ("/Applications/OrcaSlicer.app/Contents/MacOS/OrcaSlicer",),
        ("orca-slicer", "OrcaSlicer"),
    ),
)

_MATERIAL_TO_BBL = {
    "PLA": "PLA",
    "PLA+": "PLA",
    "PETG": "PETG",
    "PETG-CF": "PETG-CF",
    "ASA": "ASA",
    "ABS": "ABS",
    "TPU": "TPU",
}


def _safe_hex_color(raw: Any) -> str:
    s = str(raw or "").strip()
    if s and not s.startswith("#") and len(s) >= 6:
        s = f"#{s[:6]}"
    if len(s) >= 7:
        s = s[:7]
    return s.upper() if _HEX_RGB_RE.match(s) else ""


def _resolve_preset_tags(printer_preset: str) -> Tuple[Tuple[str, ...], str]:
    low = str(printer_preset or "").lower()
    if low.startswith("generic"):
        return (), ""  # an unknown printer must never be written into the file as a Bambu Lab one
    for needle, tags, model_name in _PRESET_TO_BBL_TAG:
        if needle in low:
            return tags, model_name
    return ("H2C", "H2D"), "Bambu Lab H2C"


def _nozzle_str(nozzle_mm: Any) -> str:
    try:
        val = float(nozzle_mm)
    except (TypeError, ValueError):
        val = 0.4
    if val <= 0.25:
        return "0.2"
    if val >= 0.75:
        return "0.8"
    if val >= 0.55:
        return "0.6"
    return "0.4"


def _detect_bbl_slicer() -> Optional[Tuple[str, Path, Path]]:
    for name, mac_bins, cli_names in _SLICER_SPECS:
        found: Optional[str] = None
        if sys.platform == "darwin":
            for mp in mac_bins:
                p = Path(mp)
                if p.is_file() and os.access(p, os.X_OK):
                    found = str(p)
                    break
        if found is None:
            for bn in cli_names:
                hit = shutil.which(bn)
                if hit:
                    found = hit
                    break
        if found and ".app/Contents/MacOS/" in found:
            app_root = Path(found.split(".app/Contents/MacOS/", 1)[0] + ".app")
            bbl_root = app_root / "Contents" / "Resources" / "profiles" / "BBL"
            if bbl_root.is_dir():
                return name, Path(found), bbl_root
    return None


@functools.lru_cache(maxsize=12)
def _index_dir_profiles(search_dir_str: str) -> Dict[str, Dict[str, Any]]:
    search_dir = Path(search_dir_str)
    by_name: Dict[str, Dict[str, Any]] = {}
    if not search_dir.is_dir():
        return by_name
    for p in sorted(search_dir.rglob("*.json")):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(data, dict) and data.get("name"):
            by_name[str(data["name"])] = data
    return by_name


def _flatten_bbl_profile(leaf_path: Path, search_dir: Path) -> Dict[str, Any]:
    """Flatten a Bambu/Orca profile recursively across both `inherits` and `include`."""
    by_name = _index_dir_profiles(str(search_dir))

    def _resolve(obj: Dict[str, Any], seen: set[str]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        parents: List[str] = []
        inh = obj.get("inherits")
        if isinstance(inh, str) and inh:
            parents.append(inh)
        inc = obj.get("include")
        if isinstance(inc, list):
            parents.extend(str(x) for x in inc if x)
        elif isinstance(inc, str) and inc:
            parents.append(inc)
        for pname in parents:
            if pname in seen or pname not in by_name:
                continue
            out.update(_resolve(by_name[pname], seen | {pname}))
        out.update({k: v for k, v in obj.items() if k not in ("inherits", "include")})
        return out

    cur = json.loads(leaf_path.read_text(encoding="utf-8"))
    if not isinstance(cur, dict):
        return {}
    return _resolve(cur, {str(cur.get("name") or "")})


def _seed_multi_extruder_nozzles(mach_flat: Dict[str, Any]) -> None:
    """Populate multi-extruder nozzle arrays so Bambu Studio CLI accepts H2C/H2D `.3mf` re-slicing."""
    raw_max = mach_flat.get("extruder_max_nozzle_count")
    raw_dia = mach_flat.get("nozzle_diameter")
    if isinstance(raw_max, list) and len(raw_max) > 1:
        counts = [max(1, int(x)) for x in raw_max]
    elif isinstance(raw_dia, list) and len(raw_dia) > 1:
        counts = [1] * len(raw_dia)
    else:
        return
    dias = raw_dia if isinstance(raw_dia, list) and raw_dia else ["0.4"] * len(counts)
    raw_vols = mach_flat.get("default_nozzle_volume_type")
    vols = raw_vols if isinstance(raw_vols, list) and raw_vols else ["Standard"] * len(counts)
    exp_dias: List[str] = []
    exp_vols: List[str] = []
    stats: List[str] = []
    for idx, cnt in enumerate(counts):
        d = str(dias[idx] if idx < len(dias) else dias[-1])
        v = str(vols[idx] if idx < len(vols) else vols[-1])
        exp_dias.extend([d] * cnt)
        exp_vols.extend([v] * cnt)
        stats.append(f"{v}#{cnt}")
    mach_flat["extruder_nozzle_count"] = [str(c) for c in counts]
    mach_flat["extruder_nozzle_diameter"] = exp_dias
    mach_flat["extruder_nozzle_volume_type"] = exp_vols
    mach_flat["extruder_nozzle_slot"] = [str(k) for k in range(sum(counts))]
    mach_flat["extruder_nozzle_stats"] = stats
    mach_flat["extruder_nozzle_stats_new"] = list(stats)


def _pick_machine_profile(bbl_root: Path, tags: Tuple[str, ...], model_name: str, nozzle_s: str) -> Optional[Path]:
    mach_dir = bbl_root / "machine"
    if not mach_dir.is_dir():
        return None
    exact = mach_dir / f"{model_name} {nozzle_s} nozzle.json"
    if exact.is_file():
        return exact
    for tag in tags:
        for p in sorted(mach_dir.glob("*.json")):
            if "template" in p.name.lower():
                continue
            if tag.lower() in p.name.lower() and f"{nozzle_s} nozzle" in p.name.lower():
                return p
    fallback = mach_dir / f"{model_name} 0.4 nozzle.json"
    if fallback.is_file():
        return fallback
    return None


def _norm_cfg_val(v: Any) -> str:
    if isinstance(v, list):
        return str(v[0]) if v else ""
    return str(v)


def _filament_compatible_with_nozzle(filename: str, nozzle_s: str) -> bool:
    """Reject filament profiles pinned to a DIFFERENT nozzle diameter than `nozzle_s`."""
    m = re.search(r"\b(\d\.\d)\s+nozzle\b", filename.lower())
    if m is None:
        return True
    return m.group(1) == nozzle_s


def _pick_process_profile(bbl_root: Path, tags: Tuple[str, ...], layer_h: str, nozzle_s: str) -> Optional[Path]:
    proc_dir = bbl_root / "process"
    if not proc_dir.is_dir():
        return None
    try:
        target_lh = float(layer_h or 0.20)
    except ValueError:
        target_lh = 0.20
    for tag in tags:
        all_for_tag = [
            p for p in sorted(proc_dir.glob(f"*@BBL {tag}*.json"))
            if "template" not in p.name.lower()
        ]
        if nozzle_s == "0.4":
            cands = [p for p in all_for_tag if " nozzle" not in p.name.lower() or " 0.4 nozzle" in p.name.lower()]
        else:
            cands = [p for p in all_for_tag if f" {nozzle_s} nozzle" in p.name.lower()]
        if not cands:
            continue
        for pat in (
            f"{layer_h}mm Standard",
            f"{layer_h}mm Balanced Quality",
            f"{layer_h}mm Balanced Strength",
            f"{layer_h}mm High Quality",
            f"{layer_h}mm Optimal",
            f"{layer_h}mm",
        ):
            hit = next((p for p in cands if p.name.startswith(pat)), None)
            if hit is not None:
                return hit

        def _lh_dist(p: Path) -> float:
            m = re.match(r"^(\d+\.\d+)mm", p.name)
            return abs(float(m.group(1)) - target_lh) if m else 9.9

        return min(cands, key=_lh_dist)
    return None


def _pick_filament_profile(
    bbl_root: Path,
    tags: Tuple[str, ...],
    material: str,
    part_filament: Optional[Dict[str, Any]],
    *,
    nozzle_s: str = "0.4",
) -> Optional[Path]:
    fil_dir = bbl_root / "filament"
    if not fil_dir.is_dir():
        return None
    pf = part_filament if isinstance(part_filament, dict) else {}
    want_id = str(pf.get("filament_id") or "").strip().upper()
    want_name = str(pf.get("filament_name") or "").strip().lower()
    mat_up = _MATERIAL_TO_BBL.get(str(material or "PETG").upper().strip(), str(material or "PETG").upper().strip())

    def _sort_nozzle(paths: List[Path]) -> List[Path]:
        return sorted(paths, key=lambda p: (0 if f" {nozzle_s} nozzle" in p.name.lower() else 1, p.name))

    # 1. Match exact Bambu filament_id via @base.json inherits chain
    if want_id:
        base_names: set[str] = set()
        for p in sorted(fil_dir.rglob("*@base.json")):
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            if str(data.get("filament_id") or "").strip().upper() == want_id:
                base_names.add(str(data.get("name") or p.stem).strip().lower())
        if base_names:
            for tag in tags:
                cands = _sort_nozzle([
                    p for p in fil_dir.rglob(f"*@BBL {tag}*.json")
                    if _filament_compatible_with_nozzle(p.name, nozzle_s)
                ])
                for p in cands:
                    try:
                        data = json.loads(p.read_text(encoding="utf-8"))
                    except Exception:
                        continue
                    if str(data.get("inherits") or "").strip().lower() in base_names:
                        return p

    # 2. Match filament display name
    if want_name:
        for tag in tags:
            hits = _sort_nozzle([
                p for p in fil_dir.rglob(f"*@BBL {tag}*.json")
                if _filament_compatible_with_nozzle(p.name, nozzle_s) and want_name in p.name.lower()
            ])
            if hits:
                return hits[0]

    # 3. Generic / Bambu Basic fallback
    for tag in tags:
        for pat in (
            f"Generic {mat_up} @BBL {tag} {nozzle_s} nozzle.json",
            f"Generic {mat_up} @BBL {tag}.json",
            f"Bambu {mat_up} Basic @BBL {tag} {nozzle_s} nozzle.json",
            f"Bambu {mat_up} Basic @BBL {tag}.json",
            f"*{mat_up}*{tag}*.json",
        ):
            hits = _sort_nozzle([
                p for p in fil_dir.glob(pat)
                if _filament_compatible_with_nozzle(p.name, nozzle_s)
            ])
            if hits:
                return hits[0]
    return None


def _scale_list_setting(existing: Any, value_str: str) -> Any:
    if isinstance(existing, list) and len(existing) > 0:
        return [value_str] * len(existing)
    return value_str


def build_process_overrides(
    proc_template: Dict[str, Any],
    settings: Dict[str, Any],
    *,
    pair: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Map Print Prep settings onto exact Bambu Studio / OrcaSlicer process keys."""
    sup_key = str(settings.get("support_type") or "tree_slim").strip().lower()
    sup_type, sup_style, sup_enable = _SUPPORT_STYLE_MAP.get(sup_key, ("tree(auto)", "tree_slim", "1"))
    brim_mm = int(settings.get("brim_mm") or 0)
    raw_brim_type = str(settings.get("brim_type") or "").strip().lower()
    if brim_mm <= 0:
        brim_type = "no_brim"
    elif raw_brim_type in ("outer_only", "outer_and_inner"):
        brim_type = raw_brim_type
    else:
        brim_type = "outer_only"
    infill_pat = _INFILL_PATTERN_TO_BBL.get(str(settings.get("infill_pattern") or "gyroid"), "gyroid")
    outer_speed = str(int(settings.get("outer_wall_speed_mm_s") or 80))
    accel_cap = str(int(settings.get("tall_part_accel_cap_mm_s2") or 3500))
    release = active_release(settings)
    second: Dict[str, Any] = {}
    if release:
        pair = dict(pair or ZERO_GAP)
        if release.get("base") != "release" and sup_key.startswith("tree"):
            # Tree supports get no contact layers at their foot, so a body in the part's own material would weld to it.
            pair["support_bottom_z_distance"] = str(settings.get("layer_height_mm") or "0.20")
        if "support_interface_speed" in pair:
            pair["support_interface_speed"] = _scale_list_setting(
                proc_template.get("support_interface_speed"), pair["support_interface_speed"]
            )
        second = {
            **pair,
            "support_filament": "2" if release.get("base") == "release" else "1",
            "support_interface_filament": "2",
            # Without it, the first lines after every nozzle change are starved or stringy.
            "enable_prime_tower": "1",
        }
    return {
        "layer_height": str(settings.get("layer_height_mm") or "0.20"),
        "wall_loops": str(int(settings.get("walls") or 4)),
        "sparse_infill_density": f"{int(settings.get('infill_pct') or 20)}%",
        "sparse_infill_pattern": infill_pat,
        "enable_support": sup_enable,
        "support_type": sup_type,
        "support_style": sup_style,
        "support_threshold_angle": str(int(settings.get("support_threshold_deg") or 30)),
        "support_on_build_plate_only": "1" if settings.get("support_on_build_plate_only", True) else "0",
        "support_top_z_distance": f"{float(settings.get('support_top_z_mm') or 0.24):.2f}",
        "support_interface_top_layers": str(int(settings.get("support_interface_layers") if settings.get("support_interface_layers") is not None else 2)),
        "brim_type": brim_type,
        "brim_width": str(brim_mm),
        "elefant_foot_compensation": f"{float(settings.get('elephant_foot_comp_mm') if settings.get('elephant_foot_comp_mm') is not None else 0.15):.2f}",
        "outer_wall_speed": _scale_list_setting(proc_template.get("outer_wall_speed"), outer_speed),
        "default_acceleration": _scale_list_setting(proc_template.get("default_acceleration"), accel_cap),
        "detect_thin_wall": "1" if settings.get("detect_thin_wall", True) else "0",
        **second,
    }


def build_bambu_project_settings(
    settings: Dict[str, Any],
    *,
    printer_preset: str,
    part_filament: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build portable Bambu Studio / OrcaSlicer `Metadata/project_settings.config` JSON."""
    _, model_name = _resolve_preset_tags(printer_preset)
    nozzle_s = _nozzle_str(settings.get("nozzle_mm", 0.4))
    is_dual = any(t in model_name for t in ("H2C", "H2D"))
    pf = part_filament if isinstance(part_filament, dict) else {}
    mat = str(pf.get("material") or settings.get("material") or "PETG").upper().strip()
    fil_name = str(pf.get("filament_name") or f"Generic {mat}").strip()
    release = active_release(settings)
    rel_mat = _profile_material(release) if release else ""
    proc_ov = build_process_overrides({}, settings)
    result: Dict[str, Any] = {
        "printer_model": model_name,
        "printer_settings_id": f"{model_name} {nozzle_s} nozzle",
        "nozzle_diameter": [nozzle_s, nozzle_s] if is_dual else [nozzle_s],
        "filament_settings_id": [fil_name] + ([release["filament_name"] or f"Generic {rel_mat}"] if release else []),
        "filament_type": [_MATERIAL_TO_BBL.get(mat, mat)] + ([rel_mat] if release else []),
        "filament_colour": filament_colors(pf, release),
        "filament_ids": [str(pf.get("filament_id") or "")] + ([release["filament_id"]] if release else []),
        "nozzle_temperature": [str(int(settings.get("nozzle_temp_c") or 245))] + ([{"PLA": "220", "PETG": "245"}[rel_mat]] if release else []),
        "textured_plate_temp": [str(int(settings.get("bed_temp_c") or 75))] * (2 if release else 1),
        **proc_ov,
    }
    if not model_name:
        del result["printer_model"], result["printer_settings_id"]
    if is_dual:
        result["extruder_max_nozzle_count"] = ["1", "6"] if "H2C" in model_name else ["1", "1"]
        _seed_multi_extruder_nozzles(result)
    return result


def _merge_diff_list(existing: Any, keys: Sequence[str]) -> str:
    cur = [x for x in str(existing or "").split(";") if x]
    return ";".join(sorted(set(cur) | {str(k) for k in keys if str(k).strip()}))


def _stamp_different_settings_dict(
    ps: Dict[str, Any],
    *,
    process_diff_keys: Sequence[str] = (),
    filament_diff_keys: Sequence[str] = (),
    machine_diff_keys: Sequence[str] = (),
) -> None:
    # Order: process, one entry per filament, machine.
    size = len(ps.get("filament_settings_id") or [""]) + 2
    ds = list(ps.get("different_settings_to_system") or [])
    ds += [""] * (size - len(ds))
    if process_diff_keys:
        ds[0] = _merge_diff_list(ds[0], process_diff_keys)
    if filament_diff_keys:
        for i in range(1, size - 1):
            ds[i] = _merge_diff_list(ds[i], filament_diff_keys)
    if machine_diff_keys:
        ds[size - 1] = _merge_diff_list(ds[size - 1], machine_diff_keys)
    ps["different_settings_to_system"] = ds


def _inject_metadata_into_3mf(
    src_3mf: Path,
    dst_3mf: Path,
    *,
    print_prep_meta: Dict[str, Any],
    fallback_project_settings: Optional[Dict[str, Any]] = None,
    override_colors: Sequence[str] = (),
    process_diff_keys: Sequence[str] = (),
    filament_diff_keys: Sequence[str] = (),
    machine_diff_keys: Sequence[str] = (),
) -> None:
    tmp_path = dst_3mf.with_name(f".{dst_3mf.name}.tmp")
    eff_fil_keys = list(filament_diff_keys)
    if override_colors and "filament_colour" not in eff_fil_keys:
        eff_fil_keys.append("filament_colour")
    with zipfile.ZipFile(src_3mf, "r") as zin, zipfile.ZipFile(tmp_path, "w", zipfile.ZIP_DEFLATED) as zout:
        has_ps = False
        for item in zin.infolist():
            raw = zin.read(item.filename)
            if item.filename == "Metadata/project_settings.config":
                has_ps = True
                try:
                    ps = json.loads(raw.decode("utf-8"))
                    if isinstance(ps, dict):
                        if override_colors:
                            ps["filament_colour"] = list(override_colors)
                        if process_diff_keys or eff_fil_keys or machine_diff_keys:
                            _stamp_different_settings_dict(
                                ps,
                                process_diff_keys=[k for k in process_diff_keys if k in ps],
                                filament_diff_keys=[k for k in eff_fil_keys if k in ps],
                                machine_diff_keys=[k for k in machine_diff_keys if k in ps],
                            )
                        raw = json.dumps(ps, indent=4).encode("utf-8")
                except Exception:
                    pass
            if item.filename == "Metadata/orbitscan_print_prep.json":
                continue
            zout.writestr(item, raw)
        if not has_ps and fallback_project_settings is not None:
            fb_ps = dict(fallback_project_settings)
            if process_diff_keys or eff_fil_keys or machine_diff_keys:
                _stamp_different_settings_dict(
                    fb_ps,
                    process_diff_keys=process_diff_keys,
                    filament_diff_keys=eff_fil_keys,
                    machine_diff_keys=machine_diff_keys,
                )
            zout.writestr(
                "Metadata/project_settings.config",
                json.dumps(fb_ps, indent=4).encode("utf-8"),
            )
        zout.writestr(
            "Metadata/orbitscan_print_prep.json",
            json.dumps(print_prep_meta, indent=2).encode("utf-8"),
        )
    os.replace(tmp_path, dst_3mf)


def _first(value: Any) -> str:
    if isinstance(value, list):
        value = value[0] if value else ""
    return str(value if value is not None else "").strip()


def describe_slicer_file(path: Path, export_meta: Dict[str, Any]) -> Dict[str, Any]:
    """List the settings found inside the finished `.3mf`, so the person sees what their slicer will load."""
    try:
        with zipfile.ZipFile(path) as zf:
            cfg = json.loads(zf.read("Metadata/project_settings.config"))
        float(_first(cfg["layer_height"]))
    except (KeyError, TypeError, ValueError, zipfile.BadZipFile):
        # A file without readable settings is still a usable part, so the job goes on and says so.
        return {"settings_embedded": False, "opens_in": "your slicer", "settings": []}

    def val(key: str) -> str:
        return _first(cfg.get(key))

    names = cfg.get("filament_settings_id") or cfg.get("filament_type") or []

    def filament(key: str) -> str:
        """Name of the filament a support part uses; empty when it simply uses the part's."""
        idx = int(val(key) or 0)
        return str(names[idx - 1]) if val("enable_support") == "1" and 1 <= idx <= len(names) else ""

    supports = "Off"
    if val("enable_support") == "1":
        style = val("support_style").replace("_", " ")
        supports = ("Tree" if val("support_type").startswith("tree") else "Normal") + (
            f", {style.removeprefix('tree ')}" if style not in ("", "default") else ""
        )
        supports += f", below {val('support_threshold_angle')}°"
        supports += ", from the plate only" if val("support_on_build_plate_only") == "1" else ", anywhere"
    brim = "None" if val("brim_type") == "no_brim" else f"{val('brim_width')} mm, {val('brim_type').replace('_', ' ')}"
    rows = (
        ("Printer", val("printer_settings_id")),
        ("Nozzle", f"{val('nozzle_diameter')} mm"),
        ("Filament", val("filament_settings_id") or val("filament_type")),
        ("Plate", val("curr_bed_type")),
        ("Layer height", f"{float(val('layer_height')):g} mm"),
        ("Walls", val("wall_loops")),
        ("Infill", f"{val('sparse_infill_density')} {val('sparse_infill_pattern')}"),
        ("Supports", supports),
        ("Support touching the part", filament("support_interface_filament")),
        ("Support body", filament("support_filament")),
        ("Brim", brim),
        ("Outer wall speed", f"{val('outer_wall_speed')} mm/s"),
    )
    return {
        "settings_embedded": bool(export_meta.get("embedded_project_settings")),
        "opens_in": str(export_meta.get("slicer") or "your slicer"),
        "settings": [{"label": k, "value": v} for k, v in rows if v],
    }


def export_configured_3mf(
    oriented_mesh: trimesh.Trimesh,
    stl_path: Path,
    out_path: Path,
    *,
    settings: Dict[str, Any],
    plan: Dict[str, Any],
    printer_preset: str,
    part_filament: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Export a slicer-ready `.3mf` embedding every decided filament, nozzle, layer, wall, infill, support, and brim setting."""
    portable_ps = build_bambu_project_settings(settings, printer_preset=printer_preset, part_filament=part_filament)
    release = active_release(settings)
    known_color = _safe_hex_color((part_filament or {}).get("color_hex"))
    colors = filament_colors(part_filament, release) if release or known_color else []
    skip_cli = os.environ.get("ORBITSCAN_SKIP_SLICER_LAUNCH") == "1" or "PYTEST_CURRENT_TEST" in os.environ

    if not skip_cli:
        with tempfile.TemporaryDirectory(prefix="orbitscan_3mf_cfg_", dir=str(out_path.parent)) as td:
            tdir = Path(td)
            prof = prepare_bambu_cli_profiles(
                tdir,
                settings=settings,
                printer_preset=printer_preset,
                part_filament=part_filament,
            )
            if prof is not None:
                _ensure_bambu_headless_prefs_macos()
                raw_3mf = tdir / "cli_out.3mf"
                cmd = [
                    str(prof["slicer_bin"]),
                    "--allow-mix-temp",
                    "--arrange", "1",
                    "--ensure-on-bed",
                    "--load-settings", f"{prof['machine_json']};{prof['process_json']}",
                    "--load-filaments", prof["filament_arg"],
                    "--outputdir", str(tdir),
                    "--export-3mf", "cli_out.3mf",
                    str(stl_path),
                ]
                try:
                    res = subprocess.run(
                        cmd,
                        cwd=str(tdir),
                        capture_output=True,
                        text=True,
                        timeout=90,
                        shell=False,
                        check=False,
                    )
                    if res.returncode == 0 and raw_3mf.is_file() and raw_3mf.stat().st_size > 0:
                        _inject_metadata_into_3mf(
                            raw_3mf,
                            out_path,
                            print_prep_meta=plan,
                            fallback_project_settings=portable_ps,
                            override_colors=colors,
                            process_diff_keys=prof.get("process_diff_keys") or (),
                            machine_diff_keys=prof.get("machine_diff_keys") or (),
                        )
                        return {
                            "engine": "bambu_studio_cli",
                            "slicer": prof["slicer_name"],
                            "embedded_project_settings": True,
                            "machine_preset": prof["machine_preset"],
                            "process_preset": prof["process_preset"],
                            "filament_preset": prof["filament_preset"],
                        }
                    _logger.warning(
                        "%s CLI .3mf export exited %s: %s",
                        prof["slicer_name"],
                        res.returncode,
                        (res.stderr or res.stdout or "")[-240:],
                    )
                except Exception as exc:
                    _logger.warning("%s CLI .3mf export failed: %s", prof["slicer_name"], str(exc)[:240])

    # Portable fallback (always produces a valid .3mf with full project_settings.config + print_prep metadata)
    buf = io.BytesIO()
    oriented_mesh.export(buf, file_type="3mf")
    raw_bytes = buf.getvalue()
    if not raw_bytes:
        raise RuntimeError("Failed to export oriented 3MF archive")
    with tempfile.NamedTemporaryFile(suffix=".3mf", dir=str(out_path.parent), delete=False) as tf:
        tf.write(raw_bytes)
        tmp_src = Path(tf.name)
    try:
        fallback_proc_keys = sorted(build_process_overrides({}, settings).keys())
        _inject_metadata_into_3mf(
            tmp_src,
            out_path,
            print_prep_meta=plan,
            fallback_project_settings=portable_ps,
            override_colors=colors,
            process_diff_keys=fallback_proc_keys,
        )
    finally:
        tmp_src.unlink(missing_ok=True)
    return {
        "engine": "embedded_project_settings",
        "slicer": None,
        # OrbitScan Studio can read these, but a slicer needs the full profile and loads only the part.
        "embedded_project_settings": False,
        "machine_preset": portable_ps.get("printer_settings_id", ""),
        "process_preset": "orbitscan_print_prep_custom",
        "filament_preset": portable_ps["filament_settings_id"][0],
    }
