# SPDX-License-Identifier: AGPL-3.0-or-later
"""Opt-in AI workflow advisor for orientation & slicer parameter refinement.

Disabled by default unless `ORBITSCAN_PRINT_PREP_ALLOW_AGENT=1` or an explicit provider API key
is set. Never echoes secrets, keeps Google Gemini strictly pinned to
`https://generativelanguage.googleapis.com/v1beta`, and strictly clamps every AI-returned field
before simulation verifies the result.
"""

from __future__ import annotations

import base64
import json
import math
import os
import re
import urllib.parse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx

from orientation_engine import VISIBLE_FACE_MODES
from slicer_advisor import VALID_INFILL_PATTERNS, VALID_LAYER_HEIGHTS, VALID_NOZZLES, VALID_SUPPORT_TYPES

SKILL_PATH = Path(__file__).resolve().parent / "skills" / "fdm-print-prep" / "SKILL.md"
MAX_STAGED_STL_BYTES = 18 * 1024 * 1024
MAX_STAGED_IMAGE_BYTES = 2 * 1024 * 1024


def load_print_prep_skill() -> str:
    """Load the bundled FDM Print Prep & Support engineering skill markdown."""
    if not SKILL_PATH.is_file() or SKILL_PATH.is_symlink():
        return ""
    try:
        return SKILL_PATH.read_text(encoding="utf-8")[:15_000]
    except Exception:
        return ""

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
ADVISOR_TOKEN_HEADER = "X-OrbitScan-Advisor-Token"
STUDIO_ADVISOR_PATH = "/api/extensions/internal/agent-advise"
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def _validate_studio_advisor_endpoint(raw_url: str) -> str:
    """Strictly allow loopback http(s) URLs pointing at Studio's advisor proxy path."""
    url = str(raw_url or "").strip()
    if not url or any(ord(ch) < 32 or ord(ch) == 127 or ch.isspace() for ch in url):
        raise ValueError("Invalid Studio advisor endpoint.")
    parsed = urllib.parse.urlparse(url)
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        raise ValueError("Studio advisor endpoint must use http:// or https://.")
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise ValueError("Studio advisor endpoint must not contain userinfo.")
    if parsed.query or parsed.fragment:
        raise ValueError("Studio advisor endpoint must not contain query parameters or fragments.")
    if parsed.path != STUDIO_ADVISOR_PATH:
        raise ValueError(f"Studio advisor endpoint path must be exactly {STUDIO_ADVISOR_PATH}.")
    host = (parsed.hostname or "").strip().lower()
    if host not in _LOOPBACK_HOSTS:
        raise ValueError("Studio advisor endpoint must target a loopback host (127.0.0.1, localhost, ::1).")
    return url


def _load_studio_provider_hint() -> Tuple[Optional[str], Optional[str]]:
    raw_dir = os.environ.get("ORBITSCAN_STUDIO_DIR", "").strip()
    if not raw_dir:
        return None, None
    cfg_path = Path(raw_dir) / "scans" / "_cad_agent_config.json"
    if not cfg_path.is_file() or cfg_path.is_symlink():
        return None, None
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return str(data.get("ai_provider") or "").strip() or None, str(data.get("model") or "").strip() or None
    except Exception:
        pass
    return None, None


def advisor_status() -> Dict[str, Any]:
    enabled = os.environ.get("ORBITSCAN_PRINT_PREP_ALLOW_AGENT", "0").strip() == "1"
    has_gemini = bool(os.environ.get("GEMINI_API_KEY", "").strip())
    has_openai = bool(os.environ.get("OPENAI_API_KEY", "").strip())
    has_anthropic = bool(os.environ.get("ANTHROPIC_API_KEY", "").strip())
    has_ollama = bool(os.environ.get("OLLAMA_HOST", "").strip())
    studio_prov, studio_model = _load_studio_provider_hint()
    return {
        "enabled": enabled or has_gemini or has_openai or has_anthropic or has_ollama,
        "env_opt_in": enabled,
        "providers_configured": {
            "gemini": has_gemini,
            "openai": has_openai,
            "anthropic": has_anthropic,
            "ollama": has_ollama,
        },
        "studio_provider_hint": studio_prov,
        "studio_model_hint": studio_model,
    }


def validate_and_clamp_advisor_json(
    raw: Any,
    *,
    num_candidates: int,
) -> Dict[str, Any]:
    """Strictly clamp every AI-returned recommendation to safe physical bounds."""
    if not isinstance(raw, dict):
        return {}
    out: Dict[str, Any] = {}
    if isinstance(raw.get("visible_faces"), str) and raw["visible_faces"] in VISIBLE_FACE_MODES:
        out["visible_faces"] = raw["visible_faces"]
    if isinstance(raw.get("candidate_index"), int) and not isinstance(raw.get("candidate_index"), bool):
        if 0 <= raw["candidate_index"] < max(1, num_candidates):
            out["candidate_index"] = int(raw["candidate_index"])
    if isinstance(raw.get("walls"), (int, float)) and not isinstance(raw.get("walls"), bool):
        out["walls"] = max(2, min(6, int(round(raw["walls"]))))
    if isinstance(raw.get("infill_pct"), (int, float)) and not isinstance(raw.get("infill_pct"), bool):
        out["infill_pct"] = max(15, min(100, int(round(raw["infill_pct"]))))
    if isinstance(raw.get("brim_mm"), (int, float)) and not isinstance(raw.get("brim_mm"), bool):
        out["brim_mm"] = max(0, min(10, int(round(raw["brim_mm"]))))
    if isinstance(raw.get("infill_pattern"), str) and raw["infill_pattern"] in VALID_INFILL_PATTERNS:
        out["infill_pattern"] = raw["infill_pattern"]
    if isinstance(raw.get("support_type"), str) and raw["support_type"] in VALID_SUPPORT_TYPES:
        out["support_type"] = raw["support_type"]
    if raw.get("layer_height_mm") is not None:
        lh = str(raw["layer_height_mm"]).strip()
        if lh in VALID_LAYER_HEIGHTS:
            out["layer_height_mm"] = lh
    if isinstance(raw.get("nozzle_mm"), (int, float)) and not isinstance(raw.get("nozzle_mm"), bool):
        nv = float(raw["nozzle_mm"])
        if math.isfinite(nv) and 0.15 <= nv <= 1.0:
            out["nozzle_mm"] = min(VALID_NOZZLES, key=lambda n: abs(n - nv))
    if isinstance(raw.get("rotation_deg"), list) and len(raw["rotation_deg"]) == 3:
        vals: List[float] = []
        valid_rot = True
        for comp in raw["rotation_deg"]:
            if isinstance(comp, (int, float)) and not isinstance(comp, bool) and math.isfinite(float(comp)):
                vals.append(max(-360.0, min(360.0, float(comp))))
            else:
                valid_rot = False
                break
        if valid_rot:
            out["rotation_deg"] = vals
    if isinstance(raw.get("support_threshold_deg"), (int, float)) and not isinstance(raw.get("support_threshold_deg"), bool):
        out["support_threshold_deg"] = max(15, min(55, int(round(raw["support_threshold_deg"]))))
    if isinstance(raw.get("support_on_build_plate_only"), bool):
        out["support_on_build_plate_only"] = raw["support_on_build_plate_only"]
    if isinstance(raw.get("support_top_z_mm"), (int, float)) and not isinstance(raw.get("support_top_z_mm"), bool):
        out["support_top_z_mm"] = round(max(0.12, min(0.35, float(raw["support_top_z_mm"]))), 2)
    if isinstance(raw.get("support_interface_layers"), (int, float)) and not isinstance(raw.get("support_interface_layers"), bool):
        out["support_interface_layers"] = max(0, min(4, int(round(raw["support_interface_layers"]))))
    if isinstance(raw.get("outer_wall_speed_mm_s"), (int, float)) and not isinstance(raw.get("outer_wall_speed_mm_s"), bool):
        out["outer_wall_speed_mm_s"] = max(30, min(200, int(round(raw["outer_wall_speed_mm_s"]))))
    if isinstance(raw.get("tall_part_accel_cap_mm_s2"), (int, float)) and not isinstance(raw.get("tall_part_accel_cap_mm_s2"), bool):
        out["tall_part_accel_cap_mm_s2"] = max(1000, min(8000, int(round(raw["tall_part_accel_cap_mm_s2"]))))
    if isinstance(raw.get("elephant_foot_comp_mm"), (int, float)) and not isinstance(raw.get("elephant_foot_comp_mm"), bool):
        out["elephant_foot_comp_mm"] = round(max(0.0, min(0.35, float(raw["elephant_foot_comp_mm"]))), 2)
    if isinstance(raw.get("note"), str) and raw["note"].strip():
        out["note"] = raw["note"].strip()[:240]
    return out


def _extract_json_object(text: str) -> Dict[str, Any]:
    raw = str(text or "").strip()
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        return {}
    try:
        parsed = json.loads(m.group(0))
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


async def consult_workflow_agent(
    *,
    candidates: List[Dict[str, Any]],
    current_settings: Dict[str, Any],
    install_notes: str = "",
    material: str = "PETG",
    agent_mode: str = "inherit_studio",
    studio_advisor: Optional[Dict[str, Any]] = None,
    source_mesh_path: Optional[Path] = None,
    preview_image_path: Optional[Path] = None,
    reference_photos: Optional[List[Dict[str, Any]]] = None,
    part_filament: Optional[Dict[str, Any]] = None,
    pre_simulation: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Optionally ask Studio's advisor proxy or a standalone env-configured model to refine print prep."""
    mode = str(agent_mode or "inherit_studio").strip().lower()
    if mode == "deterministic_only":
        return {
            "used": False,
            "via": "none",
            "skill_used": None,
            "files_provided": [],
            "reason": "Deterministic physics mode selected.",
            "overrides": {},
        }

    skill_md = load_print_prep_skill()
    system_prompt = skill_md or "You are an FDM print-prep engineer balancing low cost, high quality, and repeatability. Return ONLY a strict JSON object."

    top_summary = [
        {
            "index": i,
            "label": c["label"],
            "extents_mm": c["extents_mm"],
            "wobble_risk": c["wobble_risk"],
            "height_to_base_ratio": c["height_to_base_ratio"],
            "cosmetic_support_pct": c["cosmetic_support_pct"],
            "support_waste_pct": c["support_waste_pct"],
            "overhang_45_pct": c.get("overhang_45_pct"),
            "overhang_60_pct": c.get("overhang_60_pct"),
            "floating_islands": c.get("floating_islands"),
            "fits_bed": c["fits_bed"],
        }
        for i, c in enumerate(candidates[:8])
    ]
    baseline_keys = (
        "nozzle_mm",
        "layer_height_mm",
        "walls",
        "infill_pct",
        "infill_pattern",
        "support_type",
        "support_threshold_deg",
        "support_on_build_plate_only",
        "support_top_z_mm",
        "support_interface_layers",
        "brim_mm",
        "outer_wall_speed_mm_s",
        "tall_part_accel_cap_mm_s2",
        "elephant_foot_comp_mm",
    )
    baseline_ctx = {k: current_settings.get(k) for k in baseline_keys}
    part_context = {
        "material": material,
        "part_filament": part_filament or {},
        "install_notes": install_notes or "",
        "baseline_settings": baseline_ctx,
        "baseline_simulation": {
            "verdict": (pre_simulation or {}).get("verdict"),
            "effective_height_to_base": (pre_simulation or {}).get("effective_height_to_base"),
            "support_waste_pct": (pre_simulation or {}).get("support_waste_pct"),
            "estimated_total_grams": (pre_simulation or {}).get("estimated_total_grams"),
            "estimated_print_time_min": (pre_simulation or {}).get("estimated_print_time_min"),
            "issues": (pre_simulation or {}).get("issues") or [],
        },
    }

    workspace_files: List[Dict[str, str]] = []
    files_provided: List[str] = []
    if skill_md:
        workspace_files.append({
            "name": "SKILL.md",
            "base64": base64.b64encode(skill_md.encode("utf-8")).decode("ascii"),
        })
        files_provided.append("SKILL.md")
    if source_mesh_path is not None and source_mesh_path.is_file() and not source_mesh_path.is_symlink():
        if source_mesh_path.stat().st_size <= MAX_STAGED_STL_BYTES:
            ext = source_mesh_path.suffix.lower() if source_mesh_path.suffix.lower() in (".stl", ".3mf", ".obj") else ".stl"
            fname = f"input_part{ext}"
            workspace_files.append({
                "name": fname,
                "base64": base64.b64encode(source_mesh_path.read_bytes()).decode("ascii"),
            })
            files_provided.append(fname)
    cand_bytes = json.dumps(top_summary, indent=2).encode("utf-8")
    workspace_files.append({"name": "orientation_candidates.json", "base64": base64.b64encode(cand_bytes).decode("ascii")})
    files_provided.append("orientation_candidates.json")
    ctx_bytes = json.dumps(part_context, indent=2).encode("utf-8")
    workspace_files.append({"name": "part_context.json", "base64": base64.b64encode(ctx_bytes).decode("ascii")})
    files_provided.append("part_context.json")

    images: List[Dict[str, str]] = []
    if preview_image_path is not None and preview_image_path.is_file() and not preview_image_path.is_symlink():
        raw_prev = preview_image_path.read_bytes()
        if raw_prev and len(raw_prev) <= MAX_STAGED_IMAGE_BYTES:
            prev_b64 = base64.b64encode(raw_prev).decode("ascii")
            images.append({"name": "orientation_preview.png", "base64": prev_b64})
            workspace_files.append({"name": "orientation_preview.png", "base64": prev_b64})
            files_provided.append("orientation_preview.png")
    for idx, photo in enumerate((reference_photos or [])[:2]):
        if not isinstance(photo, dict):
            continue
        raw_b64 = str(photo.get("base64") or "").strip()
        if not raw_b64:
            continue
        if len(raw_b64) <= 4 * (MAX_STAGED_IMAGE_BYTES // 3 + 2):
            images.append({"name": f"reference_photo_{idx + 1}.jpg", "base64": raw_b64})

    prompt = (
        "Follow the `fdm-print-prep` skill to orient and prepare this part for the best balance of "
        "low cost, high quality, and consistent repeatability. Return ONLY a single JSON object with keys:\n"
        '{"visible_faces":"auto|top|front|top_and_front|outer_sides|none_functional",'
        '"candidate_index":0,"nozzle_mm":0.4,"layer_height_mm":"0.16","walls":4,"infill_pct":20,'
        '"infill_pattern":"gyroid|cubic|adaptive_cubic|rectilinear",'
        '"support_type":"none|tree_slim|tree_auto|tree_strong|normal_snug",'
        '"support_threshold_deg":32,"support_on_build_plate_only":true,"support_top_z_mm":0.24,'
        '"support_interface_layers":2,"brim_mm":4,"outer_wall_speed_mm_s":80,'
        '"tall_part_accel_cap_mm_s2":3500,"elephant_foot_comp_mm":0.15,"note":"short rationale"}\n'
        "(Optionally include \"rotation_deg\":[rx,ry,rz] only if better than every indexed candidate.)\n"
        f"Material: {material}\nFilament metadata: {json.dumps(part_filament or {})}\n"
        f"Install notes: {install_notes or 'none'}\n"
        f"Baseline settings: {json.dumps(baseline_ctx)}\n"
        f"Baseline simulation: {json.dumps(part_context['baseline_simulation'])}\n"
        f"Top orientations: {json.dumps(top_summary)}"
    )

    # Prefer OrbitScan Studio's loopback AI Advisor Proxy when provided (zero API keys sent to extension)
    if isinstance(studio_advisor, dict) and studio_advisor.get("endpoint") and studio_advisor.get("token"):
        try:
            endpoint = _validate_studio_advisor_endpoint(str(studio_advisor["endpoint"]))
        except ValueError as exc:
            return {
                "used": False,
                "via": "studio_proxy",
                "skill_used": "fdm-print-prep" if skill_md else None,
                "files_provided": files_provided,
                "reason": f"Rejected unsafe Studio advisor endpoint: {exc}",
                "overrides": {},
            }
        token = str(studio_advisor["token"]).strip()
        is_https = endpoint.lower().startswith("https://")
        try:
            # Self-signed local dev certs are permitted strictly on verified loopback hosts only.
            async with httpx.AsyncClient(
                timeout=95.0,
                follow_redirects=False,
                verify=False if is_https else True,
            ) as client:
                proxy_body: Dict[str, Any] = {
                    "system_prompt": system_prompt,
                    "prompt": prompt,
                    "timeout_s": 90.0,
                }
                if images:
                    proxy_body["images"] = images
                if workspace_files:
                    proxy_body["workspace_files"] = workspace_files
                resp = await client.post(
                    endpoint,
                    headers={ADVISOR_TOKEN_HEADER: token, "Content-Type": "application/json"},
                    json=proxy_body,
                )
                resp.raise_for_status()
                body = resp.json()
        except Exception as exc:
            return {
                "used": False,
                "via": "studio_proxy",
                "skill_used": "fdm-print-prep" if skill_md else None,
                "files_provided": files_provided,
                "reason": f"Studio AI advisor proxy unavailable ({type(exc).__name__}); kept deterministic plan.",
                "overrides": {},
            }
        if not isinstance(body, dict) or not body.get("used"):
            return {
                "used": False,
                "via": "studio_proxy",
                "skill_used": "fdm-print-prep" if skill_md else None,
                "files_provided": files_provided,
                "provider": str(body.get("provider") or "") if isinstance(body, dict) else "",
                "model": str(body.get("model") or "") if isinstance(body, dict) else "",
                "reason": str(body.get("reason") or "Studio advisor declined or returned empty.") if isinstance(body, dict) else "Invalid proxy reply.",
                "overrides": {},
            }
        overrides = validate_and_clamp_advisor_json(
            _extract_json_object(str(body.get("text") or "")),
            num_candidates=len(candidates),
        )
        return {
            "used": bool(overrides),
            "via": "studio_proxy",
            "skill_used": "fdm-print-prep" if skill_md else None,
            "files_provided": files_provided,
            "provider": str(body.get("provider") or "studio"),
            "model": str(body.get("model") or ""),
            "overrides": overrides,
            "reason": "" if overrides else "Studio advisor response did not include valid overrides.",
        }

    # Standalone fallback (env-var opt-in only)
    st = advisor_status()
    if not st["enabled"]:
        return {
            "used": False,
            "via": "standalone_env",
            "skill_used": "fdm-print-prep" if skill_md else None,
            "files_provided": files_provided,
            "reason": "No Studio advisor token and standalone AI advisor disabled (set ORBITSCAN_PRINT_PREP_ALLOW_AGENT=1 or configure a provider key); using deterministic physics advisor.",
            "overrides": {},
        }

    try:
        async with httpx.AsyncClient(timeout=20.0, follow_redirects=False) as client:
            if os.environ.get("GEMINI_API_KEY", "").strip():
                key = os.environ["GEMINI_API_KEY"].strip()
                resp = await client.post(
                    f"{GEMINI_BASE_URL}/models/gemini-2.5-flash:generateContent",
                    headers={"x-goog-api-key": key},
                    json={"contents": [{"parts": [{"text": prompt}]}]},
                )
                resp.raise_for_status()
                text = (
                    resp.json()
                    .get("candidates", [{}])[0]
                    .get("content", {})
                    .get("parts", [{}])[0]
                    .get("text", "")
                )
                overrides = validate_and_clamp_advisor_json(_extract_json_object(text), num_candidates=len(candidates))
                return {"used": bool(overrides), "provider": "google_gemini", "overrides": overrides}

            if os.environ.get("OPENAI_API_KEY", "").strip():
                key = os.environ["OPENAI_API_KEY"].strip()
                resp = await client.post(
                    "https://api.openai.com/v1/chat/completions",
                    headers={"Authorization": f"Bearer {key}"},
                    json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": prompt}], "temperature": 0.1},
                )
                resp.raise_for_status()
                text = resp.json()["choices"][0]["message"]["content"]
                overrides = validate_and_clamp_advisor_json(_extract_json_object(text), num_candidates=len(candidates))
                return {"used": bool(overrides), "provider": "openai", "overrides": overrides}

            if os.environ.get("ANTHROPIC_API_KEY", "").strip():
                key = os.environ["ANTHROPIC_API_KEY"].strip()
                resp = await client.post(
                    "https://api.anthropic.com/v1/messages",
                    headers={"x-api-key": key, "anthropic-version": "2023-06-01"},
                    json={"model": "claude-3-5-haiku-latest", "max_tokens": 300, "messages": [{"role": "user", "content": prompt}]},
                )
                resp.raise_for_status()
                text = resp.json().get("content", [{}])[0].get("text", "")
                overrides = validate_and_clamp_advisor_json(_extract_json_object(text), num_candidates=len(candidates))
                return {"used": bool(overrides), "provider": "anthropic", "overrides": overrides}

            if os.environ.get("OLLAMA_HOST", "").strip():
                host = os.environ["OLLAMA_HOST"].strip().rstrip("/")
                resp = await client.post(
                    f"{host}/api/generate",
                    json={"model": os.environ.get("OLLAMA_MODEL", "llama3.2"), "prompt": prompt, "stream": False},
                )
                resp.raise_for_status()
                text = str(resp.json().get("response") or "")
                overrides = validate_and_clamp_advisor_json(_extract_json_object(text), num_candidates=len(candidates))
                return {"used": bool(overrides), "provider": "ollama", "overrides": overrides}
    except Exception as exc:
        return {"used": False, "reason": f"AI advisor unavailable ({type(exc).__name__}); kept deterministic plan.", "overrides": {}}

    return {"used": False, "reason": "No API key or OLLAMA_HOST configured; kept deterministic plan.", "overrides": {}}
