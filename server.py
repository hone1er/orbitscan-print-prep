# SPDX-License-Identifier: AGPL-3.0-or-later
"""FastAPI server implementing the OrbitScan Extension HTTP Contract for Print Prep, Orientation & Simulation."""

from __future__ import annotations

import base64
import html
import json
import os
import re
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import trimesh
from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse

from agent_advisor import advisor_status, consult_workflow_agent
from orientation_engine import (
    apply_orientation,
    export_oriented_3mf,
    solve_orientations,
)
from preview_renderer import render_orientation_preview
from print_simulator import (
    detect_allowlisted_slicers,
    simulate_print_geometry,
    simulate_with_local_slicer_cli,
)
from slicer_advisor import recommend_slicer_settings, tune_settings_from_simulation

HERE = Path(__file__).resolve().parent
MANIFEST_PATH = HERE / "manifest.json"
JOBS_DIR = Path(os.environ.get("PRINT_PREP_JOBS_DIR", str(HERE / "_print_prep_jobs"))).resolve()
JOBS_DIR.mkdir(parents=True, exist_ok=True)

MAX_MODEL_BYTES = 120 * 1024 * 1024
MESH_EXTS = (".stl", ".3mf", ".obj")
_SAFE_JOB_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

app = FastAPI(title="OrbitScan Print Prep, Orientation & Simulation", version="0.2.0")
_JOBS: Dict[str, Dict[str, Any]] = {}


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _safe_filename(raw_name: str, fallback: str = "artifact.bin") -> str:
    clean = Path(str(raw_name or "").replace("\\", "/")).name
    clean = "".join(ch for ch in clean if ch.isalnum() or ch in ("-", "_", ".")).lstrip(".")
    return clean or fallback


def _safe_within(base: Path, target: Path) -> Path:
    if target.is_symlink():
        raise ValueError("Symlinks are not permitted")
    resolved_base = base.resolve()
    resolved_target = target.resolve()
    if not resolved_target.is_relative_to(resolved_base):
        raise ValueError("Path escapes jobs directory")
    return resolved_target


def _load_mesh_from_file(path: Path) -> trimesh.Trimesh:
    loaded = trimesh.load(str(path), force="mesh")
    if isinstance(loaded, trimesh.Scene):
        geoms = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)]
        if not geoms:
            raise ValueError("No triangle mesh found in uploaded file")
        loaded = trimesh.util.concatenate(geoms)
    if not isinstance(loaded, trimesh.Trimesh) or len(loaded.faces) == 0:
        raise ValueError("Uploaded file contains zero triangles")
    return loaded


def _build_summary_text(
    orientation: Dict[str, Any],
    settings: Dict[str, Any],
    sim_report: Dict[str, Any],
    agent_info: Dict[str, Any],
) -> str:
    lines = [
        f"Print Prep Verdict: {sim_report['verdict']} ({orientation['label']})",
        (
            f"Settings: {settings['material']} · {settings['layer_height_mm']} mm · "
            f"{settings['walls']} walls · {settings['infill_pct']}% {settings['infill_pattern']} · "
            f"supports={settings['support_type']} · brim={settings['brim_mm']} mm"
        ),
        (
            f"Metrics: wobble={orientation['wobble_risk']} (H/B {sim_report['effective_height_to_base']}), "
            f"cosmetic support={orientation['cosmetic_support_pct']:.1f}%, "
            f"support waste={sim_report['support_waste_pct']:.1f}%, "
            f"est={sim_report['estimated_total_grams']:.1f}g / {sim_report['estimated_print_time_min']:.0f} min"
        ),
    ]
    if agent_info.get("used"):
        lines.append(f"AI Advisor: applied refinements via {agent_info.get('provider')}.")
    for issue in sim_report.get("issues", [])[:4]:
        lines.append(issue)
    return "\n".join(lines)


async def _run_optimization_pipeline(
    mesh: trimesh.Trimesh,
    *,
    stem: str,
    jdir: Path,
    fields: Dict[str, Any],
    studio_advisor: Optional[Dict[str, Any]] = None,
    override_note: str = "",
) -> Dict[str, Any]:
    printer_preset = str(fields.get("printer_preset") or "Bambu Lab H2D / H2C (325x320)")
    material = str(fields.get("material") or "PETG").upper()
    quality_goal = str(fields.get("quality_goal") or "max_quality").lower()
    visible_faces = str(fields.get("visible_faces") or "auto").lower()
    nozzle_mm = float(fields.get("nozzle_mm") or 0.4)
    raw_agent_mode = str(fields.get("agent_mode") or "").strip().lower()
    if not raw_agent_mode:
        if "use_agent" in fields:
            raw_agent_mode = "inherit_studio" if bool(fields.get("use_agent")) else "deterministic_only"
        elif isinstance(studio_advisor, dict) and studio_advisor.get("endpoint"):
            raw_agent_mode = "inherit_studio"
        else:
            raw_agent_mode = "deterministic_only"
    do_simulate = bool(fields.get("simulate_print", True))
    pause_on_warn = bool(fields.get("pause_on_warn", False))
    install_notes = "\n".join(
        p for p in (str(fields.get("install_notes") or "").strip(), override_note.strip()) if p
    )

    eff_vis, candidates = solve_orientations(
        mesh,
        printer_preset=printer_preset,
        visible_faces=visible_faces,
        install_notes=install_notes,
        quality_goal=quality_goal,
    )
    if not candidates:
        raise ValueError("Could not generate orientation candidates for mesh")

    chosen_idx = 0
    settings = recommend_slicer_settings(
        candidates[chosen_idx],
        material=material,
        quality_goal=quality_goal,
        nozzle_mm=nozzle_mm,
        notes=install_notes,
    )

    agent_info: Dict[str, Any] = {"used": False, "via": "none", "reason": "deterministic_only mode", "overrides": {}}
    if raw_agent_mode in ("inherit_studio", "custom_override"):
        agent_info = await consult_workflow_agent(
            candidates=candidates,
            current_settings=settings,
            install_notes=install_notes,
            material=material,
            agent_mode=raw_agent_mode,
            studio_advisor=studio_advisor,
        )
        ov = agent_info.get("overrides") or {}
        if "visible_faces" in ov and ov["visible_faces"] != eff_vis:
            eff_vis, candidates = solve_orientations(
                mesh,
                printer_preset=printer_preset,
                visible_faces=ov["visible_faces"],
                install_notes=install_notes,
                quality_goal=quality_goal,
            )
        if "candidate_index" in ov and ov["candidate_index"] < len(candidates):
            chosen_idx = int(ov["candidate_index"])
            settings = recommend_slicer_settings(
                candidates[chosen_idx],
                material=material,
                quality_goal=quality_goal,
                nozzle_mm=nozzle_mm,
                notes=install_notes,
            )
        for k in ("walls", "infill_pct", "infill_pattern", "support_type", "brim_mm", "layer_height_mm"):
            if k in ov:
                settings[k] = ov[k]

    tuning_log: List[str] = []
    oriented_mesh = apply_orientation(mesh, candidates[chosen_idx])
    sim_report: Dict[str, Any]
    if do_simulate:
        sim_report = simulate_print_geometry(oriented_mesh, candidates[chosen_idx], settings)
        for _pass in range(2):
            if sim_report["verdict"] == "PASS":
                break
            next_idx, next_settings, actions = tune_settings_from_simulation(
                settings, sim_report, candidates, chosen_idx
            )
            if not actions:
                break
            tuning_log.extend(actions)
            chosen_idx = next_idx
            settings = next_settings
            oriented_mesh = apply_orientation(mesh, candidates[chosen_idx])
            sim_report = simulate_print_geometry(oriented_mesh, candidates[chosen_idx], settings)
    else:
        sim_report = {
            "engine": "skipped",
            "verdict": "PASS" if candidates[chosen_idx]["fits_bed"] else "FAIL",
            "effective_height_to_base": candidates[chosen_idx]["height_to_base_ratio"],
            "support_waste_pct": candidates[chosen_idx]["support_waste_pct"],
            "estimated_total_grams": 0.0,
            "estimated_print_time_min": 0.0,
            "checks": [],
            "issues": [] if candidates[chosen_idx]["fits_bed"] else ["[FAIL] Part exceeds bed dimensions."],
        }

    chosen = candidates[chosen_idx]
    stl_name = f"oriented_{stem}.stl"
    threemf_name = f"oriented_{stem}.3mf"
    preview_name = "orientation_preview.png"
    plan_name = "print_plan.json"
    sim_name = "simulation_report.json"

    stl_path = _safe_within(jdir, jdir / stl_name)
    oriented_mesh.export(str(stl_path))

    slicer_cli_check = simulate_with_local_slicer_cli(stl_path, jdir) if do_simulate else {"ran": False}
    sim_report["slicer_cli_check"] = slicer_cli_check

    plan = {
        "orientation_selected": chosen,
        "effective_visible_faces": eff_vis,
        "top_candidates": candidates[:5],
        "recommended_settings": settings,
        "tuning_log": tuning_log,
        "agent_advisor": agent_info,
        "readiness_verdict": sim_report["verdict"],
    }

    threemf_path = _safe_within(jdir, jdir / threemf_name)
    export_oriented_3mf(oriented_mesh, threemf_path, plan)

    preview_path = _safe_within(jdir, jdir / preview_name)
    render_orientation_preview(oriented_mesh, chosen, settings, sim_report, preview_path)

    plan_path = _safe_within(jdir, jdir / plan_name)
    plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")

    sim_path = _safe_within(jdir, jdir / sim_name)
    sim_path.write_text(json.dumps(sim_report, indent=2) + "\n", encoding="utf-8")

    artifacts = []
    for name, kind in (
        (threemf_name, "mesh"),
        (stl_name, "mesh"),
        (preview_name, "image"),
        (plan_name, "report"),
        (sim_name, "report"),
    ):
        fp = jdir / name
        artifacts.append({
            "name": name,
            "relpath": name,
            "kind": kind,
            "size_bytes": fp.stat().st_size if fp.is_file() else 0,
        })

    verdict = str(sim_report["verdict"])
    should_pause = (verdict == "FAIL") or (pause_on_warn and verdict == "WARN")
    summary_text = _build_summary_text(chosen, settings, sim_report, agent_info)

    outputs = {
        "oriented_model": stl_name,
        "oriented_3mf": threemf_name,
        "print_plan": plan_name,
        "simulation_report": sim_name,
        "orientation_preview": preview_name,
        "material": str(settings["material"]),
        "layer_height_mm": str(settings["layer_height_mm"]),
        "walls": str(settings["walls"]),
        "infill_pct": str(settings["infill_pct"]),
        "infill_pattern": str(settings["infill_pattern"]),
        "support_type": str(settings["support_type"]),
        "brim_mm": str(settings["brim_mm"]),
        "readiness_verdict": verdict,
        "ready_to_print": not should_pause,
        "cosmetic_support_pct": float(chosen["cosmetic_support_pct"]),
        "wobble_risk": str(chosen["wobble_risk"]),
        "support_waste_pct": float(sim_report["support_waste_pct"]),
        "summary_text": summary_text,
    }
    return {
        "status": "waiting_input" if should_pause else "completed",
        "needs_reply": should_pause,
        "open_questions": (
            [f"Print simulation returned {verdict}. Reply 'approve' to proceed anyway or provide orientation/support notes to re-run."]
            if should_pause
            else []
        ),
        "outputs": outputs,
        "plan": plan,
        "simulation": sim_report,
        "artifacts": artifacts,
        "summary_text": summary_text,
    }


@app.get("/", response_class=HTMLResponse)
async def home_page() -> HTMLResponse:
    slicers = detect_allowlisted_slicers()
    slicer_rows = "".join(
        f"<li><strong>{html.escape(str(s['name']))}</strong>: {'Detected' if s['installed'] else 'Not installed'}</li>"
        for s in slicers
    )
    adv = advisor_status()
    page = f"""<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>OrbitScan Print Prep &amp; Simulation</title>
<style>body{{font-family:system-ui,sans-serif;background:#0b1120;color:#e2e8f0;max-width:740px;margin:40px auto;padding:0 20px;line-height:1.5;}}
code{{background:#1e293b;padding:2px 6px;border-radius:4px;}}.card{{background:#111827;border:1px solid #1f2937;border-radius:12px;padding:16px;margin-top:16px;}}</style>
</head>
<body>
<h1>🧭 OrbitScan Print Prep, Orientation &amp; Simulation</h1>
<p>Multi-objective FDM orientation, cosmetic-face support avoidance, tall-part wobble prevention, slicer parameter tuning, and offline layer simulation.</p>
<div class="card"><h3>Allowlisted Local Slicers</h3><ul>{slicer_rows}</ul></div>
<div class="card"><h3>AI Workflow Advisor</h3><p>When run from OrbitScan Studio, <code>agent_mode=inherit_studio</code> uses Studio's active agent via a short-lived loopback proxy token (zero API keys exposed). Standalone env fallback enabled: <strong>{html.escape(str(adv['enabled']))}</strong>.</p></div>
<div class="card"><h3>Connect to OrbitScan Studio</h3>
<p>Add <code>http://127.0.0.1:{int(os.environ.get('PORT', '8565'))}</code> in OrbitScan Studio's <strong>Extension Store</strong>.</p></div>
</body></html>"""
    return HTMLResponse(page)


@app.get("/manifest.json")
async def get_manifest() -> Dict[str, Any]:
    data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    port = int(os.environ.get("PORT", "8565"))
    data["url"] = f"http://127.0.0.1:{port}"
    data["standalone_url"] = f"http://127.0.0.1:{port}"
    return data


@app.get("/status")
async def get_status() -> Dict[str, Any]:
    return {
        "ok": True,
        "extension": "print-prep",
        "slicers": detect_allowlisted_slicers(),
        "agent_advisor": advisor_status(),
        "jobs_count": len(_JOBS),
    }


@app.post("/run")
async def run_job(payload: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
    job_id = f"prep_{uuid.uuid4().hex[:8]}"
    fields = payload.get("fields") if isinstance(payload.get("fields"), dict) else {}
    title = str(payload.get("session_name") or payload.get("stl_filename") or job_id).strip()
    jdir = _safe_within(JOBS_DIR, JOBS_DIR / job_id)
    jdir.mkdir(parents=True, exist_ok=True)

    source_mesh_path: Optional[Path] = None
    total_bytes = 0
    raw_arts_in = payload.get("artifacts_in") if isinstance(payload.get("artifacts_in"), list) else []
    for art in raw_arts_in:
        if not isinstance(art, dict):
            continue
        raw_name = str(art.get("name") or art.get("relpath") or "").strip()
        b64_art = art.get("base64")
        if not raw_name or not b64_art:
            continue
        safe_name = _safe_filename(raw_name)
        if not safe_name.lower().endswith(MESH_EXTS):
            continue
        try:
            raw_bytes = base64.b64decode(b64_art, validate=True)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid base64 artifact '{safe_name}'") from exc
        total_bytes += len(raw_bytes)
        if total_bytes > MAX_MODEL_BYTES:
            raise HTTPException(status_code=413, detail="Mesh payload exceeds 120 MB safety limit")
        dst = _safe_within(jdir, jdir / f"input_{safe_name}")
        dst.write_bytes(raw_bytes)
        source_mesh_path = dst
        break

    if source_mesh_path is None:
        b64_mesh = payload.get("model_base64") or payload.get("stl_base64")
        if not b64_mesh:
            raise HTTPException(status_code=400, detail="Provide stl_base64, model_base64, or a mesh in artifacts_in.")
        raw_name = _safe_filename(str(payload.get("stl_filename") or payload.get("filename") or "part_mm.stl"), "part_mm.stl")
        if not raw_name.lower().endswith(MESH_EXTS):
            raw_name = "part_mm.stl"
        try:
            raw_bytes = base64.b64decode(b64_mesh, validate=True)
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Invalid base64 mesh payload") from exc
        total_bytes += len(raw_bytes)
        if total_bytes > MAX_MODEL_BYTES:
            raise HTTPException(status_code=413, detail="Mesh payload exceeds 120 MB safety limit")
        dst = _safe_within(jdir, jdir / f"input_{raw_name}")
        dst.write_bytes(raw_bytes)
        source_mesh_path = dst

    try:
        mesh = _load_mesh_from_file(source_mesh_path)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not parse 3D mesh: {exc}") from exc

    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", source_mesh_path.stem.replace("input_", "")).strip("_") or "part"
    studio_advisor = payload.get("studio_advisor") if isinstance(payload.get("studio_advisor"), dict) else None
    res = await _run_optimization_pipeline(
        mesh,
        stem=stem,
        jdir=jdir,
        fields=fields,
        studio_advisor=studio_advisor,
    )

    job = {
        "job_id": job_id,
        "title": title,
        "status": res["status"],
        "stage": f"Simulation {res['outputs']['readiness_verdict']}",
        "created_at": _now_iso(),
        "updated_at": _now_iso(),
        "message": res["summary_text"].splitlines()[0],
        "needs_reply": res["needs_reply"],
        "open_questions": res["open_questions"],
        "outputs": res["outputs"],
        "plan": res["plan"],
        "simulation": res["simulation"],
        "messages": [{"role": "assistant", "text": res["summary_text"]}],
        "artifacts": res["artifacts"],
        "_source_mesh": source_mesh_path.name,
        "_stem": stem,
        "_fields": dict(fields),
    }
    _JOBS[job_id] = job
    return {
        "ok": True,
        "job_id": job_id,
        "status": job["status"],
        "message": job["message"],
        "needs_reply": job["needs_reply"],
        "open_questions": job["open_questions"],
        "outputs": job["outputs"],
        "job": {k: v for k, v in job.items() if not k.startswith("_")},
    }


@app.get("/jobs")
async def list_jobs() -> Dict[str, Any]:
    public_jobs = [{k: v for k, v in j.items() if not k.startswith("_")} for j in reversed(list(_JOBS.values()))]
    return {"jobs": public_jobs, "count": len(public_jobs)}


@app.get("/jobs/{job_id}")
async def get_job(job_id: str) -> Dict[str, Any]:
    if not _SAFE_JOB_ID_RE.match(str(job_id or "")):
        raise HTTPException(status_code=400, detail="Invalid job_id")
    job = _JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return {k: v for k, v in job.items() if not k.startswith("_")}


@app.post("/jobs/{job_id}/reply")
async def reply_job(job_id: str, payload: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
    if not _SAFE_JOB_ID_RE.match(str(job_id or "")):
        raise HTTPException(status_code=400, detail="Invalid job_id")
    job = _JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    msg = str(payload.get("message") or "").strip()
    decision = str(payload.get("decision") or "").strip().lower()
    if not msg and not decision:
        raise HTTPException(status_code=400, detail="message or decision required")

    job["messages"].append({"role": "user", "text": msg or decision})
    if decision in ("approve", "approved", "accept") or msg.lower() in ("approve", "approved", "yes", "proceed", "ok"):
        job["status"] = "completed"
        job["needs_reply"] = False
        job["open_questions"] = []
        job["outputs"]["ready_to_print"] = True
        job["message"] = "Approved by operator — ready for downstream handoff."
        job["updated_at"] = _now_iso()
        return {"ok": True, "job_id": job_id, "status": "completed", "outputs": job["outputs"]}

    # Otherwise re-run optimization using operator notes
    jdir = _safe_within(JOBS_DIR, JOBS_DIR / job_id)
    src_path = _safe_within(jdir, jdir / str(job.get("_source_mesh") or ""))
    mesh = _load_mesh_from_file(src_path)
    res = await _run_optimization_pipeline(
        mesh,
        stem=str(job.get("_stem") or "part"),
        jdir=jdir,
        fields=dict(job.get("_fields") or {}),
        override_note=msg,
    )
    job.update({
        "status": res["status"],
        "stage": f"Simulation {res['outputs']['readiness_verdict']}",
        "message": res["summary_text"].splitlines()[0],
        "needs_reply": res["needs_reply"],
        "open_questions": res["open_questions"],
        "outputs": res["outputs"],
        "plan": res["plan"],
        "simulation": res["simulation"],
        "artifacts": res["artifacts"],
        "updated_at": _now_iso(),
    })
    job["messages"].append({"role": "assistant", "text": res["summary_text"]})
    return {"ok": True, "job_id": job_id, "status": job["status"], "outputs": job["outputs"]}


@app.get("/jobs/{job_id}/artifacts/{name}")
async def get_artifact(job_id: str, name: str) -> FileResponse:
    if not _SAFE_JOB_ID_RE.match(str(job_id or "")):
        raise HTTPException(status_code=400, detail="Invalid job_id")
    safe_name = _safe_filename(name)
    try:
        cand = _safe_within(JOBS_DIR, JOBS_DIR / job_id / safe_name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid artifact path") from exc
    if not cand.is_file():
        raise HTTPException(status_code=404, detail="Artifact not found")
    return FileResponse(
        cand,
        filename=safe_name,
        headers={
            "Content-Disposition": f'attachment; filename="{safe_name}"',
            "X-Content-Type-Options": "nosniff",
        },
    )


if __name__ == "__main__":
    import uvicorn

    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8565"))
    uvicorn.run(app, host=host, port=port, log_level="info")
