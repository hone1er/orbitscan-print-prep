# SPDX-License-Identifier: AGPL-3.0-or-later
"""FastAPI server implementing the OrbitScan Extension HTTP Contract for Print Prep, Orientation & Simulation."""

from __future__ import annotations

import asyncio
import base64
import html
import json
import logging
import os
import re
import unicodedata
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set

import trimesh
from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse

from agent_advisor import advisor_status, consult_workflow_agent
from bambu_3mf_exporter import describe_slicer_file, export_configured_3mf
from orientation_engine import (
    _compute_visible_face_mask,
    apply_orientation,
    evaluate_custom_euler_orientation,
    needs_stabilisers,
    parse_bed_dims,
    put_smoothest_forward,
    rank_sliced_poses,
    set_sacrificial_supports,
    solve_orientations,
)
from preview_renderer import render_orientation_comparison_sheet, render_orientation_preview
from print_simulator import (
    apply_slicer_estimate,
    detect_allowlisted_slicers,
    simulate_print_geometry,
    simulate_with_local_slicer_cli,
)
from slicer_advisor import recommend_slicer_settings, tune_settings_from_simulation
from support_materials import apply_release_support, cheaper_base, plan_release_support, releases, tray_family

HERE = Path(__file__).resolve().parent
MANIFEST_PATH = HERE / "manifest.json"
JOBS_DIR = Path(os.environ.get("PRINT_PREP_JOBS_DIR", str(HERE / "_print_prep_jobs"))).resolve()
JOBS_DIR.mkdir(parents=True, exist_ok=True)

MAX_MODEL_BYTES = 120 * 1024 * 1024
MESH_EXTS = (".stl", ".3mf", ".obj")
_JOB_STATE_NAME = ".job.json"  # the leading dot keeps it out of the artifact route
MAX_RESTORED_JOBS = 50
_SAFE_JOB_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

app = FastAPI(title="OrbitScan Print Prep, Orientation & Simulation", version="0.2.0")
_JOBS: Dict[str, Dict[str, Any]] = {}
_BG_TASKS: Set[asyncio.Task[Any]] = set()
_logger = logging.getLogger(__name__)


def _public_job(job: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in job.items() if not k.startswith("_")}


def _save_job(job: Dict[str, Any]) -> None:
    """Keep the job on disk so its files stay reachable after a restart (never the advisor pass or photos)."""
    keep = {k: v for k, v in job.items() if k not in ("_studio_advisor", "_reference_photos")}
    try:
        path = JOBS_DIR / str(job["job_id"]) / _JOB_STATE_NAME
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(keep), encoding="utf-8")
        os.replace(tmp, path)
    except (OSError, TypeError, ValueError) as exc:
        _logger.warning("Could not save job %s: %s", job.get("job_id"), exc)


def _load_saved_jobs() -> None:
    saved: List[Dict[str, Any]] = []
    for path in JOBS_DIR.glob(f"prep_*/{_JOB_STATE_NAME}"):
        try:
            job = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(job, dict) or job.get("job_id") != path.parent.name:
            continue
        if job.get("status") in ("queued", "running"):
            job.update({
                "status": "failed",
                "stage": "Interrupted",
                "message": "Print Prep restarted while this job was running. Start it again.",
                "needs_reply": False,
                "open_questions": [],
            })
        saved.append(job)
    for job in sorted(saved, key=lambda j: str(j.get("created_at") or ""))[-MAX_RESTORED_JOBS:]:
        _JOBS.setdefault(job["job_id"], job)


def _spawn_background_task(coro: Any) -> asyncio.Task[Any]:
    task = asyncio.create_task(coro)
    _BG_TASKS.add(task)
    task.add_done_callback(_BG_TASKS.discard)
    return task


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
            f"Settings: {settings['material']} · {settings.get('nozzle_mm', 0.4)} mm nozzle · {settings['layer_height_mm']} mm · "
            f"{settings['walls']} walls · {settings['infill_pct']}% {settings['infill_pattern']} · "
            f"supports={settings['support_type']} · brim={settings.get('brim_type', 'outer_only')}/{settings['brim_mm']} mm"
        ),
        (
            f"Metrics: wobble={orientation['wobble_risk']} (H/B {sim_report['effective_height_to_base']}), "
            f"cosmetic support={orientation['cosmetic_support_pct']:.1f}%, "
            f"support waste={sim_report['support_waste_pct']:.1f}%, "
            f"est={sim_report['estimated_total_grams']:.1f}g / {sim_report['estimated_print_time_min']:.0f} min"
            + (f" / about ${sim_report['estimated_cost']:.2f} of filament" if sim_report.get("estimated_cost") else "")
        ),
    ]
    release = settings.get("release_support")
    if release:
        body = release["material"] if release["base"] == "release" else settings["material"]
        lines.append(f"Supports: {release['material']} where they touch the part, {body} for the rest. They peel off by hand.")
    if agent_info.get("used"):
        sk = f" w/ {agent_info['skill_used']}" if agent_info.get("skill_used") else ""
        lines.append(f"AI Advisor: applied refinements via {agent_info.get('provider')}{sk}.")
    elif agent_info.get("via") != "none" and agent_info.get("reason"):
        lines.append(f"[NOTE] No AI advice in this plan, only the automatic rules: {agent_info['reason']}")
    if settings.get("extra_support_notes"):
        lines.append(f"Extra Support Notes: {settings['extra_support_notes']}")
    fins = orientation.get("sacrificial_fins")
    if fins:
        kind = "Stabilisers" if orientation.get("sturdy_fins") else "Breakaway fins"
        lines.append(
            f"{kind}: {fins['count']} added to the print file on hidden faces ({fins['volume_cm3']} cm³). "
            "Snap them off after printing; your CAD model is unchanged."
        )
    for issue in sim_report.get("issues", [])[:4]:
        lines.append(issue)
    return "\n".join(lines)


SLICED_CANDIDATES = 3


async def _measure_candidates(
    slices: Dict[int, tuple],
    jdir: Path,
    printer_preset: str,
    part_filament: Dict[str, Any],
    printer_context: Optional[Dict[str, Any]],
) -> None:
    """Slice the leading poses, two at a time, and put the real weight and time in their reports."""
    gate = asyncio.Semaphore(2)

    async def _one(stl: Path, settings: Dict[str, Any], sim: Dict[str, Any]) -> None:
        async with gate:
            check = await asyncio.to_thread(
                simulate_with_local_slicer_cli,
                stl,
                jdir,
                settings=settings,
                printer_preset=printer_preset,
                part_filament=part_filament,
            )
        apply_slicer_estimate(sim, check, settings, printer_context, part_filament)
        stl.unlink(missing_ok=True)

    await asyncio.gather(*(_one(*item) for item in slices.values()))


async def _run_optimization_pipeline(
    mesh: trimesh.Trimesh,
    *,
    stem: str,
    jdir: Path,
    fields: Dict[str, Any],
    studio_advisor: Optional[Dict[str, Any]] = None,
    source_mesh_path: Optional[Path] = None,
    reference_photos: Optional[List[Dict[str, Any]]] = None,
    part_filament: Optional[Dict[str, Any]] = None,
    printer_context: Optional[Dict[str, Any]] = None,
    override_note: str = "",
    progress_cb: Optional[Callable[[str, str], None]] = None,
) -> Dict[str, Any]:
    def _report(stage: str, msg: str) -> None:
        if progress_cb is not None:
            progress_cb(stage, msg)

    jdir.mkdir(parents=True, exist_ok=True)
    printer_preset = str(fields.get("printer_preset") or "Bambu Lab H2D / H2C (325x320)")
    pf = dict(part_filament) if isinstance(part_filament, dict) else {}
    material = str(pf.get("material") or fields.get("material") or "PETG").upper()
    pf["material"] = material
    quality_goal = str(fields.get("quality_goal") or "max_quality").lower()
    visible_faces = str(fields.get("visible_faces") or "auto").lower()
    nozzle_req = fields.get("nozzle_mm") if fields.get("nozzle_mm") not in (None, "") else "0.4"
    nozzle_locked = str(nozzle_req).strip().lower() != "auto"
    fin_nozzle = float(nozzle_req) if nozzle_locked else 0.4
    release, release_note = plan_release_support(
        fields.get("support_material"),
        pf,
        printer_context,
        slot=str(fields.get("support_filament_slot") or ""),
    )
    allow_sacrificial = str(fields.get("sacrificial_supports") or "auto").strip().lower() != "never"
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

    _report("Evaluating orientations", "Scoring part orientations for cosmetic faces and stability...")
    eff_vis, candidates = await asyncio.to_thread(
        solve_orientations,
        mesh,
        printer_preset=printer_preset,
        visible_faces=visible_faces,
        install_notes=install_notes,
        quality_goal=quality_goal,
        allow_sacrificial=allow_sacrificial,
        nozzle_mm=fin_nozzle,
        release_support=bool(release),
    )
    if not candidates:
        raise ValueError("Could not generate orientation candidates for mesh")

    def _settings_for(cand: Dict[str, Any], nozzle: Any = nozzle_req) -> Dict[str, Any]:
        return recommend_slicer_settings(
            cand,
            material=material,
            quality_goal=quality_goal,
            nozzle_mm=nozzle,
            notes=install_notes,
            part_filament=pf,
            release=release,
        )

    chosen_idx = 0
    orientation_chosen = False
    candidates = put_smoothest_forward(candidates, SLICED_CANDIDATES)

    preview_name = f"{stem}_orientation_preview.png"
    preview_path = _safe_within(jdir, jdir / preview_name)
    comparison_name = f"{stem}_orientation_comparison.png"
    comparison_path = _safe_within(jdir, jdir / comparison_name)

    # Measure the leading poses first: real time and cost decide between poses that look equally good.
    top = candidates[:4]
    cand_sims: List[Dict[str, Any]] = []
    cand_settings: List[Dict[str, Any]] = []
    slices: Dict[int, tuple] = {}
    if do_simulate or raw_agent_mode != "deterministic_only":
        for ci, cand in enumerate(top):
            cand_mesh = await asyncio.to_thread(apply_orientation, mesh, cand, nozzle_mm=fin_nozzle)
            cand_settings.append(_settings_for(cand))
            cand_sims.append(await asyncio.to_thread(
                simulate_print_geometry,
                cand_mesh,
                cand,
                cand_settings[ci],
                printer_context=printer_context,
                part_filament=pf,
            ))
            if do_simulate and ci < SLICED_CANDIDATES:
                cand_stl = _safe_within(jdir, jdir / f"candidate_{ci}.stl")
                await asyncio.to_thread(cand_mesh.export, str(cand_stl))
                slices[ci] = (cand_stl, cand_settings[ci], cand_sims[ci])
    if slices:
        _report("Slicing the leading orientations", "Measuring real filament, time, and cost for each pose...")
        await _measure_candidates(slices, jdir, printer_preset, pf, printer_context)
        if any(sim.get("estimate_source") == "slicer" for sim in cand_sims):
            measured = len(slices)
            order = rank_sliced_poses(top[:measured], cand_sims[:measured], quality_goal) + list(range(measured, len(top)))
            cand_sims = [cand_sims[i] for i in order]
            candidates = [*(top[i] for i in order), *candidates[len(top):]]
    settings = _settings_for(candidates[0])
    try:
        await asyncio.to_thread(render_orientation_comparison_sheet, mesh, candidates[:4], comparison_path, nozzle_mm=fin_nozzle)
    except Exception:
        pass

    agent_info: Dict[str, Any] = {
        "used": False,
        "via": "none",
        "skill_used": None,
        "files_provided": [],
        "reason": "deterministic_only mode",
        "overrides": {},
        "needs_user_decision": False,
        "user_questions": [],
    }
    if raw_agent_mode in ("inherit_studio", "custom_override"):
        _report("Consulting AI advisor", "Comparing top orientations & requesting slicer tuning advice...")
        candidate_sims: List[Dict[str, Any]] = []
        try:
            lead_mesh = await asyncio.to_thread(apply_orientation, mesh, candidates[0], nozzle_mm=fin_nozzle)
            await asyncio.to_thread(render_orientation_preview, lead_mesh, candidates[0], settings, cand_sims[0], preview_path)
        except Exception:
            pass
        for ci, (cand, csim) in enumerate(zip(candidates, cand_sims)):
            candidate_sims.append({
                "index": ci,
                "label": cand["label"],
                "verdict": csim["verdict"],
                "effective_height_to_base": csim["effective_height_to_base"],
                "support_waste_pct": csim["support_waste_pct"],
                "estimated_total_grams": csim["estimated_total_grams"],
                "estimated_print_time_min": csim["estimated_print_time_min"],
                "estimated_cost": csim.get("estimated_cost"),
                "estimate_source": csim.get("estimate_source", "geometry"),
                "outside_support_pct": cand["cosmetic_support_pct"],
                "layer_step_pct": cand["layer_step_pct"],
                "stabiliser_safety": cand.get("rocking_safety") if cand.get("sturdy_fins") else None,
                "sacrificial_fins": cand.get("sacrificial_fins"),
                "issues": csim["issues"],
            })

        agent_info = await consult_workflow_agent(
            candidates=candidates,
            current_settings=settings,
            install_notes=install_notes,
            material=material,
            agent_mode=raw_agent_mode,
            studio_advisor=studio_advisor,
            source_mesh_path=source_mesh_path,
            preview_image_path=preview_path if preview_path.is_file() else None,
            comparison_image_path=comparison_path if comparison_path.is_file() else None,
            reference_photos=reference_photos,
            part_filament=pf,
            pre_simulation=cand_sims[0],
            candidate_simulations=candidate_sims,
            nozzle_locked=nozzle_locked,
            printer_context=printer_context,
        )
        ov = agent_info.get("overrides") or {}
        if "visible_faces" in ov and ov["visible_faces"] != eff_vis:
            eff_vis, candidates = await asyncio.to_thread(
                solve_orientations,
                mesh,
                printer_preset=printer_preset,
                visible_faces=ov["visible_faces"],
                install_notes=install_notes,
                quality_goal=quality_goal,
                allow_sacrificial=allow_sacrificial,
                nozzle_mm=fin_nozzle,
                release_support=bool(release),
            )
        eff_nozzle_for_recalc = nozzle_req if nozzle_locked else ov.get("nozzle_mm", nozzle_req)
        if "rotation_deg" in ov:
            bed_dims = parse_bed_dims(printer_preset)
            vis_mask = _compute_visible_face_mask(mesh, eff_vis)
            custom_cand = await asyncio.to_thread(
                evaluate_custom_euler_orientation,
                mesh,
                ov["rotation_deg"],
                bed_dims_mm=bed_dims,
                visible_mask=vis_mask,
                quality_goal=quality_goal,
                release_support=bool(release),
            )
            if allow_sacrificial and needs_stabilisers(custom_cand):
                custom_cand = await asyncio.to_thread(
                    set_sacrificial_supports,
                    mesh,
                    {**custom_cand, "visible_mode": eff_vis},
                    True,
                    printer_preset=printer_preset,
                    quality_goal=quality_goal,
                    nozzle_mm=fin_nozzle,
                )
            candidates.append(custom_cand)
            chosen_idx = len(candidates) - 1
            settings = _settings_for(candidates[chosen_idx], eff_nozzle_for_recalc)
        elif "candidate_index" in ov and ov["candidate_index"] < len(candidates):
            chosen_idx = int(ov["candidate_index"])
            settings = _settings_for(candidates[chosen_idx], eff_nozzle_for_recalc)
        # Stabilisers on a tall easy-release pose are a safety measure, so advice cannot remove them.
        keep_fins = bool(candidates[chosen_idx].get("sturdy_fins")) and ov.get("sacrificial_supports") is False
        if isinstance(ov.get("sacrificial_supports"), bool) and allow_sacrificial and not keep_fins:
            candidates[chosen_idx] = await asyncio.to_thread(
                set_sacrificial_supports,
                mesh,
                candidates[chosen_idx],
                ov["sacrificial_supports"],
                printer_preset=printer_preset,
                quality_goal=quality_goal,
                nozzle_mm=fin_nozzle,
            )
        orientation_chosen = "candidate_index" in ov or "rotation_deg" in ov
        for k in (
            "nozzle_mm",
            "walls",
            "infill_pct",
            "infill_pattern",
            "support_type",
            "support_threshold_deg",
            "support_on_build_plate_only",
            "support_top_z_mm",
            "support_interface_layers",
            "brim_type",
            "brim_mm",
            "layer_height_mm",
            "outer_wall_speed_mm_s",
            "tall_part_accel_cap_mm_s2",
            "elephant_foot_comp_mm",
            "extra_support_notes",
            "orientation_comparison_notes",
        ):
            if k == "nozzle_mm" and nozzle_locked:
                continue
            if k in ov:
                settings[k] = ov[k]
        if int(settings.get("brim_mm") or 0) <= 0:
            settings["brim_type"] = "no_brim"
        elif settings.get("brim_type") not in ("outer_only", "outer_and_inner"):
            settings["brim_type"] = "outer_only"
        settings = apply_release_support(settings, release)

    tuning_log: List[str] = [release_note] if release_note else []
    _report("Simulating printability", "Running geometric layer simulation...")
    oriented_mesh = await asyncio.to_thread(apply_orientation, mesh, candidates[chosen_idx], nozzle_mm=fin_nozzle)
    sim_report: Dict[str, Any]
    if do_simulate:
        sim_report = await asyncio.to_thread(
            simulate_print_geometry,
            oriented_mesh,
            candidates[chosen_idx],
            settings,
            printer_context=printer_context,
            part_filament=pf,
        )
        for _pass in range(2):
            if sim_report["verdict"] == "PASS":
                break
            next_idx, next_settings, actions = await asyncio.to_thread(
                tune_settings_from_simulation,
                settings,
                sim_report,
                candidates,
                chosen_idx,
                orientation_chosen=orientation_chosen,
                support_chosen="support_type" in (agent_info.get("overrides") or {}),
            )
            if not actions:
                break
            tuning_log.extend(actions)
            chosen_idx = next_idx
            settings = apply_release_support(next_settings, release)
            oriented_mesh = await asyncio.to_thread(apply_orientation, mesh, candidates[chosen_idx], nozzle_mm=fin_nozzle)
            sim_report = await asyncio.to_thread(
                simulate_print_geometry,
                oriented_mesh,
                candidates[chosen_idx],
                settings,
                printer_context=printer_context,
                part_filament=pf,
            )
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
            "decision_questions": [],
        }

    chosen = candidates[chosen_idx]
    stl_name = f"{stem}_oriented.stl"
    threemf_name = f"{stem}_print_ready.3mf"
    plan_name = f"{stem}_print_plan.json"
    sim_name = f"{stem}_simulation_report.json"

    stl_path = _safe_within(jdir, jdir / stl_name)
    await asyncio.to_thread(oriented_mesh.export, str(stl_path))

    if do_simulate:
        _report("Slicer CLI dry-run", "Checking sliceability with local slicer CLI...")
        def _slice(with_settings: Dict[str, Any]) -> Any:
            return asyncio.to_thread(
                simulate_with_local_slicer_cli,
                stl_path,
                jdir,
                settings=with_settings,
                printer_preset=printer_preset,
                part_filament=pf,
            )

        slicer_cli_check = await _slice(settings)
        active = settings.get("release_support")
        if active and slicer_cli_check.get("ran") and not slicer_cli_check.get("ok"):
            plain = apply_release_support(_settings_for(candidates[chosen_idx], settings["nozzle_mm"]), None)
            retry = await _slice(plain)
            if retry.get("ok"):
                reason = str(slicer_cli_check.get("reason") or "no reason given")[:160]
                release, settings, slicer_cli_check = None, plain, retry
                release_note = f"The slicer could not prepare this part with two materials ({reason}), so it prints in one."
                tuning_log.append(release_note)
        elif active and active["family"] in ("PLA", "PETG"):
            price = slicer_cli_check.get("filament_cost_per_kg") or [0, 0]
            if price[1] < price[0]:
                alt_settings = {**settings, "release_support": {**active, "base": "release"}}
                alt = await _slice(alt_settings)
                if alt.get("cost") and slicer_cli_check.get("cost"):
                    saving = slicer_cli_check["cost"] - alt["cost"]
                    hours = (alt["prediction_min"] - slicer_cli_check["prediction_min"]) / 60.0
                    body = material
                    if cheaper_base(slicer_cli_check, alt) == "release":
                        settings, slicer_cli_check, body = alt_settings, alt, active["material"]
                    tuning_log.append(
                        f"Support body in {body}. A {active['material']} body would cost ${abs(saving):.2f} "
                        f"{'less' if saving > 0 else 'more'} and take {abs(hours):.1f} h {'longer' if hours > 0 else 'less'}."
                    )
    else:
        slicer_cli_check = {"ran": False}
    sim_report["slicer_cli_check"] = slicer_cli_check
    apply_slicer_estimate(sim_report, slicer_cli_check, settings, printer_context, pf)

    plan = {
        "orientation_selected": chosen,
        "effective_visible_faces": eff_vis,
        "top_candidates": candidates[:5],
        "recommended_settings": settings,
        "tuning_log": tuning_log,
        "agent_advisor": agent_info,
        "readiness_verdict": sim_report["verdict"],
    }

    _report("Exporting configured 3MF", "Building slicer-ready .3mf archive...")
    threemf_path = _safe_within(jdir, jdir / threemf_name)
    export_meta = await asyncio.to_thread(
        export_configured_3mf,
        oriented_mesh,
        stl_path,
        threemf_path,
        settings=settings,
        plan=plan,
        printer_preset=printer_preset,
        part_filament=pf,
    )
    plan["configured_3mf"] = export_meta
    slicer_file = await asyncio.to_thread(describe_slicer_file, threemf_path, export_meta)

    await asyncio.to_thread(render_orientation_preview, oriented_mesh, chosen, settings, sim_report, preview_path)

    plan_path = _safe_within(jdir, jdir / plan_name)
    await asyncio.to_thread(plan_path.write_text, json.dumps(plan, indent=2) + "\n", encoding="utf-8")

    sim_path = _safe_within(jdir, jdir / sim_name)
    await asyncio.to_thread(sim_path.write_text, json.dumps(sim_report, indent=2) + "\n", encoding="utf-8")

    artifacts = []
    art_entries = [
        (threemf_name, "mesh"),
        (stl_name, "mesh"),
        (preview_name, "image"),
    ]
    if comparison_path.is_file():
        art_entries.append((comparison_name, "image"))
    art_entries.extend([
        (plan_name, "report"),
        (sim_name, "report"),
    ])
    for name, kind in art_entries:
        fp = jdir / name
        artifacts.append({
            "name": name,
            "relpath": name,
            "kind": kind,
            "size_bytes": fp.stat().st_size if fp.is_file() else 0,
            # Studio shows this file first, with a download button and the settings inside it.
            **({"role": "slicer_project", **slicer_file} if name == threemf_name else {}),
        })

    verdict = str(sim_report["verdict"])
    open_questions: List[str] = []
    for q in sim_report.get("decision_questions") or []:
        qs = str(q).strip()
        if qs and qs not in open_questions:
            open_questions.append(qs)
    if agent_info.get("needs_user_decision"):
        fallback_q = str((agent_info.get("overrides") or {}).get("note") or "").strip()
        for q in agent_info.get("user_questions") or [
            f"The print advisor needs your decision. {fallback_q} Reply with instructions or 'approve' to continue.".replace("  ", " ")
        ]:
            qs = str(q).strip()
            # The advisor often repeats a spool question the printer check already asks.
            if qs and qs not in open_questions and not _asks_about_same_slot(qs, open_questions):
                open_questions.append(qs)
    if (verdict == "FAIL") or (pause_on_warn and verdict == "WARN"):
        sim_q = f"Print simulation returned {verdict}. Reply 'approve' to proceed anyway or provide orientation/support notes to re-run."
        if sim_q not in open_questions:
            open_questions.append(sim_q)
    should_pause = bool(open_questions)
    summary_text = _build_summary_text(chosen, settings, sim_report, agent_info)
    if release_note:
        summary_text += f"\n[NOTE] {release_note}"
    used_release = settings.get("release_support") or {}

    outputs = {
        "oriented_model": stl_name,
        "oriented_3mf": threemf_name,
        "print_plan": plan_name,
        "simulation_report": sim_name,
        "orientation_preview": preview_name,
        "orientation_comparison": comparison_name if comparison_path.is_file() else "",
        "material": str(settings["material"]),
        "filament_name": str(settings.get("filament_name") or pf.get("filament_name") or ""),
        "filament_id": str(settings.get("filament_id") or pf.get("filament_id") or ""),
        "filament_slot": str(settings.get("filament_slot") or pf.get("filament_slot") or ""),
        "operator_filament_slot": str(pf.get("filament_slot") or "") if pf.get("operator_selected") else "",
        "nozzle_mm": str(settings["nozzle_mm"]),
        "layer_height_mm": str(settings["layer_height_mm"]),
        "walls": str(settings["walls"]),
        "infill_pct": str(settings["infill_pct"]),
        "infill_pattern": str(settings["infill_pattern"]),
        "support_type": str(settings["support_type"]),
        "extra_support_notes": str(settings.get("extra_support_notes") or ""),
        "support_interface_material": str(used_release.get("material") or ""),
        "support_base_material": str(used_release["material"] if used_release.get("base") == "release" else settings["material"]),
        "support_filament_slot": str(used_release.get("slot") or ""),
        "two_materials": "yes" if used_release else "no",
        "estimated_cost": str(sim_report.get("estimated_cost") or ""),
        "layer_step_pct": float(chosen["layer_step_pct"]),
        "sacrificial_fins": str((chosen.get("sacrificial_fins") or {}).get("count") or 0),
        "brim_type": str(settings.get("brim_type") or ("outer_only" if int(settings.get("brim_mm") or 0) > 0 else "no_brim")),
        "brim_mm": str(settings["brim_mm"]),
        "settings_in_3mf": "yes" if slicer_file["settings_embedded"] else "no",
        "configured_3mf_engine": str(export_meta.get("engine") or "embedded_project_settings"),
        "skill_used": str(agent_info.get("skill_used") or ""),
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
        "open_questions": open_questions,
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
        mesh = await asyncio.to_thread(_load_mesh_from_file, source_mesh_path)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not parse 3D mesh: {exc}") from exc

    # The project's name makes the downloaded file easy to recognise; a bare file name is the fallback.
    raw_stem = str(payload.get("session_name") or "") or source_mesh_path.stem.replace("input_", "")
    raw_stem = unicodedata.normalize("NFKD", raw_stem).encode("ascii", "ignore").decode("ascii")
    stem = re.sub(r"[^A-Za-z0-9-]+", "_", raw_stem).strip("_-")[:60].rstrip("_-") or "part"
    studio_advisor = payload.get("studio_advisor") if isinstance(payload.get("studio_advisor"), dict) else None
    reference_photos = payload.get("reference_photos") if isinstance(payload.get("reference_photos"), list) else None
    printer_context = payload.get("printer_context") if isinstance(payload.get("printer_context"), dict) else None
    part_filament: Dict[str, Any] = dict(payload.get("part_filament")) if isinstance(payload.get("part_filament"), dict) else {}
    if not part_filament.get("material"):
        part_filament["material"] = str(payload.get("material") or fields.get("material") or "PETG")
    if not part_filament.get("filament_slot") and (payload.get("filament_slot") or fields.get("filament_slot")):
        part_filament["filament_slot"] = str(payload.get("filament_slot") or fields.get("filament_slot") or "")

    now = _now_iso()
    job: Dict[str, Any] = {
        "job_id": job_id,
        "title": title,
        "status": "queued",
        "stage": "Queued",
        "created_at": now,
        "updated_at": now,
        "message": "Print prep queued — optimizing orientation & slicer settings...",
        "needs_reply": False,
        "open_questions": [],
        "outputs": {},
        "messages": [],
        "artifacts": [],
        "_source_mesh": source_mesh_path.name,
        "_stem": stem,
        "_fields": dict(fields),
        "_part_filament": part_filament,
        "_printer_context": printer_context,
        "_reference_photos": reference_photos,
        "_studio_advisor": studio_advisor,
    }
    _JOBS[job_id] = job
    _save_job(job)
    _spawn_background_task(
        _execute_job_background(
            job_id,
            mesh,
            stem=stem,
            jdir=jdir,
            fields=dict(fields),
            studio_advisor=studio_advisor,
            source_mesh_path=source_mesh_path,
            reference_photos=reference_photos,
            part_filament=part_filament,
            printer_context=printer_context,
        )
    )
    return {
        "ok": True,
        "job_id": job_id,
        "status": "queued",
        "message": job["message"],
        "needs_reply": False,
        "open_questions": [],
        "outputs": {},
        "job": _public_job(job),
    }


async def _execute_job_background(
    job_id: str,
    mesh: trimesh.Trimesh,
    *,
    stem: str,
    jdir: Path,
    fields: Dict[str, Any],
    studio_advisor: Optional[Dict[str, Any]] = None,
    source_mesh_path: Optional[Path] = None,
    reference_photos: Optional[List[Dict[str, Any]]] = None,
    part_filament: Optional[Dict[str, Any]] = None,
    printer_context: Optional[Dict[str, Any]] = None,
    override_note: str = "",
) -> None:
    job = _JOBS.get(job_id)
    if job is None:
        return
    job["status"] = "running"
    job["stage"] = "Starting"
    job["updated_at"] = _now_iso()

    def _on_progress(stage: str, msg: str) -> None:
        job["stage"] = stage
        job["message"] = msg
        job["updated_at"] = _now_iso()

    try:
        res = await _run_optimization_pipeline(
            mesh,
            stem=stem,
            jdir=jdir,
            fields=fields,
            studio_advisor=studio_advisor,
            source_mesh_path=source_mesh_path,
            reference_photos=reference_photos,
            part_filament=part_filament,
            printer_context=printer_context,
            override_note=override_note,
            progress_cb=_on_progress,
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
    except Exception as exc:
        err_txt = str(exc).strip() or type(exc).__name__
        job.update({
            "status": "failed",
            "stage": "Failed",
            "error": err_txt[:300],
            "message": f"Print prep failed: {err_txt[:240]}",
            "needs_reply": False,
            "open_questions": [],
            "updated_at": _now_iso(),
        })
    _save_job(job)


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


_NOZZLE_REPLY_RES = (
    re.compile(r"\b(0\.[2468])\s*(?:mm)?\s+nozzle\b", re.I),
    re.compile(r"\bnozzle\s+(?:to\s+|is\s+|size\s+|=\s*)?(0\.[2468])(?!\d)", re.I),
    re.compile(r"\buse\s+(?:the\s+|a\s+)?(0\.[2468])\s*mm(?=\s*(?:$|[.,;!]|and\b|with\b))", re.I),
)


def _nozzle_from_reply(msg: str) -> str:
    """Read an explicit nozzle choice; layer heights and gaps given in mm must never change it."""
    for pattern in _NOZZLE_REPLY_RES:
        match = pattern.search(msg)
        if match:
            return match.group(1)
    return ""


_ONE_MATERIAL_RE = re.compile(r"\b(?:one|single|same|1)[ -]material\b|\bno second material\b", re.I)
_SUPPORT_WORD_RE = re.compile(r"\b(?:support|supports|interface|contact layers)\b", re.I)


def _slot_named_in(msg: str, slot: Dict[str, Any]) -> bool:
    key, label = str(slot.get("slot_key") or "").strip(), str(slot.get("slot_label") or "").strip()
    return bool(key and key.lower() in msg.lower()) or bool(label and re.search(rf"\b{re.escape(label)}\b", msg, re.I))


def _support_slot_from_reply(msg: str, job: Dict[str, Any], pctx: Dict[str, Any]) -> str:
    """Slot the reply gives for the support contact layers, or empty when it means the part's own spool."""
    release, _ = plan_release_support(
        (job.get("_fields") or {}).get("support_material"), job.get("_part_filament") or {}, pctx
    )
    if release is None:
        return ""
    part_family = tray_family(job.get("_part_filament") or {})
    for tray in pctx.get("synced_filaments") or []:
        # The spool's own material says which job it is for.
        if isinstance(tray, dict) and _slot_named_in(msg, tray) and releases(tray_family(tray), part_family):
            return str(tray.get("slot_key") or "")
    if not release["loaded"] or _SUPPORT_WORD_RE.search(msg):
        for slot in pctx.get("unidentified_slots") or []:
            if isinstance(slot, dict) and _slot_named_in(msg, slot):
                return str(slot.get("slot_key") or "")
    return ""


_SLOT_LABEL_RE = re.compile(r"\b(?:[A-H][1-4]|HT\d)\b")


def _asks_about_same_slot(question: str, asked: List[str]) -> bool:
    """True when both questions are about the same spool slot (the first one each of them names)."""
    slot = _SLOT_LABEL_RE.search(question)
    return slot is not None and any(
        (m := _SLOT_LABEL_RE.search(q)) is not None and m.group() == slot.group() for q in asked
    )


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
        outputs = job.setdefault("outputs", {})
        if outputs.get("readiness_verdict") and outputs.get("readiness_verdict") != "APPROVED":
            outputs["simulated_verdict"] = outputs["readiness_verdict"]
        outputs["readiness_verdict"] = "APPROVED"
        outputs["operator_approved"] = True
        outputs["ready_to_print"] = True
        job["message"] = "Approved by operator — ready for downstream handoff."
        job["updated_at"] = _now_iso()
        _save_job(job)
        return {"ok": True, "job_id": job_id, "status": "completed", "outputs": outputs}

    # Otherwise re-run optimization asynchronously using operator notes & inline commands
    jdir = _safe_within(JOBS_DIR, JOBS_DIR / job_id)
    src_path = _safe_within(jdir, jdir / str(job.get("_source_mesh") or ""))
    mesh = await asyncio.to_thread(_load_mesh_from_file, src_path)
    reply_fields = dict(job.get("_fields") or {})
    reply_pf = dict(job.get("_part_filament") or {})
    if isinstance(payload.get("printer_context"), dict):
        job["_printer_context"] = payload["printer_context"]
    pctx = job.get("_printer_context") if isinstance(job.get("_printer_context"), dict) else None

    nozzle_reply = _nozzle_from_reply(msg)
    if nozzle_reply:
        reply_fields["nozzle_mm"] = nozzle_reply

    if _ONE_MATERIAL_RE.search(msg):
        reply_fields["support_material"] = "off"
    support_slot = _support_slot_from_reply(msg, {**job, "_fields": reply_fields}, pctx) if pctx else ""
    if support_slot:
        reply_fields["support_filament_slot"] = support_slot

    if pctx and isinstance(pctx.get("synced_filaments"), list):
        for tray in pctx["synced_filaments"]:
            if not isinstance(tray, dict):
                continue
            s_key = str(tray.get("slot_key") or "").strip()
            s_lbl = str(tray.get("slot_label") or "").strip()
            if s_key != support_slot and _slot_named_in(msg, tray):
                reply_pf.update({
                    "filament_slot": s_key,
                    "slot_label": s_lbl,
                    "material": str(tray.get("material") or reply_pf.get("material") or "PETG"),
                    "filament_name": str(tray.get("filament_name") or ""),
                    "filament_id": str(tray.get("filament_id") or ""),
                    "color_hex": str(tray.get("color_hex") or ""),
                    "operator_selected": True,
                })
                break

    job["_fields"] = reply_fields
    job["_part_filament"] = reply_pf

    reply_advisor = (
        payload.get("studio_advisor")
        if isinstance(payload.get("studio_advisor"), dict)
        else job.get("_studio_advisor")
    )
    if isinstance(payload.get("studio_advisor"), dict):
        job["_studio_advisor"] = payload["studio_advisor"]
    job.update({
        "status": "running",
        "stage": "Re-running with operator notes",
        "message": "Re-running orientation & simulation with operator notes...",
        "needs_reply": False,
        "open_questions": [],
        "updated_at": _now_iso(),
    })
    _save_job(job)
    _spawn_background_task(
        _execute_job_background(
            job_id,
            mesh,
            stem=str(job.get("_stem") or "part"),
            jdir=jdir,
            fields=reply_fields,
            studio_advisor=reply_advisor,
            source_mesh_path=src_path,
            reference_photos=job.get("_reference_photos"),
            part_filament=reply_pf,
            printer_context=pctx,
            override_note=msg,
        )
    )
    return {"ok": True, "job_id": job_id, "status": "running", "outputs": job["outputs"]}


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


_load_saved_jobs()


if __name__ == "__main__":
    import uvicorn

    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8565"))
    uvicorn.run(app, host=host, port=port, log_level="info")
