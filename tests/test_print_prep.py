# SPDX-License-Identifier: AGPL-3.0-or-later
"""Unit and HTTP contract tests for OrbitScan Print Prep, Orientation & Simulation."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import sys
import zipfile
from pathlib import Path

import pytest
import trimesh
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import agent_advisor  # noqa: E402
import orientation_engine  # noqa: E402
import print_simulator  # noqa: E402
import server  # noqa: E402
import slicer_advisor  # noqa: E402


def _mesh_to_b64_stl(mesh: trimesh.Trimesh) -> str:
    buf = io.BytesIO()
    mesh.export(buf, file_type="stl")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def test_tall_part_wobble_detection_and_stabilization() -> None:
    # Very tall thin column standing upright (10x10x160 mm)
    tall = trimesh.creation.box(extents=(10.0, 10.0, 160.0))
    tall.apply_translation([0.0, 0.0, 80.0])
    _, cands = orientation_engine.solve_orientations(
        tall,
        printer_preset="Bambu Lab H2D / H2C (325x320)",
        visible_faces="none_functional",
        quality_goal="structural",
    )
    # Optimal orientation lays it flat so height << base width
    assert cands[0]["extents_mm"][2] <= 12.0
    assert cands[0]["wobble_risk"] == "low"

    # Upright orientation itself must be flagged high wobble risk and tuned with brim + tree_strong
    upright = next(c for c in cands if c["label"] == "upright_+Z")
    assert upright["wobble_risk"] == "high"
    settings = slicer_advisor.recommend_slicer_settings(upright, material="PETG", quality_goal="structural")
    assert settings["brim_mm"] >= 8
    assert settings["support_type"] == "tree_strong"
    assert settings["tall_part_accel_cap_mm_s2"] <= 2000


def test_cosmetic_face_support_avoidance_on_l_bracket() -> None:
    # L-shaped bezel with a visible flat top/front face
    base = trimesh.creation.box(extents=(60.0, 40.0, 8.0))
    lip = trimesh.creation.box(extents=(60.0, 8.0, 28.0))
    lip.apply_translation([0.0, -16.0, 14.0])
    part = trimesh.util.concatenate([base, lip])

    vis_mode, cands = orientation_engine.solve_orientations(
        part,
        printer_preset="Bambu Lab H2D / H2C (325x320)",
        visible_faces="auto",
        install_notes="top bezel and front logo visible when installed",
        quality_goal="max_quality",
    )
    assert vis_mode == "top_and_front"
    best = cands[0]
    assert best["cosmetic_support_pct"] <= 1.0


def test_simulation_flags_oversized_and_tunes_thin_walls() -> None:
    huge = trimesh.creation.box(extents=(400.0, 400.0, 20.0))
    _, cands = orientation_engine.solve_orientations(huge, printer_preset="Bambu Lab A1 Mini (180x180)")
    assert cands[0]["fits_bed"] is False
    oriented = orientation_engine.apply_orientation(huge, cands[0])
    settings = slicer_advisor.recommend_slicer_settings(cands[0], material="PLA")
    sim = print_simulator.simulate_print_geometry(oriented, cands[0], settings)
    assert sim["verdict"] == "FAIL"
    assert any(c["id"] == "bed_fit" and c["status"] == "FAIL" for c in sim["checks"])

    # Thin-wall tune increments walls
    fake_sim = {"checks": [{"id": "thin_walls", "status": "WARN"}]}
    _, tuned, actions = slicer_advisor.tune_settings_from_simulation(
        {"walls": 3, "brim_mm": 0, "support_type": "none", "tall_part_accel_cap_mm_s2": 5000, "outer_wall_speed_mm_s": 90},
        fake_sim,
        cands,
        0,
    )
    assert tuned["walls"] == 4
    assert actions


def test_ai_advisor_clamps_out_of_range_values() -> None:
    clamped = agent_advisor.validate_and_clamp_advisor_json(
        {
            "visible_faces": "invalid_mode",
            "candidate_index": 999,
            "walls": 40,
            "infill_pct": -5,
            "brim_mm": 50,
            "infill_pattern": "honeycomb_shell_injection",
            "support_type": "tree_strong",
            "layer_height_mm": "0.16",
            "note": "keep supports hidden",
        },
        num_candidates=4,
    )
    assert "visible_faces" not in clamped
    assert "candidate_index" not in clamped
    assert clamped["walls"] == 6
    assert clamped["infill_pct"] == 15
    assert clamped["brim_mm"] == 10
    assert "infill_pattern" not in clamped
    assert clamped["support_type"] == "tree_strong"
    assert clamped["layer_height_mm"] == "0.16"


def _wait_for_job(client: TestClient, job_id: str, timeout_s: float = 15.0) -> dict:
    import time

    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        r = client.get(f"/jobs/{job_id}")
        assert r.status_code == 200, r.text
        data = r.json()
        if data.get("status") not in ("queued", "running"):
            return data
        time.sleep(0.05)
    raise AssertionError(f"Job {job_id} did not settle within {timeout_s}s")


def test_extension_http_contract_3mf_metadata_pause_and_security(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(server, "JOBS_DIR", tmp_path)
    with TestClient(server.app) as client:
        mf = client.get("/manifest.json")
        assert mf.status_code == 200
        assert mf.json()["id"] == "print-prep"
        assert mf.json()["supports_reply"] is True

        st = client.get("/status")
        assert st.status_code == 200 and st.json()["ok"] is True

        # Normal part -> queued immediately -> poll to PASS + valid 3MF with embedded metadata + preview PNG
        box = trimesh.creation.box(extents=(60.0, 40.0, 20.0))
        r_ok = client.post(
            "/run",
            json={
                "session_name": "Mount Cover",
                "stl_filename": "mount_cover.stl",
                "stl_base64": _mesh_to_b64_stl(box),
                "fields": {
                    "printer_preset": "Bambu Lab H2D / H2C (325x320)",
                    "material": "PETG",
                    "quality_goal": "max_quality",
                    "simulate_print": True,
                },
            },
        )
        assert r_ok.status_code == 200, r_ok.text
        queued = r_ok.json()
        assert queued["status"] == "queued"
        job_id = queued["job_id"]
        d_ok = _wait_for_job(client, job_id)
        assert d_ok["status"] == "completed"
        assert d_ok["outputs"]["readiness_verdict"] == "PASS"
        assert d_ok["outputs"]["ready_to_print"] is True

        # Download oriented 3MF and verify embedded Metadata/orbitscan_print_prep.json
        r_3mf = client.get(f"/jobs/{job_id}/artifacts/{d_ok['outputs']['oriented_3mf']}")
        assert r_3mf.status_code == 200
        assert r_3mf.headers["x-content-type-options"] == "nosniff"
        with zipfile.ZipFile(io.BytesIO(r_3mf.content), "r") as zf:
            assert "Metadata/orbitscan_print_prep.json" in zf.namelist()
            meta = json.loads(zf.read("Metadata/orbitscan_print_prep.json"))
            assert meta["readiness_verdict"] == "PASS"

        # Preview PNG exists and is valid PNG header
        r_png = client.get(f"/jobs/{job_id}/artifacts/Mount_Cover_orientation_preview.png")
        assert r_png.status_code == 200 and r_png.content.startswith(b"\x89PNG")

        # Path traversal & symlink rejected
        assert client.get(f"/jobs/{job_id}/artifacts/..%2F..%2Fetc%2Fpasswd").status_code in (400, 404)
        evil_target = tmp_path / "outside.txt"
        evil_target.write_text("secret", encoding="utf-8")
        (tmp_path / job_id / "evil.txt").symlink_to(evil_target)
        assert client.get(f"/jobs/{job_id}/artifacts/evil.txt").status_code == 400

        # Oversized part -> waiting_input gate -> reply "approve" -> completed
        huge = trimesh.creation.box(extents=(500.0, 500.0, 500.0))
        r_fail = client.post(
            "/run",
            json={
                "session_name": "Too Big",
                "stl_base64": _mesh_to_b64_stl(huge),
                "fields": {"printer_preset": "Bambu Lab A1 Mini (180x180)", "simulate_print": True},
            },
        )
        assert r_fail.status_code == 200
        assert r_fail.json()["status"] == "queued"
        fail_job_id = r_fail.json()["job_id"]
        d_fail = _wait_for_job(client, fail_job_id)
        assert d_fail["status"] == "waiting_input"
        assert d_fail["needs_reply"] is True
        assert d_fail["outputs"]["ready_to_print"] is False

        r_rep = client.post(f"/jobs/{fail_job_id}/reply", json={"decision": "approve"})
        assert r_rep.status_code == 200
        assert r_rep.json()["status"] == "completed"
        assert r_rep.json()["outputs"]["ready_to_print"] is True
        assert r_rep.json()["outputs"]["readiness_verdict"] == "APPROVED"
        assert r_rep.json()["outputs"]["operator_approved"] is True
        assert r_rep.json()["outputs"]["simulated_verdict"] == "FAIL"


def test_studio_advisor_proxy_ssrf_and_clamping(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio

    import httpx

    # Reject non-loopback or wrong-path endpoints strictly
    with pytest.raises(ValueError):
        agent_advisor._validate_studio_advisor_endpoint(
            "https://evil.example.com/api/extensions/internal/agent-advise"
        )
    with pytest.raises(ValueError):
        agent_advisor._validate_studio_advisor_endpoint(
            "http://127.0.0.1:8443/api/other"
        )
    assert agent_advisor._validate_studio_advisor_endpoint(
        "https://127.0.0.1:8443/api/extensions/internal/agent-advise"
    )

    box = trimesh.creation.box(extents=(40.0, 30.0, 15.0))
    _, cands = orientation_engine.solve_orientations(box)
    settings = slicer_advisor.recommend_slicer_settings(cands[0], material="PETG")

    # deterministic_only skips proxy completely
    det = asyncio.run(
        agent_advisor.consult_workflow_agent(
            candidates=cands,
            current_settings=settings,
            agent_mode="deterministic_only",
            studio_advisor={
                "endpoint": "http://127.0.0.1:8443/api/extensions/internal/agent-advise",
                "token": "tok_123",
            },
        )
    )
    assert det["used"] is False
    assert det["via"] == "none"

    captured: dict = {}

    class _FakeAsyncClient:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, headers=None, json=None):
            captured["url"] = url
            captured["headers"] = headers or {}
            captured["json"] = json or {}
            return httpx.Response(
                200,
                request=httpx.Request("POST", url),
                json={
                    "ok": True,
                    "used": True,
                    "provider": "google_gemini",
                    "model": "gemini-2.5-flash",
                    "text": '{"walls": 99, "brim_mm": 5, "support_type": "tree_slim", "note": "protect front"}',
                },
            )

    monkeypatch.setattr(httpx, "AsyncClient", _FakeAsyncClient)
    prox = asyncio.run(
        agent_advisor.consult_workflow_agent(
            candidates=cands,
            current_settings=settings,
            agent_mode="inherit_studio",
            studio_advisor={
                "endpoint": "http://127.0.0.1:8443/api/extensions/internal/agent-advise",
                "token": "tok_secret_xyz",
            },
        )
    )
    assert captured["headers"].get("X-OrbitScan-Advisor-Token") == "tok_secret_xyz"
    assert prox["used"] is True
    assert prox["via"] == "studio_proxy"
    assert prox["provider"] == "google_gemini"
    assert prox["overrides"]["walls"] == 6  # clamped from 99
    assert prox["overrides"]["brim_mm"] == 5
    assert prox["overrides"]["support_type"] == "tree_slim"


def test_legacy_use_agent_flag_still_accepted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(server, "JOBS_DIR", tmp_path)
    called: list[str] = []

    async def _fake_consult(**kwargs):
        called.append(str(kwargs.get("agent_mode")))
        return {"used": False, "via": "studio_proxy", "reason": "stub", "overrides": {}}

    monkeypatch.setattr(server, "consult_workflow_agent", _fake_consult)
    with TestClient(server.app) as client:
        box = trimesh.creation.box(extents=(30.0, 20.0, 10.0))
        resp = client.post(
            "/run",
            json={
                "stl_base64": _mesh_to_b64_stl(box),
                "fields": {"use_agent": True, "simulate_print": False},
            },
        )
        assert resp.status_code == 200
        assert resp.json()["status"] == "queued"
        _wait_for_job(client, resp.json()["job_id"])
    assert called == ["inherit_studio"]


def test_skill_loaded_and_workspace_files_sent_to_advisor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio

    import httpx

    skill = agent_advisor.load_print_prep_skill()
    assert "nozzle_locked" in skill and "orientation_comparison.png" in skill and "needs_user_decision" in skill

    stl_path = tmp_path / "part.stl"
    box = trimesh.creation.box(extents=(140.0, 60.0, 40.0))
    box.export(stl_path)
    png_path = tmp_path / "preview.png"
    png_path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 32)

    _, cands = orientation_engine.solve_orientations(box)
    settings = slicer_advisor.recommend_slicer_settings(cands[0], material="PETG", nozzle_mm="auto", quality_goal="structural")
    assert settings["nozzle_mm"] == 0.6

    captured: dict = {}

    class _FakeAsyncClient:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, headers=None, json=None):
            del headers
            captured["url"] = url
            captured["json"] = json or {}
            return httpx.Response(
                200,
                request=httpx.Request("POST", url),
                json={
                    "ok": True,
                    "used": True,
                    "provider": "claude_code",
                    "model": "sonnet",
                    "text": (
                        '{"nozzle_mm":0.6,"rotation_deg":[0,0,45],"support_threshold_deg":34,'
                        '"support_top_z_mm":0.26,"support_interface_layers":3,'
                        '"outer_wall_speed_mm_s":70,"tall_part_accel_cap_mm_s2":2500,'
                        '"walls":5,"infill_pct":30,"infill_pattern":"cubic","brim_mm":6,'
                        '"support_type":"tree_slim","note":"0.6mm saves ~40% time with strong XY walls"}'
                    ),
                },
            )

    monkeypatch.setattr(httpx, "AsyncClient", _FakeAsyncClient)
    prox = asyncio.run(
        agent_advisor.consult_workflow_agent(
            candidates=cands,
            current_settings=settings,
            material="PETG",
            agent_mode="inherit_studio",
            studio_advisor={
                "endpoint": "http://127.0.0.1:8443/api/extensions/internal/agent-advise",
                "token": "tok_ws_123",
            },
            source_mesh_path=stl_path,
            preview_image_path=png_path,
            part_filament={"material": "PETG", "filament_name": "Bambu PETG HF", "filament_id": "GFG02", "color_hex": "#00AE42"},
            pre_simulation={"verdict": "PASS", "effective_height_to_base": 0.67},
        )
    )
    ws_names = [f["name"] for f in captured["json"].get("workspace_files") or []]
    assert set(ws_names) >= {"SKILL.md", "input_part.stl", "orientation_candidates.json", "part_context.json", "orientation_preview.png"}
    assert len(captured["json"].get("images") or []) == 1
    assert "nozzle_locked" in captured["json"]["system_prompt"]
    assert prox["skill_used"] == "fdm-print-prep"
    assert prox["overrides"]["nozzle_mm"] == 0.6
    assert prox["overrides"]["rotation_deg"] == [0.0, 0.0, 45.0]
    assert prox["overrides"]["support_top_z_mm"] == 0.26
    assert prox["overrides"]["support_threshold_deg"] == 34
    assert prox["overrides"]["outer_wall_speed_mm_s"] == 70


def test_configured_3mf_embeds_full_bambu_settings_from_part_filament(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(server, "JOBS_DIR", tmp_path)
    server._JOBS.clear()
    with TestClient(server.app) as client:
        box = trimesh.creation.box(extents=(80.0, 45.0, 25.0))
        resp = client.post(
            "/run",
            json={
                "stl_filename": "bracket.stl",
                "stl_base64": _mesh_to_b64_stl(box),
                "part_filament": {
                    "material": "PETG",
                    "filament_name": "Bambu PETG HF",
                    "filament_id": "GFG02",
                    "filament_slot": "ams:0:1",
                    "color_hex": "#00AE42",
                    "bed_temp": 75,
                    "nozzle_temp_min": 240,
                    "nozzle_temp_max": 250,
                },
                "fields": {
                    "printer_preset": "Bambu Lab H2D / H2C (325x320)",
                    "quality_goal": "structural",
                    "nozzle_mm": "0.6",
                    "agent_mode": "deterministic_only",
                },
            },
        )
        assert resp.status_code == 200, resp.text
        assert resp.json()["status"] == "queued"
        job_id = resp.json()["job_id"]
        job_done = _wait_for_job(client, job_id)
        out = job_done["outputs"]
        assert out["filament_name"] == "Bambu PETG HF"
        assert out["filament_id"] == "GFG02"
        assert out["nozzle_mm"] == "0.6"

        threemf_path = tmp_path / job_id / out["oriented_3mf"]
        assert threemf_path.is_file()
        with zipfile.ZipFile(threemf_path, "r") as zf:
            names = set(zf.namelist())
            assert "Metadata/project_settings.config" in names
            assert "Metadata/orbitscan_print_prep.json" in names
            ps = json.loads(zf.read("Metadata/project_settings.config"))
            assert ps["nozzle_diameter"] == ["0.6", "0.6"]
            assert ps["filament_type"] == ["PETG"]
            assert ps["filament_settings_id"] == ["Bambu PETG HF"]
            assert ps["filament_colour"] == ["#00AE42"]
            assert ps["nozzle_temperature"] == ["245"]
            assert ps["textured_plate_temp"] == ["75"]
            assert ps["wall_loops"] == "5"
            assert ps["sparse_infill_pattern"] == "cubic"
            assert ps["enable_support"] in ("0", "1")
            assert ps["brim_type"] in ("no_brim", "outer_only")


def test_run_returns_immediately_and_endpoints_stay_responsive_during_slow_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio
    import time

    monkeypatch.setattr(server, "JOBS_DIR", tmp_path)
    server._JOBS.clear()

    async def _slow_pipeline(*_args, **_kwargs):
        await asyncio.sleep(0.5)
        return {
            "status": "completed",
            "needs_reply": False,
            "open_questions": [],
            "outputs": {"readiness_verdict": "PASS", "ready_to_print": True},
            "plan": {},
            "simulation": {"verdict": "PASS"},
            "artifacts": [],
            "summary_text": "Done slow test",
        }

    monkeypatch.setattr(server, "_run_optimization_pipeline", _slow_pipeline)
    with TestClient(server.app) as client:
        box = trimesh.creation.box(extents=(30.0, 20.0, 10.0))
        t0 = time.monotonic()
        resp = client.post(
            "/run",
            json={"stl_base64": _mesh_to_b64_stl(box), "fields": {"simulate_print": True}},
        )
        post_elapsed = time.monotonic() - t0
        assert resp.status_code == 200
        assert resp.json()["status"] == "queued"
        assert post_elapsed < 0.4

        t1 = time.monotonic()
        r_mf = client.get("/manifest.json")
        r_jobs = client.get("/jobs")
        poll_elapsed = time.monotonic() - t1
        assert r_mf.status_code == 200
        assert r_jobs.status_code == 200
        assert poll_elapsed < 0.4

        done = _wait_for_job(client, resp.json()["job_id"])
        assert done["status"] == "completed"


def test_simulate_with_local_slicer_cli_loads_full_profiles_and_textured_pei_for_petg(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess

    import bambu_3mf_exporter

    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.delenv("ORBITSCAN_SKIP_SLICER_LAUNCH", raising=False)

    seen: dict = {}

    def _fake_prepare(tdir: Path, *, settings, printer_preset, part_filament=None):
        del printer_preset
        mp = tdir / "machine.json"
        pp = tdir / "process.json"
        fp = tdir / "filament.json"
        bed = "Textured PEI Plate" if str(settings.get("material", "PETG")).upper() not in ("PLA", "PVA") else "Cool Plate"
        mp.write_text(json.dumps({"curr_bed_type": bed}), encoding="utf-8")
        pp.write_text(json.dumps({}), encoding="utf-8")
        fp.write_text(json.dumps({}), encoding="utf-8")
        seen["bed_type"] = bed
        seen["material"] = settings.get("material")
        seen["part_filament"] = part_filament
        return {
            "slicer_name": "Bambu Studio",
            "slicer_bin": Path("/Applications/BambuStudio.app/Contents/MacOS/BambuStudio"),
            "machine_json": mp,
            "process_json": pp,
            "filament_arg": str(fp),
            "filament_cost_per_kg": [20.0],
            "machine_preset": "m.json",
            "process_preset": "p.json",
            "filament_preset": "f.json",
        }

    def _fake_subproc_run(cmd, **_kwargs):
        seen["cmd"] = list(cmd)
        out_idx = cmd.index("--outputdir") + 1
        out_file = Path(cmd[out_idx]) / "dryrun.gcode.3mf"
        out_file.write_bytes(b"fake3mf")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(bambu_3mf_exporter, "prepare_bambu_cli_profiles", _fake_prepare)
    monkeypatch.setattr(bambu_3mf_exporter, "_ensure_bambu_headless_prefs_macos", lambda: None)
    monkeypatch.setattr(print_simulator.subprocess, "run", _fake_subproc_run)

    stl = tmp_path / "part.stl"
    trimesh.creation.box(extents=(20.0, 20.0, 10.0)).export(str(stl))
    res = print_simulator.simulate_with_local_slicer_cli(
        stl,
        tmp_path,
        settings={"material": "PETG", "nozzle_mm": 0.4, "layer_height_mm": "0.20"},
        printer_preset="Bambu Lab H2D / H2C (325x320)",
    )
    assert res["ran"] is True and res["ok"] is True
    assert "--load-settings" in seen["cmd"]
    assert "--load-filaments" in seen["cmd"]
    assert "--slice" in seen["cmd"] and "0" in seen["cmd"]
    assert seen["bed_type"] == "Textured PEI Plate"


def test_thin_cosmetic_shell_support_waste_warns_instead_of_fail(monkeypatch: pytest.MonkeyPatch) -> None:
    box = trimesh.creation.box(extents=(120.0, 80.0, 6.0))
    box.apply_translation([0.0, 0.0, 12.0])
    ori = {
        "label": "upright_+Z",
        "extents_mm": [120.0, 80.0, 24.0],
        "fits_bed": True,
        "height_to_base_ratio": 0.3,
        "overhang_45_pct": 35.0,
        "overhang_60_pct": 12.0,
        "bed_contact_mm2": 4500.0,
        "floating_islands": 0,
        "cosmetic_support_pct": 0.5,
        "wobble_risk": "low",
        "support_volume_cm3": 65.0,
        "part_volume_cm3": 30.0,
        "support_waste_pct": 65.0,
    }
    settings = slicer_advisor.recommend_slicer_settings(ori, material="PETG", quality_goal="max_quality")
    sim_thin = print_simulator.simulate_print_geometry(box, ori, settings)
    sw_thin = next(c for c in sim_thin["checks"] if c["id"] == "support_waste")
    assert sw_thin["status"] == "WARN"
    assert sim_thin["verdict"] != "FAIL"

    # Heavy block with >45% support waste still FAILs
    heavy_ori = {**ori, "support_volume_cm3": 260.0, "part_volume_cm3": 140.0}
    heavy_box = trimesh.creation.box(extents=(120.0, 80.0, 24.0))
    heavy_box.apply_translation([0.0, 0.0, 18.0])
    sim_heavy = print_simulator.simulate_print_geometry(heavy_box, heavy_ori, settings)
    sw_heavy = next(c for c in sim_heavy["checks"] if c["id"] == "support_waste")
    assert sw_heavy["status"] == "FAIL"
    assert sim_heavy["verdict"] == "FAIL"


def test_flatten_bbl_profile_resolves_include_and_seeds_multi_extruder_nozzles(tmp_path: Path) -> None:
    import bambu_3mf_exporter

    mach_dir = tmp_path / "machine"
    mach_dir.mkdir()
    (mach_dir / "common.json").write_text(
        json.dumps({"name": "common", "gcode_flavor": "marlin"}),
        encoding="utf-8",
    )
    (mach_dir / "start_tpl.json").write_text(
        json.dumps({"name": "start_tpl", "machine_start_gcode": ";===== machine: H2C =====\nG28\n"}),
        encoding="utf-8",
    )
    (mach_dir / "end_tpl.json").write_text(
        json.dumps({"name": "end_tpl", "machine_end_gcode": "M400\n"}),
        encoding="utf-8",
    )
    leaf = mach_dir / "h2c_leaf.json"
    leaf.write_text(
        json.dumps({
            "name": "Bambu Lab H2C 0.4 nozzle",
            "inherits": "common",
            "include": ["start_tpl", "end_tpl"],
            "extruder_max_nozzle_count": ["1", "6"],
            "nozzle_diameter": ["0.4", "0.4"],
            "default_nozzle_volume_type": ["Standard", "Standard"],
        }),
        encoding="utf-8",
    )
    bambu_3mf_exporter._index_dir_profiles.cache_clear()
    flat = bambu_3mf_exporter._flatten_bbl_profile(leaf, mach_dir)
    assert "inherits" not in flat
    assert "include" not in flat
    assert flat["gcode_flavor"] == "marlin"
    assert "machine: H2C" in flat["machine_start_gcode"]
    assert flat["machine_end_gcode"] == "M400\n"

    # H2C -> 1 + 6 = 7 nozzle slots
    bambu_3mf_exporter._seed_multi_extruder_nozzles(flat)
    assert flat["extruder_nozzle_count"] == ["1", "6"]
    assert flat["extruder_nozzle_slot"] == ["0", "1", "2", "3", "4", "5", "6"]
    assert flat["extruder_nozzle_diameter"] == ["0.4"] * 7
    assert flat["extruder_nozzle_volume_type"] == ["Standard"] * 7
    assert flat["extruder_nozzle_stats"] == ["Standard#1", "Standard#6"]
    assert flat["extruder_nozzle_stats_new"] == ["Standard#1", "Standard#6"]

    # H2D -> 1 + 1 = 2 nozzle slots
    h2d = {
        "extruder_max_nozzle_count": ["1", "1"],
        "nozzle_diameter": ["0.4", "0.4"],
        "default_nozzle_volume_type": ["Standard", "Standard"],
    }
    bambu_3mf_exporter._seed_multi_extruder_nozzles(h2d)
    assert h2d["extruder_nozzle_count"] == ["1", "1"]
    assert h2d["extruder_nozzle_slot"] == ["0", "1"]
    assert h2d["extruder_nozzle_diameter"] == ["0.4", "0.4"]
    assert h2d["extruder_nozzle_stats"] == ["Standard#1", "Standard#1"]

    # Single-extruder X1C untouched
    x1c = {"extruder_max_nozzle_count": ["1"], "nozzle_diameter": ["0.4"]}
    bambu_3mf_exporter._seed_multi_extruder_nozzles(x1c)
    assert "extruder_nozzle_count" not in x1c
    assert "extruder_nozzle_slot" not in x1c

    # Portable project_settings includes multi-nozzle arrays for H2C/H2D
    ps_h2c = bambu_3mf_exporter.build_bambu_project_settings(
        {"material": "PETG", "nozzle_mm": 0.4}, printer_preset="Bambu Lab H2C"
    )
    assert ps_h2c["extruder_nozzle_count"] == ["1", "6"]
    assert len(ps_h2c["extruder_nozzle_slot"]) == 7
    ps_h2d = bambu_3mf_exporter.build_bambu_project_settings(
        {"material": "PETG", "nozzle_mm": 0.4}, printer_preset="Bambu Lab H2D"
    )
    assert ps_h2d["extruder_nozzle_count"] == ["1", "1"]
    assert len(ps_h2d["extruder_nozzle_slot"]) == 2


def test_locked_nozzle_never_overridden_and_comparison_staged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import agent_advisor

    box = trimesh.creation.box(extents=(80.0, 60.0, 12.0))
    seen_req: dict = {}

    async def _fake_consult(**kwargs):
        seen_req["nozzle_locked"] = kwargs["nozzle_locked"]
        seen_req["has_comparison"] = kwargs["comparison_image_path"] is not None and kwargs["comparison_image_path"].is_file()
        seen_req["cand_sim_count"] = len(kwargs["candidate_simulations"] or [])
        clamped = agent_advisor.validate_and_clamp_advisor_json(
            {"nozzle_mm": 0.4, "walls": 5, "brim_type": "outer_and_inner", "brim_mm": 6},
            num_candidates=len(kwargs["candidates"]),
            nozzle_locked=kwargs["nozzle_locked"],
        )
        assert "nozzle_mm" not in clamped
        assert clamped["_ignored_locked_nozzle"] == 0.4
        clamped.pop("_ignored_locked_nozzle", None)
        return {
            "used": True,
            "via": "studio_proxy",
            "skill_used": "fdm-print-prep",
            "provider": "mock",
            "overrides": clamped,
            "needs_user_decision": False,
            "user_questions": [],
        }

    monkeypatch.setattr(server, "consult_workflow_agent", _fake_consult)
    res = asyncio.run(
        server._run_optimization_pipeline(
            box,
            stem="cover",
            jdir=tmp_path,
            fields={"nozzle_mm": "0.6", "agent_mode": "inherit_studio", "simulate_print": True},
        )
    )
    assert seen_req["nozzle_locked"] is True
    assert seen_req["has_comparison"] is True
    assert seen_req["cand_sim_count"] == 4
    assert res["outputs"]["nozzle_mm"] == "0.6"
    assert res["outputs"]["walls"] == "5"
    assert res["outputs"]["brim_type"] == "outer_and_inner"
    assert any(a["name"].endswith("_orientation_comparison.png") for a in res["artifacts"])

    # Auto nozzle mode permits AI selection
    clamped_auto = agent_advisor.validate_and_clamp_advisor_json(
        {"nozzle_mm": 0.6}, num_candidates=4, nozzle_locked=False
    )
    assert clamped_auto["nozzle_mm"] == 0.6


def test_thin_rim_outer_and_inner_brim_and_diff_settings_stamp(tmp_path: Path) -> None:
    import zipfile

    import bambu_3mf_exporter

    ori = {
        "label": "upright_+Z",
        "extents_mm": [180.0, 120.0, 30.0],
        "fits_bed": True,
        "height_to_base_ratio": 0.25,
        "overhang_45_pct": 12.0,
        "overhang_60_pct": 4.0,
        "bed_contact_mm2": 1800.0,
        "hull_area_mm2": 18000.0,  # 10% rim fill -> hollow cover!
        "floating_islands": 0,
        "cosmetic_support_pct": 0.2,
        "wobble_risk": "low",
        "support_volume_cm3": 20.0,
        "part_volume_cm3": 35.0,
        "support_waste_pct": 20.0,
    }
    settings = slicer_advisor.recommend_slicer_settings(ori, material="PETG", quality_goal="balanced", nozzle_mm="0.6")
    assert settings["brim_type"] == "outer_and_inner"
    assert settings["brim_mm"] >= 5

    box = trimesh.creation.box(extents=(30.0, 20.0, 10.0))
    raw_3mf = tmp_path / "raw.3mf"
    dst_3mf = tmp_path / "dst.3mf"
    box.export(str(raw_3mf))
    ps = bambu_3mf_exporter.build_bambu_project_settings(settings, printer_preset="Bambu Lab H2C")
    assert ps["brim_type"] == "outer_and_inner"
    bambu_3mf_exporter._inject_metadata_into_3mf(
        raw_3mf,
        dst_3mf,
        print_prep_meta={"test": True},
        fallback_project_settings=ps,
        process_diff_keys=["enable_support", "wall_loops", "brim_type", "brim_width"],
        machine_diff_keys=["curr_bed_type"],
    )
    with zipfile.ZipFile(dst_3mf, "r") as zf:
        got = json.loads(zf.read("Metadata/project_settings.config").decode("utf-8"))
    proc_diffs = got["different_settings_to_system"][0].split(";")
    assert "enable_support" in proc_diffs and "brim_type" in proc_diffs and "wall_loops" in proc_diffs


def test_printer_context_missing_slot_nozzle_mismatch_ai_escalation_and_reply(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(server, "JOBS_DIR", tmp_path)
    server._JOBS.clear()
    box = trimesh.creation.box(extents=(40.0, 30.0, 10.0))
    printer_ctx = {
        "has_connection": True,
        "printer_name": "H2C",
        "protocol": "bambu_lan",
        "synced_filaments": [
            {"slot_key": "ams:128:0", "slot_label": "HT1", "material": "PETG", "filament_name": "PETG Basic", "color_name": "Black", "remain_pct": 85},
        ],
        "synced_nozzles": [
            {"id": "0", "extruder_id": 0, "diameter_mm": 0.4, "nozzle_type": "hardened_steel", "installed": True},
        ],
    }

    with TestClient(server.app) as client:
        r = client.post(
            "/run",
            json={
                "stl_base64": _mesh_to_b64_stl(box),
                "part_filament": {"material": "PETG", "filament_slot": "ams:0:3"},
                "printer_context": printer_ctx,
                "fields": {"nozzle_mm": "0.6", "agent_mode": "deterministic_only", "simulate_print": True},
            },
        )
        assert r.status_code == 200
        job_id = r.json()["job_id"]
        done = _wait_for_job(client, job_id)
        assert done["status"] == "waiting_input"
        assert done["needs_reply"] is True
        qs_joined = " ".join(done["open_questions"])
        assert "ams:0:3" in qs_joined and "HT1" in qs_joined
        assert "0.6 mm nozzle" in qs_joined and "0.4 mm" in qs_joined

        # Reply with inline nozzle + slot fix -> completes cleanly
        r_rep = client.post(f"/jobs/{job_id}/reply", json={"message": "use 0.4mm and HT1"})
        assert r_rep.status_code == 200
        after = _wait_for_job(client, job_id)
        assert after["status"] == "completed", after
        assert after["outputs"]["nozzle_mm"] == "0.4"
        assert after["outputs"]["filament_slot"] == "ams:128:0"

    # AI-raised needs_user_decision pauses cleanly
    async def _fake_ask(**_kw):
        return {
            "used": True,
            "via": "studio_proxy",
            "skill_used": "fdm-print-prep",
            "provider": "mock",
            "overrides": {"needs_user_decision": True, "user_questions": ["Confirm internal support removal access."]},
            "needs_user_decision": True,
            "user_questions": ["Confirm internal support removal access."],
        }

    monkeypatch.setattr(server, "consult_workflow_agent", _fake_ask)
    res_ai = asyncio.run(
        server._run_optimization_pipeline(
            box,
            stem="ai_q",
            jdir=tmp_path / "ai_q",
            fields={"nozzle_mm": "0.4", "agent_mode": "inherit_studio"},
        )
    )
    assert res_ai["status"] == "waiting_input"
    assert res_ai["needs_reply"] is True
    assert "Confirm internal support removal access." in res_ai["open_questions"]


def test_extract_json_object_balanced_braces_and_pick_06_process(tmp_path: Path) -> None:
    import agent_advisor
    import bambu_3mf_exporter

    prose = 'Here is my analysis {not json} followed by:\n```json\n{"walls": 5, "brim_type": "outer_and_inner", "note": "Keep {flat} base"}\n```\nDone.'
    parsed = agent_advisor._extract_json_object(prose)
    assert parsed["walls"] == 5 and parsed["brim_type"] == "outer_and_inner" and "{flat}" in parsed["note"]

    bbl = tmp_path / "BBL"
    (bbl / "process").mkdir(parents=True)
    (bbl / "filament").mkdir(parents=True)
    (bbl / "process" / "0.20mm Standard @BBL H2C.json").write_text("{}", encoding="utf-8")
    (bbl / "process" / "0.24mm Balanced Quality @BBL H2C 0.6 nozzle.json").write_text("{}", encoding="utf-8")
    (bbl / "filament" / "Bambu PETG Basic @BBL H2C 0.4 nozzle.json").write_text("{}", encoding="utf-8")
    (bbl / "filament" / "Bambu PETG Basic @BBL H2C.json").write_text("{}", encoding="utf-8")

    proc_06 = bambu_3mf_exporter._pick_process_profile(bbl, ("H2C",), "0.24", "0.6")
    assert proc_06 is not None and proc_06.name == "0.24mm Balanced Quality @BBL H2C 0.6 nozzle.json"
    fil_06 = bambu_3mf_exporter._pick_filament_profile(bbl, ("H2C",), "PETG", {"filament_name": "PETG Basic"}, nozzle_s="0.6")
    assert fil_06 is not None and fil_06.name == "Bambu PETG Basic @BBL H2C.json"


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ("use 0.4mm", "0.4"),
        ("use 0.4mm and HT1", "0.4"),
        ("switch to the 0.6 mm nozzle", "0.6"),
        ("nozzle 0.8", "0.8"),
        ("use 0.2mm layers", ""),
        ("use 0.2 mm layer height please", ""),
        ("leave a 0.4 mm gap under supports", ""),
        ("more brim", ""),
    ],
)
def test_only_an_explicit_nozzle_reply_changes_the_nozzle(reply: str, expected: str) -> None:
    assert server._nozzle_from_reply(reply) == expected


def _h2c_context(**extra) -> dict:
    """Spool and nozzle inventory as a real H2C reported it on 2026-12-31."""
    return {
        "has_connection": True,
        "printer_name": "H2C",
        "synced_filaments": [
            {"slot_key": "ams:0:1", "slot_label": "A2", "material": "PETG", "filament_name": "PETG HF", "remain_pct": 9},
            {"slot_key": "ams:0:0", "slot_label": "A1", "material": "PETG", "filament_name": "PETG Translucent", "remain_pct": 100},
        ],
        "synced_nozzles": [{"id": str(i), "diameter_mm": d, "installed": True} for i, d in ((20, 0.4), (1, 0.6), (16, 0.2), (0, 0.6))],
        "unidentified_slots": [{"slot_key": "ams:0:3", "slot_label": "A4"}],
        **extra,
    }


def _readiness(slot: str, nozzle: str, ctx: dict) -> list[str]:
    box = trimesh.creation.box(extents=(40.0, 30.0, 10.0))
    _, cands = orientation_engine.solve_orientations(box)
    pf = {"material": "PETG", "filament_slot": slot}
    settings = slicer_advisor.recommend_slicer_settings(cands[0], material="PETG", nozzle_mm=nozzle, quality_goal="balanced", part_filament=pf)
    sim = print_simulator.simulate_print_geometry(
        orientation_engine.apply_orientation(box, cands[0]), cands[0], settings, printer_context=ctx, part_filament=pf
    )
    return sim["decision_questions"]


def test_printer_questions_match_what_the_printer_reports() -> None:
    # Any nozzle on the toolheads or in the rack counts, and auto-match uses the fullest spool (not the 9% one).
    assert _readiness("auto_match", "0.6", _h2c_context()) == []

    # A spool of unknown type is not the same as an empty slot.
    unknown = _readiness("ams:0:3", "0.6", _h2c_context())
    assert len(unknown) == 1 and "A4" in unknown[0] and "does not know its filament type" in unknown[0]
    empty = _readiness("ams:0:3", "0.6", _h2c_context(unidentified_slots=[]))
    assert len(empty) == 1 and "does not report a spool" in empty[0]

    missing = _readiness("auto_match", "0.8", _h2c_context())
    assert len(missing) == 1 and "no 0.8 mm nozzle" in missing[0] and "use 0.6mm" in missing[0]


def test_reply_uses_fresh_printer_state_and_reports_the_operators_slot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server, "JOBS_DIR", tmp_path)
    server._JOBS.clear()
    box = trimesh.creation.box(extents=(40.0, 30.0, 10.0))
    body = {
        "stl_base64": _mesh_to_b64_stl(box),
        "part_filament": {"material": "PETG", "filament_slot": "ams:0:3"},
        "printer_context": _h2c_context(),
        "fields": {"nozzle_mm": "0.6", "agent_mode": "deterministic_only"},
    }
    with TestClient(server.app) as client:
        job_id = client.post("/run", json=body).json()["job_id"]
        paused = _wait_for_job(client, job_id)
        assert paused["status"] == "waiting_input"
        assert paused["outputs"]["operator_filament_slot"] == ""

        # B1 only exists in the refreshed inventory sent with the reply; the layer note leaves the nozzle alone.
        fresh = _h2c_context()
        fresh["synced_filaments"].append({"slot_key": "ams:1:0", "slot_label": "B1", "material": "PETG", "remain_pct": 90})
        client.post(f"/jobs/{job_id}/reply", json={"message": "use B1, with 0.2mm layers", "printer_context": fresh})
        done = _wait_for_job(client, job_id)
    assert done["status"] == "completed", done
    assert done["outputs"]["operator_filament_slot"] == "ams:1:0"
    assert done["outputs"]["nozzle_mm"] == "0.6"


def test_advisor_asking_for_a_decision_without_questions_still_pauses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    async def _fake_ask(**_kw):
        return {"used": True, "overrides": {"note": "Rim may warp."}, "needs_user_decision": True, "user_questions": []}

    monkeypatch.setattr(server, "consult_workflow_agent", _fake_ask)
    res = asyncio.run(
        server._run_optimization_pipeline(
            trimesh.creation.box(extents=(40.0, 30.0, 10.0)),
            stem="ask",
            jdir=tmp_path,
            fields={"nozzle_mm": "0.4", "agent_mode": "inherit_studio"},
        )
    )
    assert res["status"] == "waiting_input"
    assert "Rim may warp." in res["open_questions"][0]


def test_slicer_weight_replaces_the_rough_estimate_for_the_spool_check() -> None:
    ctx = _h2c_context()
    ctx["synced_filaments"] = [{"slot_key": "ams:0:0", "slot_label": "A1", "material": "PETG", "remain_pct": 15}]
    settings = {"material": "PETG", "nozzle_mm": 0.6}
    pf = {"material": "PETG", "filament_slot": "ams:0:0"}
    # 150 g left covers the 111 g rough estimate but not the 191 g the slicer reports.
    assert print_simulator.printer_readiness_questions(settings, ctx, pf, 111.1) == []
    sim = {"verdict": "PASS", "checks": [], "issues": [], "estimated_total_grams": 111.1, "estimated_print_time_min": 210.9, "decision_questions": []}
    print_simulator.apply_slicer_estimate(sim, {"weight_g": 191.1, "prediction_min": 581.4}, settings, ctx, pf)
    assert sim["estimated_total_grams"] == 191.1 and sim["estimated_print_time_min"] == 581.4
    assert sim["verdict"] == "WARN"
    assert len(sim["decision_questions"]) == 1 and "191 g needed" in sim["decision_questions"][0]


def test_comparison_sheet_draws_solid_unmirrored_parts(tmp_path: Path) -> None:
    import numpy as np
    from PIL import Image

    import preview_renderer

    sphere = trimesh.creation.icosphere(subdivisions=6, radius=20.0)  # 80k faces
    _, cands = orientation_engine.solve_orientations(sphere)
    out = preview_renderer.render_orientation_comparison_sheet(sphere, cands[:4], tmp_path / "cmp.png")
    panel = np.array(Image.open(out))[165:215, 105:155].reshape(-1, 3)
    assert (panel == preview_renderer.CARD).all(axis=1).mean() < 0.01

    # Seen from -Y, +X is on the right and -Y is nearest; seen from +X, +Y is on the right.
    pts = np.array([[1.0, 0, 0], [-1.0, 0, 0], [0, 1.0, 0], [0, -1.0, 0], [0, 0, 1.0]])
    front, front_depth = preview_renderer._project_points(pts, "front", (0, 0, 100, 100))
    assert front[0, 0] > front[1, 0] and front_depth[3] > front_depth[2]
    side, side_depth = preview_renderer._project_points(pts, "side", (0, 0, 100, 100))
    assert side[2, 0] > side[3, 0] and side_depth[0] > side_depth[1]


def _half_shell(length: float = 120.0, radius: float = 60.0, wall: float = 2.5) -> trimesh.Trimesh:
    """An arched cover: the convex side is the outside, the concave side faces the machine."""
    from shapely.geometry import Point, box

    arch = Point(0, 0).buffer(radius, 64).difference(Point(0, 0).buffer(radius - wall, 64))
    shell = trimesh.creation.extrude_polygon(arch.intersection(box(-radius, 0, radius, radius)), length)
    shell.apply_transform(trimesh.transformations.rotation_matrix(1.5707963, [1, 0, 0]))
    return shell.subdivide_to_size(12.0)


@pytest.fixture(scope="module")
def solved_shell() -> tuple[trimesh.Trimesh, list[dict], list[str]]:
    """One bounded search on the arched cover, with the label of every pose it evaluated."""
    shell, calls, real = _half_shell(), [], orientation_engine.evaluate_orientation

    def _count(mesh, label, rot, **kw):
        calls.append(label)
        return real(mesh, label, rot, **kw)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(orientation_engine, "evaluate_orientation", _count)
        _, cands = orientation_engine.solve_orientations(shell, nozzle_mm=0.6)
    return shell, cands, calls


def test_outside_detection_tells_the_exterior_from_the_cavity() -> None:
    shell = _half_shell()
    outside = orientation_engine.detect_outside_faces(shell)
    centers, normals = shell.triangles_center, shell.face_normals
    radial = (normals[:, [0, 2]] * centers[:, [0, 2]]).sum(axis=1)
    curved = abs(normals[:, 1]) < 0.1
    area = shell.area_faces
    exterior, cavity = curved & (radial > 30), curved & (radial < -30)
    assert area[exterior & outside].sum() / area[exterior].sum() > 0.97
    assert area[cavity & outside].sum() / area[cavity].sum() < 0.03


def test_search_is_bounded_distinct_and_keeps_the_outside_clean(solved_shell) -> None:
    import numpy as np

    _, cands, calls = solved_shell
    limit = orientation_engine.MAX_ORIENTATIONS + 3 * orientation_engine.MAX_BRACED_TRIALS
    assert 20 < len(calls) <= limit
    assert any(label.startswith("tilt_") for label in calls)
    assert cands[0]["cosmetic_support_pct"] <= orientation_engine.OUTSIDE_SUPPORT_OK_PCT
    ups = [np.asarray(c["rotation_3x3"])[2] for c in cands[:4]]
    for i, a in enumerate(ups):
        for b in ups[i + 1 :]:
            assert np.degrees(np.arccos(np.clip(a @ b, -1, 1))) >= 6.9


def test_breakaway_fins_stabilize_a_tall_pose_without_touching_the_outside(solved_shell) -> None:
    import numpy as np

    import sacrificial_supports

    shell, cands, _ = solved_shell
    braced = next(c for c in cands if c["sacrificial_supports"])
    assert braced["wobble_risk"] == "low" and braced["com_inside_base"] and braced["sacrificial_fins"]["count"] >= 2

    alone = orientation_engine._rotate_to_bed(shell, braced)
    printed = orientation_engine.apply_orientation(shell, braced, nozzle_mm=0.6)
    assert printed.is_watertight and printed.body_count == 1
    assert printed.volume > alone.volume
    assert abs(float(printed.bounds[0, 2])) < 1e-6

    outside = orientation_engine.detect_outside_faces(shell)
    fins = sacrificial_supports.build_fins(alone, outside, nozzle_mm=0.6)
    points = np.vstack([f.vertices for f in fins])
    _, dist, face = trimesh.proximity.closest_point(alone, points)
    touching = dist < 0.2
    assert touching.any()
    assert not outside[face[touching]].any()

    plain = orientation_engine.set_sacrificial_supports(
        shell, braced, False, printer_preset="Bambu Lab H2C", nozzle_mm=0.6
    )
    assert plain["sacrificial_supports"] is False and not plain["label"].endswith("+fins")
    _, never = orientation_engine.solve_orientations(shell, allow_sacrificial=False)
    assert not any(c["sacrificial_supports"] for c in never)


def test_tuner_never_trades_the_outside_surface_for_less_waste() -> None:
    base = {"fits_bed": True, "height_to_base_ratio": 0.3, "label": "flat"}
    cands = [
        {**base, "support_waste_pct": 66.0, "cosmetic_support_pct": 0.5},
        {**base, "support_waste_pct": 40.0, "cosmetic_support_pct": 57.0, "label": "flipped"},
    ]
    settings = {"brim_mm": 5, "brim_type": "outer_only", "support_type": "tree_slim", "walls": 4}
    sim = {"checks": [{"id": "support_waste", "status": "FAIL"}]}
    assert slicer_advisor.tune_settings_from_simulation(settings, sim, cands, 0)[0] == 0
    cands[1]["cosmetic_support_pct"] = 0.4
    assert slicer_advisor.tune_settings_from_simulation(settings, sim, cands, 0)[0] == 1
    assert slicer_advisor.tune_settings_from_simulation(settings, sim, cands, 0, orientation_chosen=True)[0] == 0


def test_waste_tuning_keeps_the_support_type_the_advisor_chose() -> None:
    settings = {"support_type": "tree_auto", "walls": 4, "brim_mm": 6}
    sim = {"checks": [{"id": "support_waste", "status": "WARN"}]}
    cands = [{"label": "a", "cosmetic_support_pct": 1.0, "support_waste_pct": 65.0, "height_to_base_ratio": 0.3}]
    _, tuned, _ = slicer_advisor.tune_settings_from_simulation(settings, sim, cands, 0)
    assert tuned["support_type"] == "tree_slim"
    _, kept, actions = slicer_advisor.tune_settings_from_simulation(settings, sim, cands, 0, support_chosen=True)
    assert kept["support_type"] == "tree_auto" and not actions


def test_one_question_per_spool_slot() -> None:
    asked = ["Slot A4 on H2C holds a spool, but the printer does not know its type. Reply 'use A1' to switch."]
    assert server._asks_about_same_slot("Is the A4 spool PETG, or should I use A3?", asked)
    assert not server._asks_about_same_slot("Is A2 dry enough?", asked)
    assert not server._asks_about_same_slot("Should the vents face up?", asked)


def test_summary_says_when_the_advisor_could_not_be_reached() -> None:
    orientation = {"label": "up", "wobble_risk": "low", "cosmetic_support_pct": 0.0}
    settings = {"material": "PETG", "layer_height_mm": 0.24, "walls": 4, "infill_pct": 20, "infill_pattern": "gyroid",
                "support_type": "none", "brim_mm": 0}
    sim = {"verdict": "PASS", "effective_height_to_base": 0.3, "support_waste_pct": 0.0, "estimated_total_grams": 1.0,
           "estimated_print_time_min": 1.0, "issues": []}
    down = {"used": False, "via": "studio_proxy", "reason": "Studio AI advisor proxy unavailable (HTTPStatusError)."}
    assert "No AI advice" in server._build_summary_text(orientation, settings, sim, down)
    assert "No AI advice" not in server._build_summary_text(orientation, settings, sim, {"used": False, "via": "none", "reason": "x"})


def test_print_file_lists_its_own_settings_and_survives_a_restart(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server, "JOBS_DIR", tmp_path)
    monkeypatch.setattr(server, "_JOBS", {})
    mesh = _mesh_to_b64_stl(trimesh.creation.box(extents=(60.0, 40.0, 20.0)))
    with TestClient(server.app) as client:
        job_id = client.post("/run", json={
            "session_name": "-Horn cover / left-", "stl_filename": "rebuilt_cad_mm.stl", "stl_base64": mesh,
            "studio_advisor": {"endpoint": "http://127.0.0.1:1/x", "token": "one-time-pass"},
            "fields": {"printer_preset": "Bambu Lab A1 (256x256)", "nozzle_mm": "0.6", "agent_mode": "deterministic_only"},
        }).json()["job_id"]
        done = _wait_for_job(client, job_id)
        name = done["outputs"]["oriented_3mf"]
        assert name == "Horn_cover_left_print_ready.3mf"
        assert all(a["name"].startswith("Horn_cover_left_") for a in done["artifacts"])
        entry = next(a for a in done["artifacts"] if a.get("role") == "slicer_project")
        shown = {s["label"]: s["value"] for s in entry["settings"]}
        assert entry["name"] == name and shown["Nozzle"] == "0.6 mm" and "A1" in shown["Printer"]
        assert shown["Walls"] == done["outputs"]["walls"]
        # No slicer runs in tests, so the file must not promise settings a slicer would ignore.
        assert entry["settings_embedded"] is False and done["outputs"]["settings_in_3mf"] == "no"

        assert "one-time-pass" not in (tmp_path / job_id / server._JOB_STATE_NAME).read_text()
        assert client.get(f"/jobs/{job_id}/artifacts/{server._JOB_STATE_NAME}").status_code == 404

        busy = tmp_path / "prep_busy"
        busy.mkdir()
        (busy / server._JOB_STATE_NAME).write_text(json.dumps({"job_id": "prep_busy", "status": "running"}))
        monkeypatch.setattr(server, "_JOBS", {})
        server._load_saved_jobs()
        assert client.get(f"/jobs/{job_id}").json()["status"] == "completed"
        assert client.get(f"/jobs/{job_id}/artifacts/{name}").status_code == 200
        assert client.get("/jobs/prep_busy").json()["status"] == "failed"


def test_unreadable_settings_do_not_fail_the_job(tmp_path: Path) -> None:
    import bambu_3mf_exporter as exporter

    path = tmp_path / "part.3mf"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("3D/3dmodel.model", "<model/>")
    shown = exporter.describe_slicer_file(path, {"embedded_project_settings": True, "slicer": "Bambu Studio"})
    assert shown["settings_embedded"] is False and shown["settings"] == []


def test_generic_printer_is_never_written_as_a_bambu_lab_one(tmp_path: Path) -> None:
    import bambu_3mf_exporter as exporter

    settings = {"material": "PLA", "nozzle_mm": 0.4, "layer_height_mm": "0.20", "walls": 3, "brim_mm": 0, "support_type": "none"}
    assert exporter.prepare_bambu_cli_profiles(tmp_path, settings=settings, printer_preset="Generic 220x220 Bed") is None
    config = exporter.build_bambu_project_settings(settings, printer_preset="Generic 220x220 Bed")
    assert "Bambu Lab" not in json.dumps(config) and config["wall_loops"] == "3"
