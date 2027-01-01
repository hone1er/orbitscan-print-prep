# SPDX-License-Identifier: AGPL-3.0-or-later
"""Easy-release supports: a PLA part on PETG contact layers, or a PETG part on PLA ones."""

from __future__ import annotations

import json
import os
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
import trimesh

os.environ.setdefault("ORBITSCAN_SKIP_SLICER_LAUNCH", "1")
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import bambu_3mf_exporter as exporter  # noqa: E402
import orientation_engine as engine  # noqa: E402
import print_simulator  # noqa: E402
import sacrificial_supports as braces  # noqa: E402
import server  # noqa: E402
import slicer_advisor  # noqa: E402
import support_materials as materials  # noqa: E402

PETG_A3 = {"slot_key": "ams_0_2", "slot_label": "A3", "material": "PETG", "filament_name": "PETG Basic", "remain_pct": 90}
PLA_A1 = {"slot_key": "ams_0_0", "slot_label": "A1", "material": "PLA", "filament_name": "PLA Basic", "remain_pct": 80}
RELEASE_A2 = {"slot_key": "ams_0_1", "slot_label": "A2", "material": "PLA-S", "filament_name": "Support for PLA/PETG", "remain_pct": 60}
UNKNOWN_A4 = {"slot_key": "ams_0_3", "slot_label": "A4"}


def _ctx(*trays, unknown=()) -> dict:
    return {"printer_name": "H2C", "synced_filaments": list(trays), "unidentified_slots": list(unknown)}


def _vented_cover() -> trimesh.Trimesh:
    """A 180 mm curved cover with vent slots, lying face up: like a car trim piece."""
    outer = trimesh.creation.cylinder(radius=70, height=180, sections=96)
    inner = trimesh.creation.cylinder(radius=67, height=200, sections=96)
    shell = trimesh.boolean.difference([outer, inner], engine="manifold")
    keep = trimesh.creation.box(extents=(120, 60, 400), transform=trimesh.transformations.translation_matrix([0, 65, 0]))
    shell = trimesh.boolean.intersection([shell, keep], engine="manifold")
    slots = [
        trimesh.creation.box(extents=(70, 200, 5), transform=trimesh.transformations.translation_matrix([0, 65, z]))
        for z in (-50, -35, -20, -5, 10)
    ]
    shell = trimesh.boolean.difference([shell, *slots], engine="manifold")
    shell.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    return shell


@pytest.fixture(scope="module")
def cover() -> trimesh.Trimesh:
    return _vented_cover()


@pytest.fixture(scope="module")
def release_poses(cover) -> list[dict]:
    return engine.solve_orientations(cover, nozzle_mm=0.6, release_support=True, visible_faces="outside")[1]


@pytest.mark.parametrize(
    ("choice", "part", "trays", "family", "slot"),
    [
        ("auto", "PETG", [PETG_A3, PLA_A1], "PLA", "ams_0_0"),
        ("auto", "PLA", [PLA_A1, PETG_A3], "PETG", "ams_0_2"),
        ("auto", "PETG", [PETG_A3, RELEASE_A2], "SUPPORT", "ams_0_1"),  # a real support spool beats a missing PLA one
        ("SUPPORT", "PETG", [PETG_A3, PLA_A1, RELEASE_A2], "SUPPORT", "ams_0_1"),
        ("PLA", "PETG-CF", [PETG_A3], "PLA", ""),
    ],
)
def test_release_material_is_matched_to_part_and_printer(choice, part, trays, family, slot) -> None:
    release, note = materials.plan_release_support(choice, {"material": part}, _ctx(*trays))
    assert (release["family"], release["slot"], note) == (family, slot, "")


@pytest.mark.parametrize(("choice", "part"), [("PLA", "PLA"), ("PETG", "PETG"), ("auto", "ASA"), ("auto", "TPU")])
def test_pairs_that_would_weld_or_are_unknown_stay_single_material(choice, part) -> None:
    release, note = materials.plan_release_support(choice, {"material": part}, _ctx(PLA_A1, PETG_A3))
    assert release is None and "one material" in note


def test_single_material_is_the_default() -> None:
    for choice in (None, "", "off", "inherit_part", "nonsense"):
        assert materials.plan_release_support(choice, {"material": "PETG"}, _ctx(PLA_A1)) == (None, "")


def _settings(release: dict | None = None, **extra) -> dict:
    pose = {
        "extents_mm": [60.0, 120.0, 180.0], "height_to_base_ratio": 1.5, "wobble_risk": "low", "overhang_45_pct": 8.0,
        "overhang_60_pct": 5.0, "bed_contact_mm2": 300.0, "hull_area_mm2": 4000.0, "support_waste_pct": 40.0,
        "cosmetic_support_pct": 3.0, "floating_islands": 1,
    }
    return {**slicer_advisor.recommend_slicer_settings(pose, material="PETG", release=release), **extra}


def test_zero_gap_survives_every_later_change() -> None:
    release, _ = materials.plan_release_support("auto", {"material": "PETG"}, _ctx(PLA_A1))
    advised = _settings(release, support_top_z_mm=0.24, support_interface_layers=1)
    final = materials.apply_release_support(advised, release)
    keys = exporter.build_process_overrides({"support_interface_speed": ["80"] * 5}, final)
    assert keys["support_top_z_distance"] == "0" and keys["support_interface_spacing"] == "0"
    assert keys["support_interface_top_layers"] == "3" and keys["independent_support_layer_height"] == "0"
    assert (keys["support_filament"], keys["support_interface_filament"], keys["enable_prime_tower"]) == ("1", "2", "1")

    plain = exporter.build_process_overrides({}, _settings())
    assert plain["support_top_z_distance"] == "0.24" and "support_interface_filament" not in plain


def test_tree_supports_do_not_weld_to_the_part_at_their_foot() -> None:
    release, _ = materials.plan_release_support("auto", {"material": "PETG"}, _ctx(PLA_A1))
    pair = {**materials.ZERO_GAP, "support_bottom_z_distance": "0"}

    def foot_gap(support_type: str, base: str) -> str:
        settings = _settings({**release, "base": base}, support_type=support_type, layer_height_mm="0.24")
        return exporter.build_process_overrides({}, settings, pair=pair)["support_bottom_z_distance"]

    assert foot_gap("tree_slim", "part") == foot_gap("tree_strong", "part") == "0.24"
    assert foot_gap("tree_slim", "release") == foot_gap("normal_snug", "part") == "0"


def test_no_second_material_when_the_pose_needs_no_supports() -> None:
    release, _ = materials.plan_release_support("auto", {"material": "PETG"}, _ctx(PLA_A1))
    assert "release_support" not in materials.apply_release_support({"support_type": "none"}, release)


def test_bambus_own_table_decides_the_pair_settings(tmp_path: Path) -> None:
    (tmp_path / "filament").mkdir()
    table = {
        "param_sets": {"zero": {"support_top_z_distance": 0.0, "independent_support_layer_height": False}},
        "combinations": [
            {"model_material": "PETG", "model_material_type": "type", "support_material_list": ["PLA"],
             "support_material_type": "type", "priority": 1, "inherits": ["zero"]},
            {"model_material": "PETG", "model_material_type": "type", "support_material_list": ["Bambu Support For PLA/PETG"],
             "support_material_type": "name", "printer_models": ["Bambu Lab H2D"], "priority": 3, "inherits": ["zero"],
             "recommended_params": {"support_interface_speed": 35.0, "enable_support": True}},
        ],
    }
    (tmp_path / "filament" / "support_recommended_params.json").write_text(json.dumps(table), encoding="utf-8")

    def ask(model: str, support: tuple[str, str]) -> dict:
        return materials.release_process_settings(tmp_path, printer_model=model, part=("PETG", "Generic PETG"), support=support)

    special = ask("Bambu Lab H2D", ("PLA", "Bambu Support For PLA-PETG @BBL H2D"))
    assert special["support_interface_speed"] == "35" and "enable_support" not in special
    assert ask("Bambu Lab H2C", ("PLA", "Generic PLA"))["support_interface_speed"] == "20"
    # Without the table the same zero-gap settings apply.
    bare = materials.release_process_settings(tmp_path / "none", printer_model="x", part=("PETG", ""), support=("PLA", ""))
    assert bare["support_top_z_distance"] == "0" and bare["support_interface_pattern"] == "rectilinear_interlaced"


def test_two_material_file_lists_both_filaments(tmp_path: Path) -> None:
    release, _ = materials.plan_release_support("auto", {"material": "PETG"}, _ctx({**PLA_A1, "color_hex": "#FFFFFF"}))
    settings = _settings(release)
    box = trimesh.creation.box(extents=(20, 20, 20))
    box.export(tmp_path / "p.stl")
    meta = exporter.export_configured_3mf(
        box, tmp_path / "p.stl", tmp_path / "p.3mf", settings=settings, plan={},
        printer_preset="Bambu Lab H2D / H2C (325x320)", part_filament={"material": "PETG", "color_hex": "#FFFFFF"},
    )
    with zipfile.ZipFile(tmp_path / "p.3mf") as zf:
        cfg = json.loads(zf.read("Metadata/project_settings.config"))
    assert cfg["filament_type"] == ["PETG", "PLA"]
    assert len(set(cfg["filament_colour"])) == 2  # equal colours would hide the contact layers in the preview
    assert len(cfg["different_settings_to_system"]) == 4  # process, two filaments, machine
    assert "support_interface_filament" in cfg["different_settings_to_system"][0]
    rows = {r["label"]: r["value"] for r in exporter.describe_slicer_file(tmp_path / "p.3mf", meta)["settings"]}
    assert "PLA" in rows["Support touching the part"] and "PETG" in rows["Support body"]


def test_prime_tower_goes_where_both_nozzles_reach() -> None:
    two = {"extruder_printable_area": ["0x0,325x0,325x320,0x320", "25x0,330x0,330x320,25x320"]}
    spot = exporter._shared_tower_position(two)
    assert float(spot["wipe_tower_x"][0]) >= 25 and float(spot["wipe_tower_y"][0]) < 260
    assert exporter._shared_tower_position({"nozzle_diameter": ["0.4"]}) == {}


def test_standing_wins_with_release_supports_and_is_held_by_stabilisers(cover, release_poses) -> None:
    best = release_poses[0]
    flat = next(c for c in release_poses if c["label"] == "upright_+Z")
    assert best["extents_mm"][2] > 150 and best["layer_step_pct"] < flat["layer_step_pct"] * 0.6
    assert best["sturdy_fins"] and best["sacrificial_fins"]["count"] >= 2
    assert best["rocking_safety"] >= braces.MIN_ROCKING_SAFETY
    # Every tall pose offered on release supports is either braced or ranked as unstable.
    assert all(c.get("sturdy_fins") or c["wobble_risk"] != "low" for c in release_poses if engine.needs_stabilisers(c))

    single = engine.solve_orientations(cover, nozzle_mm=0.6, visible_faces="outside")[1]
    assert not any(c.get("sturdy_fins") for c in single)


def test_stabilisers_stay_behind_the_part_even_at_open_vents(cover, release_poses) -> None:
    best = release_poses[0]
    alone = engine._rotate_to_bed(cover, best)
    outside = engine.detect_outside_faces(cover)
    fins = braces.build_fins(alone, outside, nozzle_mm=0.6, sturdy=True)
    points = np.vstack([f.sample(4000) for f in fins])
    points = points[points[:, 2] > 2.0]
    _, _, face = trimesh.proximity.closest_point(alone, points)
    near = trimesh.proximity.closest_point(alone, points)[1] < 3.0
    assert near.any() and outside[face[near]].mean() < 0.01
    printed = engine.apply_orientation(cover, best, nozzle_mm=0.6)
    assert printed.is_watertight and printed.body_count == 1


def test_a_heavier_foot_makes_the_part_safer(cover, release_poses) -> None:
    alone = engine._rotate_to_bed(cover, release_poses[0])
    fins = braces.build_fins(alone, engine.detect_outside_faces(cover), nozzle_mm=0.6, sturdy=True)
    assert braces.rocking_safety(alone, fins) > braces.rocking_safety(alone, [])


def test_time_and_cost_decide_between_equal_poses() -> None:
    pose = {"fits_bed": True, "cosmetic_support_pct": 0.0, "wobble_risk": "low", "score": 100.0}
    sims = [
        {"estimate_source": "slicer", "estimated_print_time_min": 900.0, "estimated_cost": 6.0},
        {"estimate_source": "slicer", "estimated_print_time_min": 300.0, "estimated_cost": 3.0},
        {"estimated_print_time_min": 10.0},  # the slicer refused this one
    ]
    assert engine.rank_sliced_poses([pose, {**pose, "score": 110.0}, pose], sims, "max_quality") == [1, 0, 2]


def test_support_body_uses_the_other_material_only_for_a_clear_saving() -> None:
    assert materials.cheaper_base({"cost": 6.0}, {"cost": 5.6}) == "part"
    assert materials.cheaper_base({"cost": 9.0}, {"cost": 6.0}) == "release"
    assert materials.cheaper_base({}, {"cost": 1.0}) == "part"


def test_missing_release_spool_is_asked_for_by_name() -> None:
    release, _ = materials.plan_release_support("auto", {"material": "PETG"}, _ctx(PETG_A3, unknown=[UNKNOWN_A4]))
    ctx = _ctx(PETG_A3, unknown=[UNKNOWN_A4])
    question = materials.release_spool_questions(release, ctx, 10.0, "PETG")[0]
    assert "PLA spool" in question and "'use A4'" in question and "'one material'" in question
    release, _ = materials.plan_release_support("auto", {"material": "PETG"}, ctx, slot="ams_0_3")
    assert materials.release_spool_questions(release, ctx, 10.0, "PETG") == []
    low, _ = materials.plan_release_support("auto", {"material": "PETG"}, _ctx({**PLA_A1, "remain_pct": 1}))
    assert "10 g left" in materials.release_spool_questions(low, _ctx(PLA_A1), 20.0, "PETG")[0]


@pytest.mark.parametrize(
    ("reply", "ctx", "slot"),
    [
        ("use A1", _ctx(PETG_A3, PLA_A1), "ams_0_0"),
        ("use A3", _ctx(PETG_A3, PLA_A1), ""),  # PETG is the part's own spool
        ("use A4", _ctx(PETG_A3, unknown=[UNKNOWN_A4]), "ams_0_3"),
    ],
)
def test_reply_sends_each_slot_to_the_right_job(reply, ctx, slot) -> None:
    job = {"_fields": {"support_material": "auto"}, "_part_filament": {"material": "PETG"}}
    assert server._support_slot_from_reply(reply, job, ctx) == slot
    job["_fields"]["support_material"] = "off"
    assert server._support_slot_from_reply(reply, job, ctx) == ""


def test_one_material_reply_is_understood() -> None:
    assert server._ONE_MATERIAL_RE.search("one material please") and server._ONE_MATERIAL_RE.search("single-material")
    assert not server._ONE_MATERIAL_RE.search("the material is fine")


def test_measured_support_share_replaces_the_guess() -> None:
    gcode = [b"; FEATURE: Outer wall\n", b"G1 X1 Y1 E6\n", b"; FEATURE: Support interface\n", b"G1 X2 E.5\n", b"G1 X3 E-.8\n",
             b"; FEATURE: Support\n", b"G1 X2 E2.5\n", b"; FEATURE: Prime tower\n", b"G1 X9 E1\n"]
    shares = print_simulator._feature_shares(gcode)
    assert shares == {"support_share_pct": 30.0, "tower_share_pct": 10.0}
    sim = {
        "verdict": "FAIL",
        "checks": [{"id": "support_waste", "label": "Support Efficiency", "status": "FAIL", "detail": "guess"}],
        "issues": ["[FAIL] Support Efficiency: guess"],
    }
    print_simulator.apply_slicer_estimate(sim, {"weight_g": 100.0, **shares}, {}, None, None)
    assert sim["verdict"] == "PASS" and sim["issues"] == [] and sim["support_waste_pct"] == 30.0


def test_tall_release_pose_without_stabilisers_asks_first() -> None:
    release, _ = materials.plan_release_support("auto", {"material": "PETG"}, _ctx(PLA_A1))
    bar = trimesh.creation.box(extents=(30, 30, 160))
    bar.apply_translation([0, 0, 80])
    pose = engine.evaluate_orientation(
        bar, "bar", np.eye(3), bed_dims_mm=(300, 300, 300), visible_mask=np.zeros(len(bar.faces), bool), release_support=True
    )
    pose["support_volume_cm3"] = 5.0
    sim = print_simulator.simulate_print_geometry(bar, pose, _settings(release))
    assert any("stabiliser" in q for q in sim["decision_questions"])
