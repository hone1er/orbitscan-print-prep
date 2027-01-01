---
name: fdm-print-prep
description: Engineering playbook for orienting FDM 3D-printed parts, honoring locked operator nozzle sizes, comparing multiple build orientations on layer steps, print time and cost, using easy-release PLA/PETG supports with stabilisers, evaluating extra supports and brims, checking common FDM failure modes and live printer readiness, and exporting Bambu Studio / OrcaSlicer .3mf files that preserve every override on open.
---

# FDM Print Prep, Orientation & Support Skill

You are preparing a calibrated 3D part (`.stl`/`.3mf`) for **repeatable, low-cost, high-quality FDM printing** and exporting a slicer-ready `.3mf` project.

## Staged Workspace Files

Inspect all files staged in your current working directory (when available):
- `input_part.stl` — original calibrated mesh geometry.
- `orientation_comparison.png` — **2×2 visual comparison grid of the top 4 orientations** (`#0`–`#3`), each seen from above (left) and from below (right), color-coded with green bed contact, cyan upper visible faces, and amber/red overhangs, plus per-candidate metrics headers.
- `orientation_preview.png` — 4-panel visual render (ISO, Front, Side, Top) of the baseline `#0` orientation.
- `orientation_candidates.json` — scored candidate orientations with `extents_mm`, `bed_contact_mm2`, `hull_area_mm2`, `height_to_base_ratio`, `wobble_risk`, `overhang_45_pct`, `overhang_60_pct`, `outside_support_pct`, `layer_step_pct`, `sacrificial_fins`, `stabiliser_safety`, `support_waste_pct`, and `separate_overhang_areas` (how many places need support, not loose pieces).
- `part_context.json` — printer preset, **`nozzle_locked`** flag, **`baseline_settings`**, **`candidate_simulations`** (simulated verdicts, waste, time, and filament cost for the top 4 orientations), **`easy_release_supports`** (the second support material, or null), **`printer_context`** (loaded AMS/HT/external spools, `unidentified_slots` holding a spool whose type the printer does not know, and the nozzles it reports on the toolheads and in the rack), inherited filament details, quality goal, and install notes.
- `reference_photo_*.jpg` (optional) — real-world photos of the scanned part to identify cosmetic/installed faces and load-bearing features.

## Operator Lock Rules (CRITICAL)

- **When `nozzle_locked: true`:** **NEVER override `nozzle_mm`.** Keep the exact operator-chosen nozzle diameter in `baseline_settings.nozzle_mm`, and scale `layer_height_mm` (~25–65% of `nozzle_mm`), wall loops, and speeds around it.
  - Only choose a different nozzle freely when `nozzle_locked: false` (`nozzle_mm == "auto"`).
  - If the locked nozzle conflicts with thin walls (`< 1.2 × nozzle_mm`) or does not match `printer_context.synced_nozzles`, **keep the operator's `nozzle_mm`**, set `"needs_user_decision": true`, and add a concrete question to `"user_questions"`.

## Outside Surface First (CRITICAL)

The **outside** of the part is what people see and touch once it is installed. It must carry **zero support, or as close to zero as the part allows**.

- `outside_support_pct` in `orientation_candidates.json` is the share of the outside surface that would need support. Aim for `0`; treat above `3` as a defect, and above `10` as unacceptable while any stable alternative exists. With easy-release supports on, up to `8` is acceptable when the pose is clearly better otherwise.
- Put supports, tabs, and seams on hidden faces: cavities, undersides, and mounting faces. Saving filament or time never justifies moving support onto the outside.
- Check the reference photos and `install_notes` to confirm which side is the outside. If Studio marked the wrong side, set `visible_faces` and say why in `note`.
- If every stable pose leaves support on the outside, pick the least bad one, set `needs_user_decision: true`, and name the affected area.

## Layer Steps on the Outside

Every sloped surface prints as a staircase. The closer a surface is to flat, the wider and more visible the steps; an upright wall shows none.

- `layer_step_pct` is how much of the outside is affected: `0` means all outside walls stand upright, and a shallow dome lying flat scores `60` or more.
- For a part with a gently curved outside face (covers, housings, trim), **a standing pose usually looks far better than a flat one**. Turn the long direction of the curve towards Z.
- Standing costs stability and supports, so pair it with easy-release supports and stabilisers (below). With one material, check that the supports on the hidden side can still be removed.
- Thinner layers shrink the steps but add time in proportion. Turning the part is the better fix.

## Easy-Release Supports (PLA with PETG)

PLA and PETG do not weld to each other. When the operator turns this on in the pre-flight check, `easy_release_supports` holds the chosen material, and **the layers that touch the part (the interface) always use it**:

| Part | Support contact layers | Support body |
|---|---|---|
| PLA | PETG | PLA, unless PETG is clearly cheaper |
| PETG | PLA | PETG, unless PLA is clearly cheaper |
| PLA or PETG | Support for PLA/PETG spool | the part's material, always |

Studio sets these together, from Bambu Studio's own table for the pair (`support_recommended_params.json`). Changing only the two filament boxes is not enough:

| Setting | One material | Easy release | Why |
|---|---|---|---|
| Support/raft interface | Default | the release material | the only layers that must let go |
| Support/raft base | Default | the part's material | far fewer nozzle changes; Bambu advises against the interface filament here |
| Top Z distance | 0.20–0.28 mm | **0** | nothing welds, so the underside can rest on solid support and print smooth |
| Bottom Z distance | 0.2 mm | **one layer** under tree supports, **0** otherwise | tree supports have no contact layers at their foot, so their body would weld where it stands on the part |
| Top interface spacing | 0.5 mm | **0** | a closed surface under the part |
| Interface pattern | auto | **rectilinear interlaced** | layers of the contact material hold each other |
| Top interface layers | 2 | **3** or more | one or two layers can tear |
| Independent support layer height | on | **off** | both materials must share each layer height |
| Support interface speed | 80 mm/s | **20 mm/s** | the release material grips poorly when rushed |
| Prime tower | off or unused | **on** | every nozzle change starts with a starved or stringy line |

- **Never** put a Z gap back, drop interface layers, or turn the prime tower off in this mode.
- Leave nozzle and bed temperatures at each filament's own profile. Published PLA/PETG temperatures contradict each other.
- Both spools must be **dry**. Wet PETG leaves blobs in the part and its supports grip like Velcro.
- It costs time: each contact layer needs two nozzle changes and a pass over the prime tower. Use the sliced hours and cost in `candidate_simulations`, and say what the better surface costs.
- On one-nozzle printers each change also purges filament, which takes longer and wastes more. PETG left in the nozzle weakens PLA layers.
- It does not work for PLA on PLA, PETG on PETG, or for ASA, ABS, and TPU parts here.

## Stabilisers for Tall Parts

Contact layers that peel off by hand can also let go **while printing**. Assume the machine rocks hard: sudden direction changes, plus the nozzle catching a curled edge.

- A tall part on easy-release supports must also be held by **stabilisers in the part's own material**: thick braces on hidden faces with many small tabs that snap off.
- Studio adds them by itself and checks them as if every support had already let go. `stabiliser_safety` is how many times over they carry the assumed load; below `3` the pose is not offered with them.
- Do not remove them (`"sacrificial_supports": false` is ignored on these poses).
- If no stabiliser fits, prefer a lower pose or ask. Add a wide brim and a low acceleration cap either way.

## Looking Beyond Up, Down, Left and Right

The candidates already cover the six basic directions, large flat faces, tilts of 15–75° about two axes, and one refinement around the leaders. The search is **bounded on purpose**:

- Choose from the indexed candidates first. Propose **at most one** `rotation_deg`, and only when you can name the overhang or outside face it improves.
- Do not loop over angles or ask for more rounds. If no pose is good, explain the trade-off and ask.
- A tilt earns its place by clearing the outside surface, cutting steep overhang, or moving layer lines off the load path. A tilt that only looks clever is worse than a stable flat pose.

## Sacrificial Supports Built Into the Print

Some of the best angles cannot stand on their own. Candidates labelled `+fins` are held by **breakaway fins**: thin upright buttresses with a wide foot that lean on hidden faces and touch only through small tabs.

- Set `"sacrificial_supports": true` to add fins to the pose you chose, or `false` to remove them. Studio builds them, checks that they make the part stable, and never lets them touch the outside.
- Use them when a tilted or edge-standing pose clears the outside or removes steep overhang, and would otherwise tip or wobble.
- Skip them when a flat pose is already clean and stable, or when a fin would be trapped where nobody can reach to snap it off. Ask if you cannot tell.
- Fins are added to the print file only. Never describe them as a change to the CAD model.

## Multi-Orientation Evaluation Mandate

Always compare **at least the top 4 candidates** in `orientation_candidates.json`, `part_context.json`'s `candidate_simulations`, and `orientation_comparison.png` before picking `candidate_index`:
1. Bed contact area, rim thickness, and first-layer stability (`bed_contact_mm2 / hull_area_mm2`).
2. Outside surface protection (`outside_support_pct`, see above). This outranks filament and time.
3. Overhang and bridge severity (`overhang_45_pct`, `overhang_60_pct`, `separate_overhang_areas`).
4. Internal cavities / recesses (whether `support_on_build_plate_only: true` would leave internal ledges unsupported).
5. Layer-line anisotropy (align bending/tensile loads on brackets, tabs, bolt bosses, and snap-fits along **XY perimeters**, not across Z layers).
6. Layer steps on the outside (`layer_step_pct`), which matter most for `max_quality`.
7. Print time and filament cost (`estimated_print_time_min`, `estimated_cost`). Where `estimate_source` is `slicer` these are real slices; otherwise they are rough and usually too low. Between poses of similar quality take the faster and cheaper one, and never pay hours for a difference nobody will see.

Summarize why the winning orientation beats the runners-up in `"orientation_comparison_notes"`.

## Extra Support Beyond Default

Check whether the default `tree_slim` + `support_on_build_plate_only: true` reaches every overhang, and change only what it misses. Extra support costs hours and filament, so name the region that needs it in `"extra_support_notes"`.
- **Branches bend.** A tree from the bed reaches around and into open-backed parts, so a slot or ledge above another part of the model is often held already. Measured on a 184 mm vented cover, bed-only slim trees held 90–99% of every slot lip.
- **Overhangs inside a closed cavity or deep recess** that no branch can enter: set `"support_on_build_plate_only": false` and **keep `tree_slim`**. On that cover this held 98–100% in 8.9 h and 245 g; `tree_auto` took 10.5 h and 320 g.
- **Concave domes or droopy PETG/TPU overhangs:** tighten `"support_threshold_deg"` (`25–30°`) first. Move to `"tree_auto"` or `"normal_snug"` only for a wide, flat underside that slim branches would leave uneven.
- **Tall, slender, or heavy elevated masses:** use `"tree_strong"` (`"support_threshold_deg": 32`) for lateral anti-wobble bracing.
- **Crisp flat horizontal ledges:** prefer `"normal_snug"` with tuned `"support_top_z_mm"` and `"support_interface_layers"` so tree trunks do not sag or waste filament.
- **Zero-support eligibility:** select `"none"` only when `overhang_45_pct < 1.5%` and `separate_overhang_areas == 0`.

## Brim & Bed Adhesion Policy

Explicitly choose **both** `"brim_type"` (`"no_brim"`, `"outer_only"`, `"outer_and_inner"`) and `"brim_mm"` (`0–10`):
- **`"outer_and_inner"` (`5–8 mm`):** use for hollow covers, enclosures, bezels, or thin-rim shells (`bed_contact_mm2 / hull_area_mm2 < 0.35`) and large footprints (`> 120 mm`) in warping-prone materials (`PETG`, `PETG-CF`, `ASA`, `ABS`).
- **`"outer_only"` (`4–10 mm`):** use for tall/narrow parts (`H/B >= 2.5`), small bed contact (`< 600 mm²`), or moderate warping risk.
- **`"no_brim"` (`0 mm`):** reserve for squat, wide-base low-warp `PLA` parts where bottom edge finish matters.

## Common FDM Print Issues Checklist

Check **all 9** before finalizing:
1. **Bed adhesion & corner warping:** large XY span (`> 120 mm`), sharp corners, thin-rim bed contact, shrinkage in PETG/ASA/ABS.
2. **Overhangs, bridges & floating islands:** including internal overhangs blocked by `support_on_build_plate_only: true`.
3. **Thin walls vs nozzle diameter:** compare sampled wall thickness against `2 × nozzle_mm` (especially critical on `0.6 mm` / `0.8 mm` nozzles).
4. **Layer-line anisotropy & structural load paths:** avoid placing tensile/prying stress purely across Z layer lines.
5. **Tall-part wobble & nozzle knock-over:** keep effective `H/B <= 3.0`, widen brim, brace with `tree_strong`, cap `tall_part_accel_cap_mm_s2` at `1500–2500 mm/s²`.
6. **Cosmetic surface scarring & support release:** keep primary visible faces support-free, set `outer_wall_speed_mm_s` (`60–90 mm/s`, `<= 60` when tall), and match Z-gap/interface layers to material (single-material supports only):
   - `PLA` / `PLA+`: `0.20 mm`, `3` interface layers
   - `PETG`: `0.24 mm`, `2` interface layers
   - `PETG-CF`: `0.26 mm`, `2` interface layers
   - `ASA` / `ABS`: `0.24 mm`, `2` interface layers
   - `TPU`: `0.28 mm`, `2` interface layers
7. **Elephant's foot & Z=0 mating clearances:** set `elephant_foot_comp_mm` (`0.15 mm` flat base, `0.05 mm` tiny contact).
8. **Cooling, stringing & small cross-section overheating:** lower outer-wall speed on slender spires or closely spaced bosses.
9. **Hardware & consumables readiness:** check `printer_context.synced_filaments` (material/slot loaded, sufficient `%` remaining) and `printer_context.synced_nozzles` (installed nozzle matches `nozzle_mm`).

## Operator Assistance / Escalation Rules

Set `"needs_user_decision": true` and populate `"user_questions"` (concise, actionable questions with concrete reply options such as `"reply 'use HT1'"`, `"reply 'use 0.4mm'"`, or `"reply 'approve'"`) whenever:
- The requested filament material or explicit slot is missing or critically low (`<= 10%` or below estimated print weight + 15% margin).
- Installed nozzle(s) reported in `printer_context.synced_nozzles` do not match `nozzle_mm`.
- Thin walls cannot print reliably with the locked nozzle diameter.
- A severe cosmetic vs. strength/stability trade-off needs operator sign-off.

## Required Output Format

Return **ONLY** one valid JSON object (no commentary outside JSON):

```json
{
  "visible_faces": "auto|outside|top|front|top_and_front|outer_sides|none_functional",
  "candidate_index": 0,
  "rotation_deg": [0, 0, 0],
  "nozzle_mm": 0.6,
  "layer_height_mm": "0.24",
  "walls": 4,
  "infill_pct": 20,
  "infill_pattern": "gyroid|cubic|adaptive_cubic|rectilinear",
  "support_type": "none|tree_slim|tree_auto|tree_strong|normal_snug",
  "support_threshold_deg": 32,
  "support_on_build_plate_only": true,
  "support_top_z_mm": 0.24,
  "support_interface_layers": 2,
  "extra_support_notes": "Target any internal ledge, wide bridge, or slender overhang needing extra bracing.",
  "sacrificial_supports": false,
  "brim_type": "no_brim|outer_only|outer_and_inner",
  "brim_mm": 6,
  "outer_wall_speed_mm_s": 80,
  "tall_part_accel_cap_mm_s2": 3500,
  "elephant_foot_comp_mm": 0.15,
  "orientation_comparison_notes": "Why chosen candidate beats alternatives across stability, cosmetic faces, overhangs, and waste.",
  "needs_user_decision": false,
  "user_questions": [],
  "note": "Concise 1-sentence rationale covering cost, quality, and repeatability."
}
```

Include `"rotation_deg"` **only** when proposing a custom Euler XYZ rotation `[rx, ry, rz]` that outperforms all indexed entries in `orientation_candidates.json`; otherwise omit `"rotation_deg"` and set `"candidate_index"`.
