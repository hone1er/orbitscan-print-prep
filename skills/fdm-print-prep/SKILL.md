---
name: fdm-print-prep
description: Engineering playbook for orienting FDM 3D-printed parts, choosing nozzle/layer/wall/infill/support settings, and exporting repeatable Bambu Studio / OrcaSlicer .3mf files that balance low cost, high quality, and consistent reliability.
---

# FDM Print Prep, Orientation & Support Skill

You are preparing a calibrated 3D part (`.stl`/`.3mf`) for **repeatable, low-cost, high-quality FDM printing** and exporting a slicer-ready `.3mf` project.

## Staged Workspace Files

Inspect any of the files staged in your current working directory (when available):
- `input_part.stl` — original calibrated mesh geometry.
- `orientation_preview.png` — 4-panel visual render of the baseline top orientation (check overhangs, visible faces, tall aspect ratio, and support footprint).
- `orientation_candidates.json` — scored candidate orientations with `extents_mm`, `bed_contact_mm2`, `height_to_base_ratio`, `wobble_risk`, `overhang_45_pct`, `overhang_60_pct`, `cosmetic_support_pct`, `support_waste_pct`, and `floating_islands`.
- `part_context.json` — printer preset, inherited filament details (`material`, `filament_name`, `filament_id`, `color_hex`, temps), quality goal, install notes, and baseline simulation checks.
- `reference_photo_*.jpg` (optional) — real-world photos of the scanned part to help identify cosmetic/installed faces and load-bearing features.

## Core Optimization Mandate: Low Cost × High Quality × Repeatability

Always optimize all three axes together rather than blindly maxing out settings:

### 1. Low Cost (Material & Print Time)
- Target **support filament share `< 20%`** (avoid orientations that raise support waste above 28%).
- Do **not** over-specify infill:
  - Enclosures, covers, bezels, cosmetic parts: `15–20%` `gyroid` or `adaptive_cubic`.
  - Load-bearing brackets, clamps, mounts: `30–40%` `cubic` (or `gyroid` for TPU).
- Choose **nozzle diameter** intentionally:
  - `0.4 mm` — default best balance of detail, speed, and repeatability.
  - `0.6 mm` — choose for bulky structural parts `> 120 mm` without fine text, embossing, or thin `< 1.2 mm` snap features (cuts print time ~35–45% while increasing layer adhesion).
  - `0.2 mm` — choose only when notes or geometry call out micro features, miniature gears, or crisp small text `< 0.8 mm`.

### 2. High Quality (Surface Finish & Support Release)
- Keep **primary visible/cosmetic faces** off supports (`cosmetic_support_pct <= 1%`). Orient visible faces upward or vertical wherever possible.
- Prefer **`support_on_build_plate_only: true`** whenever internal cavities/holes bridge cleanly so internal channels stay scar-free.
- Tune **material-specific support release gap** (`support_top_z_mm`) and `support_interface_layers`:
  - `PLA` / `PLA+`: `0.20 mm`, `3` interface layers
  - `PETG`: `0.24 mm`, `2` interface layers
  - `PETG-CF`: `0.26 mm`, `2` interface layers
  - `ASA` / `ABS`: `0.24 mm`, `2` interface layers
  - `TPU`: `0.28 mm`, `2` interface layers
- Set `outer_wall_speed_mm_s`:
  - `60–90 mm/s` for crisp matte/gloss consistency on cosmetic outer faces.
  - `<= 60 mm/s` for tall or narrow parts to prevent ringing and layer shift.
- Keep `elephant_foot_comp_mm` around `0.15 mm` for flat-seated parts (`0.05 mm` if bed contact is tiny).

### 3. Repeatability (Strength, Stability & First-Try Success)
- **Bed Stability / Anti-Wobble:** Keep effective `height_to_base_ratio <= 3.0`. If a part must stand taller:
  - Add `6–10 mm` outer brim (`brim_mm`).
  - Upgrade supports to `tree_strong` with `support_threshold_deg: 32` for lateral bracing.
  - Cap `tall_part_accel_cap_mm_s2` at `1500–2500 mm/s²` (default `5000` for squat stable parts, `3500` for moderate height).
- **Layer-Bonding Strength:** Orient clamps, tabs, bolt bosses, and snap-fits so tensile/bending loads run along **XY perimeters**, not across Z layer lines.
- **Wall Thickness:** Ensure shells are at least `2× nozzle_mm` (`walls: 4` default for functional durability, `5` for structural/mounted/bolted parts, `3` for light drafts).
- **Overhangs & Islands:**
  - `none` only when `overhang_45_pct < 1.5%` and `floating_islands == 0`.
  - `tree_slim` when support waste is high or fine cosmetic contact matters.
  - `tree_auto` for balanced general overhangs `> 12%`.
  - `normal_snug` for crisp flat horizontal ledges where tree trunks would waste filament.
  - `tree_strong` for tall/heavy elevated masses needing lateral stability.

## Required Output Format

Return **ONLY** one valid JSON object (no markdown fences, no commentary outside JSON):

```json
{
  "visible_faces": "auto|top|front|top_and_front|outer_sides|none_functional",
  "candidate_index": 0,
  "rotation_deg": [0, 0, 0],
  "nozzle_mm": 0.4,
  "layer_height_mm": "0.16",
  "walls": 4,
  "infill_pct": 20,
  "infill_pattern": "gyroid|cubic|adaptive_cubic|rectilinear",
  "support_type": "none|tree_slim|tree_auto|tree_strong|normal_snug",
  "support_threshold_deg": 32,
  "support_on_build_plate_only": true,
  "support_top_z_mm": 0.24,
  "support_interface_layers": 2,
  "brim_mm": 4,
  "outer_wall_speed_mm_s": 80,
  "tall_part_accel_cap_mm_s2": 3500,
  "elephant_foot_comp_mm": 0.15,
  "note": "Concise 1-sentence rationale covering cost, quality, and repeatability."
}
```

Include `"rotation_deg"` **only** when proposing a custom Euler XYZ rotation `[rx, ry, rz]` that outperforms all indexed entries in `orientation_candidates.json`; otherwise omit `"rotation_deg"` and set `"candidate_index"`.
