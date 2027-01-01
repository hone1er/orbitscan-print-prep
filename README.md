# OrbitScan Print Prep, Orientation & Simulation

Standalone **and** [OrbitScan Studio](https://github.com/hone1er/orbitscan-studio) extension (`AGPL-3.0-or-later`) that takes a 3D mesh (`.stl`, `.3mf`, `.obj`), evaluates candidate build orientations, protects visible cosmetic surfaces from support scars, stabilizes tall parts against wobble, recommends slicer settings (walls, infill pattern/density, layer height, tree/snug supports, brim, upper-Z acceleration cap), and simulates layer-by-layer printability before handing the oriented `.3mf` and tuned parameters to downstream extensions such as **Bambu Studio & Slicer Connector**.

## Quick Start

```bash
git clone https://github.com/hone1er/orbitscan-print-prep.git
cd orbitscan-print-prep
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
python server.py
```

Open **`http://127.0.0.1:8565`** for standalone status and manual upload, or add it to **OrbitScan Studio**:

1. Start `python server.py` (port `8565`).
2. In **OrbitScan Studio → 4. Extensions → Extension Store**, click **+ Add Extension** on **Print Prep, Orientation & Simulation** (or enter `http://127.0.0.1:8565`).
3. Use the **🧭 Print Prep → 🖨️ Bambu Auto-Print** pipeline template (triggered `on_cad_complete`) so CAD deliveries are automatically oriented, simulated, verified, and handed off to `bambu-studio` with mapped settings.

## What It Does

- **Multi-objective orientation (`orientation_engine.py`):** Evaluates 6 cardinal axes, top large planar/convex-hull support faces, and cosmetic-avoidance 30°/45° tilts — scoring cosmetic-face support exposure (`cosmetic_support_pct`), tall-part anti-wobble stability (`height / min_base_width`, CoM containment, `wobble_risk`), overhang/support waste (`support_waste_pct`), Z height, and build-plate fit. Exports `<part>_oriented.stl` and `<part>_print_ready.3mf`.
- **Physics-based slicer advisor (`slicer_advisor.py`):** Computes `layer_height_mm`, `walls` (2–6), `infill_pattern`, `infill_pct`, `support_type` (`none`, `tree_slim`, `tree_auto`, `tree_strong`, `normal_snug`), `brim_mm` (0–10), speeds, and tall-part acceleration caps, plus iterative auto-tuning from simulation feedback.
- **Easy-release supports (`support_materials.py`):** With **Second Material for Supports** on, the support layers that touch the part print in a material that does not weld to it: PETG under a PLA part, PLA under a PETG part, or a Support for PLA/PETG spool. Contact is then made with no gap, using the values Bambu Studio itself recommends for the pair. The rest of the support stays in the part's material unless the other one is clearly cheaper. It is off by default and never picks a material you did not allow.
- **Stabilizers (`sacrificial_supports.py`):** A tall part on easy-release supports gets break-away fins in its own material, placed behind the visible side and sized for a printer that rocks a lot, so the part still stands if the supports let go.
- **Time, cost and layer steps:** The best orientations are really sliced and compared by print time, filament cost and how much of the visible side would show layer steps.
- **Offline print simulator (`print_simulator.py`):** Slices the oriented mesh into up to 64 adaptive horizontal layers to check mid-print cumulative CoM stability vs. bed+brim hull, overhang jumps, floating islands, thin walls vs. nozzle width, filament grams, support waste %, and print time (`PASS` / `WARN` / `FAIL`). Optionally runs an allowlisted local slicer CLI (`BambuStudio`, `OrcaSlicer`, `PrusaSlicer`, `shell=False`) for dry-run slicing verification.
- **AI workflow advisor (`agent_advisor.py`):** Supports `agent_mode` (`inherit_studio`, `custom_override`, `deterministic_only`). When launched from OrbitScan Studio on loopback, `inherit_studio` and `custom_override` call Studio's scoped `POST /api/extensions/internal/agent-advise` proxy using a short-lived `X-OrbitScan-Advisor-Token` — **zero raw API keys are ever passed to this extension**. Standalone runs fall back to opt-in env vars (`ORBITSCAN_PRINT_PREP_ALLOW_AGENT=1` + Gemini pinned to `generativelanguage.googleapis.com/v1beta`, OpenAI, Anthropic, or Ollama). All AI suggestions are strictly clamped before simulation verifies them.
- **Preview sheet (`preview_renderer.py`):** Generates a 4-panel dark-mode `orientation_preview.png` marking bed contact (green), overhangs/supports (amber/red), and protected visible faces (cyan).
- **Pipeline gate safety:** Returns `waiting_input` with `open_questions` whenever final simulation verdict is `FAIL` (or `WARN` when `pause_on_warn` is enabled) so downstream auto-print pipelines never heat a printer on an unverified orientation.

## Printing by hand

You do not need another extension to print. Every finished job has a `<part>_print_ready.3mf` with a download button in Studio. Open it in the slicer named there (Bambu Studio, or OrcaSlicer if that made the file) and the printer, nozzle, filament, plate, layer height, walls, infill, supports, brim and orientation are already set; check the preview, choose the spool and print. With two materials, match each filament in the file to its spool when you press Print. Studio does not start two-material prints itself, because it can only choose one spool.

The settings list next to the button is read from the file itself. Full settings need Bambu Studio or OrcaSlicer installed on the computer that runs Print Prep, and a Bambu Lab printer choice. Otherwise the file holds only the oriented part, the job says so, and the list tells you what to enter. Jobs and their files stay available after a restart.

## Extension HTTP Endpoints

| Endpoint | Purpose |
| --- | --- |
| `GET /manifest.json` | OrbitScan Studio metadata, pipeline `inputs`/`outputs`/`events`, and UI fields |
| `GET /status` | Health, detected allowlisted slicers, and AI advisor status |
| `POST /run` | Intake scan/CAD mesh + metadata + optional `reference_photos` / `upstream` / `artifacts_in` |
| `GET /jobs`, `GET /jobs/{job_id}` | List or inspect jobs, simulation checks, outputs, and artifacts |
| `POST /jobs/{job_id}/reply` | Approve a paused job or supply adjustment hints to re-simulate |
| `GET /jobs/{job_id}/artifacts/{name}` | Safely stream `<part>_print_ready.3mf`, `<part>_oriented.stl`, `<part>_orientation_preview.png`, `<part>_print_plan.json`, `<part>_simulation_report.json` |

## License

GNU Affero General Public License v3.0 (`AGPL-3.0-or-later`). See [LICENSE](LICENSE).
