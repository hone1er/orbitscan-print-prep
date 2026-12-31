# Security Policy

- **Loopback by default:** `server.py` binds strictly to `127.0.0.1:8565`.
- **No arbitrary code execution:** Optional slicer CLI dry-run allows only fixed, locally installed `BambuStudio`, `OrcaSlicer`, or `PrusaSlicer` binaries via `shell=False` — never arbitrary executable paths over HTTP.
- **Path confinement:** All staged meshes, `.3mf` packages, previews, and reports are symlink-checked and strictly confined inside `PRINT_PREP_JOBS_DIR`.
- **Opt-in AI advisor:** Disabled unless `ORBITSCAN_PRINT_PREP_ALLOW_AGENT=1` or an explicit API key is supplied; Google Gemini requests stay pinned to `https://generativelanguage.googleapis.com/v1beta`. All AI-returned numbers and enums are strictly clamped before simulation verifies them.
- **Zero secret echoing:** API keys and tokens are never logged, stored in job reports, or echoed in API responses.
