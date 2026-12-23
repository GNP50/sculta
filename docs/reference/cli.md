# CLI reference (sculta and sculta)

Sculta ships two command-line executables backed by the same `sculta-lang` and `sculta-core` crates (`v0.4.7`):

- `sculta`: native Rust binary compiled from `crates/sculta-cli/src/main.rs`.
- `sculta` (alias `sculta` inside the npm package): Node.js (`>=18.0.0`) WebAssembly wrapper at `bin/sculta.mjs`.

## Subcommands

| Subcommand | Native `sculta` | WASM `sculta` | Description |
| --- | --- | --- | --- |
| `eval` | Yes | Yes | Evaluate a script from a file path or stdin (`-` or omitted), print observation, and optionally export mesh, PNG, or SVG. |
| `lint` | Yes | Yes | Evaluate a script and run deterministic Layer A craftsmanship lint + pairwise assembly contact graph. |
| `render` | Yes | Yes | Evaluate a script and render a software PNG preview (`--out preview.png` required; pass `--scene` for all parts). |
| `draw` | Yes | Yes | Evaluate a script and generate a 3-view orthographic SVG blueprint (`--out blueprint.svg` required; pass `--scene` for all parts). |
| `inspect` | Yes | No | Inspect invariants and features of a mesh or 2D profile file (`.glb`, `.gltf`, `.obj`, `.stl`, `.3mf`, `.ply`, `.off`, `.usda`, `.usdz`, `.dae`, `.amf`, `.x3d`, `.wrl`, `.fbx`, `.vox`, `.dxf`, `.svg`). |
| `convert` | Yes | No | Convert 3D/2D files and `.sculta` scripts across 20 formats with unit scaling, axis conversion, 2D↔3D extrude/section, voxelization, ASCII/binary encoding, pivot/smoothing, and multi-part preservation (use `sculta-cad convert` when input is `.step`/`.stp`). |
| `spec` | Yes | Yes | Print the compiled `Sculta-Pipe` or `Sculta-DSL` specification, a progressive `--topic` spec, or the `--gbnf` grammar. |
| `mcp` | Separate binary (`sculta-mcp`) | Yes (`sculta mcp` / `sculta-mcp`) | Start the stdio JSON-RPC 2.0 MCP server. |
| `version` / `--version` / `-V` | Yes | Yes | Print the CLI version string (`sculta 0.4.7`). |
| `help` / `--help` / `-h` | Yes | Yes | Print usage summary. |

Run `sculta help <subcommand>` or `sculta <subcommand> --help` (also `-h`) for focused usage.
Use `--` before filenames that start with a dash. For example, `sculta eval -- --help` reads a file named `--help`.
Run `sculta spec` for the language reference.

## `eval` options

| Flag | Default | Native `sculta` | WASM `sculta` | Behavior |
| --- | --- | --- | --- | --- |
| `--dialect`, `-d <pipe\|compact>` | `pipe` | Yes | Yes | Select `Sculta-Pipe` (`pipe`) or `Sculta-DSL` (`compact`). |
| `--unit`, `-u <m\|cm\|mm\|um\|in\|ft>` | `m` | Yes | Yes | Set initial scene model unit before evaluating script. |
| `--strict` | Enabled | Yes | Yes | Enforce watertightness, zero non-manifold edges, finite vertices, and non-degenerate volume. |
| `--no-strict` | Disabled | Yes | Yes | Disable strict invariant rejection and exit code `3`. |
| `--critique` | Disabled | Yes | Yes | Append deterministic craftsmanship lint & assembly contact diagnostics. |
| `--profile <general\|mechanical\|print>` | `general` | Yes | Yes (`>=0.4.8`) | Select lint threshold profile (`general`, `mechanical`, or `print`) for `lint` and `eval --critique`. |
| `--json` | Disabled | Yes | Yes | Print full `Observation` JSON to stdout instead of compact text. |
| `--pivot <origin\|center\|base>` | `origin` | Yes | Yes | Default glTF node origin for every part (`.glb`/`.blend`): geometry is written relative to the pivot and the node is translated to it, so world placement is unchanged. `base` is the bottom centre engines expect. A script `pivot(...)` statement or `part \| pivot(...)` overrides it. Part pivots disable mesh deduplication. [Group origins](language-and-formats.md#group-origins-in-scene-glbs) are independent. |
| `--smooth <deg>` | `35` | Yes | Yes | Auto-smooth angle for parts that never call `smooth()` / `flat()` (`0` = flat). A script `smooth(...)` / `flat()` statement overrides it. |
| `--scene` | Disabled | Yes | Yes | Export/render/draw ALL named parts together (`.glb`/`.blend` nodes, multi-object `.obj`/`.3mf`, multi-solid `.step`, combined `.stl`, and full-scene `.png`/`.svg`). Without `--scene`, only the last-modified part exports (a stderr `NOTE:` warns when `parts > 1`). |
| `--out`, `-o <path>` | None | Yes | Yes | Export mesh (`.glb`, `.obj`, `.stl`, `.3mf`, `.step`, `.blend` via Blender bridge). |
| `--render <path.png>` | None | Yes | Yes | Render PNG preview alongside `eval`. |
| `--view <view>` | `quad` | Yes | Yes | Camera view for `--render` / `render`: `quad`, `front`, `back`, `right`, `left`, `top`, `iso`. |
| `--size <px>` | `512` | Yes | Yes | Output PNG dimension in pixels (`quad` renders 4-view preview at `size`). |
| `--draw <path.svg>` | None | Yes | Yes | Emit 3-view orthographic SVG engineering drawing. |
| `[file\|-]` | stdin | Yes | Yes | Script file path; reads stdin when omitted or `-`. |

## `render`, `draw`, and `spec` options

### `render`

The default `quad` shows front, right, top and isometric views. When a projected bounding box is more than 8 times as wide as it is tall or vice versa, that panel switches to an alternate isometric view (`ISO-B`, `ISO-L`, then `ISO-F` in panel order). To inspect a thin edge directly, request a single view such as `--view front`.

- Native: `sculta render [--dialect pipe|compact] [--unit m|cm|mm|um|in|ft] [--scene] [--view quad|front|back|right|left|top|iso] [--size 512] --out preview.png [file|-]`
- Native explicit camera: `sculta render --camera frame.json --out preview.png scene.sculta`.
  One file describes one frame, e.g.
  `{"eye":[3,-4,2],"target":[0,0,0],"up":[0,0,1],"width":800,"height":600,"ortho_height":4}`.
  Vectors use Sculta scene units and axes (Z up). Supply exactly one vertical projection
  parameter: `ortho_height` in scene units or `fov_y_degrees` between 0 and 180.
  Each image dimension accepts 1 through 2048 pixels. The near plane is 0.0001 times
  the eye-to-target distance. These frames can be stored in a list for a camera path.
- WASM: `sculta render [--dialect pipe|compact] [--unit m|cm|mm|um|in|ft] [--scene] [--view quad|front|back|right|left|top|iso] [--size 512] --out preview.png [file|-]`

### `draw`

- Native: `sculta draw [--dialect pipe|compact] [--unit m|cm|mm|um|in|ft] [--scene] --out blueprint.svg [file|-]`
- WASM: `sculta draw [--dialect pipe|compact] [--unit m|cm|mm|um|in|ft] [--scene] --out blueprint.svg [file|-]`

### `convert`

Convert 3D/2D assets and `.sculta` scripts across 20 formats:
- **Import (`sculta convert`):** `.glb`, `.gltf`, `.obj`, `.stl`, `.3mf`, `.ply`, `.off`, `.usda`, `.usdz`, `.dae`, `.amf`, `.x3d`, `.wrl`, `.fbx`, `.vox`, `.dxf` (2D extrude), `.svg` (2D extrude), `.sculta` (script), and `.blend` (via local Blender bridge). For `.step`/`.stp` inputs, use `sculta-cad convert`.
- **Export:** `.glb`, `.gltf`, `.obj`, `.stl` (binary or `--ascii`), `.3mf`, `.ply` (binary LE or `--ascii`), `.off`, `.usda`, `.usdz`, `.dae`, `.amf`, `.x3d`, `.wrl`, `.vox`, `.dxf` (3D `3DFACE` or 2D `--section`), `.step`/`.stp`, `.svg` (3-view blueprint or 2D `--section`), `.png`, and `.blend`/`.fbx` (via local Blender bridge).

- Positional: `sculta convert [OPTIONS] <input> <output>`
- Multi-output single pass: `sculta convert [OPTIONS] <input> -o a.glb,b.usdz,c.step,preview.png`
- STEP CAD input: `sculta-cad convert [OPTIONS] <input.step> <output> | -o a.glb,b.3mf,cut.dxf`
- Options:
  - `--from <fmt>` / `--to <fmt>`: explicit format override (inferred from file extensions by default; accepts `sculta` for scripts).
  - `--dialect <pipe|compact>`: script dialect when converting `.sculta` inputs (default `pipe`).
  - `--from-unit <m|cm|mm|um|in|ft>` and `--to-unit` / `--unit` / `-u <m|cm|mm|um|in|ft>`: unit scaling and metadata tagging (defaults to file unit for `.glb`/`.gltf`, `.3mf`, `.usda`/`.usdz`, `.dae`, `.amf`, `.fbx`, and `.step`).
  - `--from-up <auto|y|z>` and `--to-up <auto|y|z>`: coordinate up-axis conversion (`auto` follows Y-up for glTF/GLB/USD/X3D/VRML/FBX/Blend and Z-up for CAD/mesh formats).
  - `--merge`: merge multi-part inputs into a single mesh (default preserves named parts and groups).
  - `--repair`: run topology-preserving mesh healing (`repair_mesh` — vertex welding, degenerate/duplicate cleanup, boundary T-junction splitting, non-manifold pruning, winding propagation & hole capping) on imported meshes before exporting.
  - `--ascii` / `--binary`: select ASCII or binary encoding for `.stl` and `.ply` outputs (default binary).
  - `--extrude <depth>`: extrusion height along Z when importing 2D `.dxf` or `.svg` profiles (default `1.0`, automatic hole nesting).
  - `--section <z>`: slice 3D mesh at elevation `z` and write 2D cross-section cut paths to `.dxf` (`LWPOLYLINE`) or `.svg`.
  - `--voxel-res <4..=128>`: longest-axis voxel resolution when exporting `.vox` (default `32`).
  - `--pivot <origin|center|base>` and `--smooth <deg>`: glTF/GLB/Blend/FBX node pivot and auto-smooth angle (`0` = flat).
  - `--size <px>` and `--view <quad|front|back|right|left|top|iso>`: preview options when writing `.png`.
  - `--json`: emit a machine-readable JSON conversion report to stdout.

### `spec`

- Both CLIs: `spec [--dialect pipe|compact] [--topic <deform|curves|uv|normals|remesh|scene|stdlib|limits>] [--gbnf]` (also accepts topic as a positional argument, e.g. `sculta spec stdlib`).
- Preview render mode flag on `eval`/`render`/`lint`/`draw`: `--mode shaded|section|wire|scale` (`section` = mid-plane cutaway with hatched cap; `wire` = clay + full mesh edge overlay; `scale` = orthographic ruler ticks + scale bar); pass `--aa` for opt-in 2x supersampled antialiasing on PNG previews.

### `doctor`

- `sculta doctor [--json]`: offline environment self-check reporting CLI version/platform, bundled `wasm/sculta.wasm` status, optional `node`/`npm` versions, and `SCULTA_MCP_ROOT` validation (using the same root rules as `sculta-mcp`). Missing optional tools are informational; an invalid `SCULTA_MCP_ROOT` reports an error and exits `1`.

## Threads

Parts of a script that do not depend on each other are computed in parallel, on one thread per core. So are the items of a list or comprehension, the corners of `uv(fn=...)` and `vcolor(fn=...)`, and the triangles of large booleans and exports. Results, warnings and errors are the same as in order. `SCULTA_THREADS=N` sets the number of threads for every native binary; `SCULTA_THREADS=1` turns this off. `eval` handles a script in order when it uses in-memory assets, sets `chord_tol`, or for the part that follows an `include`.

## Exit codes

| Code | Meaning |
| --- | --- |
| `0` | Evaluation and all requested exports/renders succeeded. |
| `1` | Script syntax/evaluation error, export error, or file I/O error. |
| `2` | Invalid CLI argument, missing required flag value, or unknown subcommand. |
| `3` | Strict manifold/invariant check failed (`--strict` auto-rollback or `obs.ok == false`, e.g. `WT!=ok`, `NM>0`, self-intersection). |

## Lint codes

`sculta lint`, `eval --critique`, MCP `inspect({ lint: true })` and JS `session.lint()` report these codes.
Thresholds appear in the order `general` (default), `mechanical` and `print`. Select a profile with `--profile`.

Even a clean `sculta lint --profile print` report can miss an unsupported shelf.
Use the opt-in native Rust addon [`sculta-print`](../../contribute/sculta-print.md) (`cargo build --release -p sculta-print`, separate from the `sculta-3d` npm package) — e.g. `sculta-print check part.sculta` — to check overhangs, bridges, cantilevers and bed adhesion.

| Code | Severity | Reported when |
| --- | --- | --- |
| `INVALID_SOLID` | warn | The part is open or non-manifold, has inconsistent winding or non-finite vertices, or has negligible volume. Lint skips the other per-part checks. |
| `FLOATING_SHELL` | warn | A part has more disconnected bodies than expected. Lint allows one body per placement, including copies in linear and radial patterns with `union=false`. It excludes sealed cavities and exempts parts made entirely of `text3d`. |
| `DEGENERATE_FACES` | warn | More than 0.5% of the part's faces are slivers (all profiles). |
| `THIN_WALL` | warn | The wall thickness estimate `2 * volume / area` is under 0.5% / 0.5% / 1% of the bounding box diagonal. |
| `EXTREME_ASPECT` | warn | The longest bounding box side divided by the shortest exceeds 45 / 25 / 20. For sheets (middle side at least 3 times the shortest), the limits are 200 / 100 / 80. |
| `RAW_BOX` | info | With `--raw-box`, the only object has 8 vertices and 6 faces. |
| `OVERLAPPING_SHELLS` | warn | Shells of one valid part, or of an instance prototype, pass through each other. |
| `SELF_INTERSECTION` | warn | Faces of one shell pass through each other. |
| `PART_INTERSECTION` | warn | Two parts interpenetrate (contact kind `INTERSECTING`). |
| `GRAZING_GAP` | warn | Two parts do not touch but are closer than 0.03% / 0.05% / 0.05% of the diagonal of their joint bbox, or than `--contact-tolerance LEN` when given (contact kind `NEAR_GAP`). |
| `CONTACT_CHECK_INCOMPLETE` | warn | More than 4,096 candidate pairs need contact checks. The warning on `scene` reports how many were checked and skipped. “At least” marks a lower bound when counting stops early. With `--report-disjoint`, every pair counts and the total is exact. |
| `SCULTA_BOOLEAN_APPROXIMATE` | warn | A Boolean operation in the scene history used a shifted tool. The shift distance does not bound the error in the result. Reported on `scene`. |
| `SUBSURF_SEAM_WRINKLE` | warn | Uncreased `subsurf()` created a ring of new sharp convex ridges (`>15°`) along a concave seam (e.g. after `add()`). Pass `crease=true` or `crease=20` to keep boolean seams clean. Reported on `scene`. |
| `EMPTY_SCENE` | warn | The scene has no part or instance to check. `eval --critique` omits this warning because the observation already says `parts=0`. |

## Environment variables

| Variable | Surface | Default | Effect |
| --- | --- | --- | --- |
| `BLENDER_BIN` | Native `sculta`/`sculta-mcp` and Node `sculta`/`sculta-mcp` | `blender` on `PATH` (or macOS `/Applications/Blender.app/Contents/MacOS/Blender`) | Path to local Blender binary invoked when exporting `.blend`. |
| `SCULTA_BIN` | `sandbox/sculta.py` | Auto-discovered | Explicit path to static `sculta` binary in air-gapped Python sandboxes. |

## Native vs WASM parity matrix

| Capability | Native `sculta` | WASM `sculta` | Notes |
| --- | --- | --- | --- |
| `Sculta-Pipe` and `Sculta-DSL` evaluation | Yes | Yes | Identical `sculta-lang` and `sculta-core` code. |
| In-script `units("mm")` declaration | Yes | Yes | Portable across every runtime surface. |
| CLI `--unit` / `-u` flag | Yes | Yes | Sets initial unit before evaluating the script. |
| CLI `--view` single-angle PNG flag | Yes | Yes | Both CLIs support `quad`, `front`, `back`, `right`, `left`, `top`, `iso`. |
| `.glb`, `.step`, `.3mf`, `.stl`, `.obj`, `.png`, `.svg` | Yes | Yes | Identical exporters and software rasterizer. |
| `.blend` stock-Blender bridge export | Yes | Yes (Node CLI/MCP) | Uses local Blender (`BLENDER_BIN` or `blender` on `PATH`). |
| Built-in `mcp` subcommand | Separate binary (`sculta-mcp`) | Yes (`sculta mcp`) | Native builds separate `sculta` and `sculta-mcp` binaries. |
