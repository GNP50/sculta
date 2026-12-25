#!/usr/bin/env python3
"""Measure this checkout and write the numbers into README.md.

Sizes and the MCP schema go into the inline markers of README.md:

    <!--metric:wasm_mb-->3.07<!--/metric-->

Timings go into the table between `metrics:start` and `metrics:end`. Both binaries run
on the same machine, one after the other, so the speed-up column does not depend on how
fast that machine is. The table is rewritten only when a speed-up moves by more than
--tolerance, or when a workload or the baseline changes. Otherwise timing noise would
change the README on every push.

    python3 scripts/update_readme_metrics.py --native target/release/sculta \\
        --mcp target/release/sculta-mcp --wasm wasm/sculta.wasm \\
        --baseline /path/to/old/sculta --baseline-name v0.5.1

Needs only the standard library. The token count of the MCP schema is updated when
`tiktoken` is installed. The rows about LLMs, Blender and Apple Silicon are not touched.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BLENDER_MB = 953
START, END = "<!-- metrics:start -->", "<!-- metrics:end -->"
OK_RE = re.compile(r"^OK \[([0-9.]+)ms\]")
ROW_RE = re.compile(r"^\| (.+?) \| [0-9.]+ ms \| \*\*[0-9.]+ ms\*\* \| \*\*([0-9.]+)×\*\* \|$", re.M)

WORKLOADS = [
    ("20 lists that index another list", "script/list_indexing.sculta"),
    ("Comprehensions with maths", "script/comprehensions.sculta"),
    ("`vcolor(fn=...)` and `uv(fn=...)` on a dense sphere", "script/lambda_uv_vcolor.sculta"),
    ("Macros called in comprehensions", "script/macros.sculta"),
    ("16 cut and beveled plates in one list", "script/plates_in_list.sculta"),
    ("Assembly with gears and screws", "script/assembly.sculta"),
    ("72-hole flange", "csg/flange72_batch.sculta"),
    ("30 cuts in sequence", "csg/seq30_holes.sculta"),
    ("3,900 one-line statements", None),
]


def one_line_statements() -> str:
    lines = ["def f(a, b=2) = a*b + 1", "v0 = 1"]
    lines += [f"v{i} = f({i}, b=3) + sqrt({i}) * 2 - v{i - 1}" for i in range(1, 3900)]
    return "\n".join([*lines, "b = box(1, 1, 1)", ""])


def eval_ms(binary: Path, script: Path) -> float:
    proc = subprocess.run(
        [str(binary), "eval", "--strict", str(script)],
        capture_output=True, text=True, timeout=300, check=False,
    )
    match = OK_RE.match(proc.stdout)
    if proc.returncode != 0 or not match:
        raise SystemExit(f"{binary} failed on {script.name}:\n{proc.stdout}{proc.stderr}")
    return float(match.group(1))


def measure(native: Path, baseline: Path, reps: int) -> list[tuple[str, float, float]]:
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        generated = Path(tmp) / "statements.sculta"
        generated.write_text(one_line_statements(), encoding="utf-8")
        for name, file in WORKLOADS:
            script = ROOT / "bench" / file if file else generated
            old, new = [], []
            for _ in range(reps):
                old.append(eval_ms(baseline, script))
                new.append(eval_ms(native, script))
            rows.append((name, statistics.median(old), statistics.median(new)))
            print(f"{name}: {rows[-1][1]:.1f} -> {rows[-1][2]:.1f} ms")
    return rows


def cpu_name() -> str:
    try:
        info = Path("/proc/cpuinfo").read_text(encoding="utf-8")
        name = re.search(r"^model name\s*:\s*(.+)$", info, re.M)
        if name:
            return name.group(1).strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def table(rows: list[tuple[str, float, float]], baseline_name: str) -> str:
    lines = [
        f"| Workload | {baseline_name} | **`main`** | Speed-up |",
        "|---|---:|---:|---:|",
        *(f"| {n} | {old:.1f} ms | **{new:.1f} ms** | **{old / new:.2f}×** |" for n, old, new in rows),
        "",
        f"*Median time of `sculta eval --strict` without process start-up, on {platform.system()} "
        f"with {os.cpu_count()} cores ({cpu_name()}).*",
    ]
    return "\n".join(lines)


def table_is_current(old: str, new: str, tolerance: float) -> bool:
    before, after = dict(ROW_RE.findall(old)), dict(ROW_RE.findall(new))
    if before.keys() != after.keys() or old.strip().split("\n")[0] != new.split("\n")[0]:
        return False
    return all(abs(float(after[k]) / float(before[k]) - 1) <= tolerance for k in after)


def mcp_schema(binary: Path) -> tuple[int, int | None]:
    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
    ]
    proc = subprocess.run(
        [str(binary)], input="".join(json.dumps(r) + "\n" for r in requests),
        capture_output=True, text=True, timeout=30, check=False,
    )
    for line in proc.stdout.splitlines():
        message = json.loads(line) if line.startswith("{") else {}
        if message.get("id") == 2:
            compact = json.dumps(message["result"]["tools"], separators=(",", ":"))
            break
    else:
        raise SystemExit(f"no tools/list answer from {binary}")
    try:
        import tiktoken  # type: ignore
    except ImportError:
        return len(compact.encode()), None
    return len(compact.encode()), len(tiktoken.get_encoding("o200k_base").encode(compact))


def set_metric(text: str, key: str, value: str) -> str:
    pattern = re.compile(rf"(<!--metric:{key}-->).*?(<!--/metric-->)")
    text, count = pattern.subn(rf"\g<1>{value}\g<2>", text)
    if count == 0:
        raise SystemExit(f"README.md has no marker for {key}")
    return text


def main() -> int:
    ap = argparse.ArgumentParser(description="Update the measured numbers in README.md.")
    ap.add_argument("--native", type=Path, required=True)
    ap.add_argument("--mcp", type=Path, required=True)
    ap.add_argument("--wasm", type=Path, required=True)
    ap.add_argument("--baseline", type=Path, required=True, help="sculta binary to compare with")
    ap.add_argument("--baseline-name", required=True)
    ap.add_argument("--readme", type=Path, default=ROOT / "README.md")
    ap.add_argument("--reps", type=int, default=15)
    ap.add_argument("--tolerance", type=float, default=0.15)
    args = ap.parse_args()

    original = args.readme.read_text(encoding="utf-8")
    if original.count(START) != 1 or original.count(END) != 1:
        raise SystemExit(f"README.md needs one {START} and one {END}")

    native_mb = args.native.stat().st_size / 1e6
    wasm_mb = args.wasm.stat().st_size / 1e6
    schema_bytes, schema_tokens = mcp_schema(args.mcp)
    text = set_metric(original, "native_mb", f"{native_mb:.1f}")
    text = set_metric(text, "wasm_mb", f"{wasm_mb:.2f}")
    text = set_metric(text, "native_ratio", f"{BLENDER_MB / native_mb:.0f}")
    text = set_metric(text, "wasm_ratio", f"{BLENDER_MB / wasm_mb:.0f}")
    text = set_metric(text, "mcp_bytes", f"{schema_bytes:,}")
    if schema_tokens is not None:
        text = set_metric(text, "mcp_tokens", f"{schema_tokens:,}")

    new = table(measure(args.native, args.baseline, args.reps), args.baseline_name)
    head, rest = text.split(START)
    old, tail = rest.split(END)
    if not table_is_current(old, new, args.tolerance):
        text = f"{head}{START}\n{new}\n{END}{tail}"

    if text == original:
        print("README.md is up to date")
    else:
        args.readme.write_text(text, encoding="utf-8")
        print("README.md updated")
    return 0


if __name__ == "__main__":
    sys.exit(main())
