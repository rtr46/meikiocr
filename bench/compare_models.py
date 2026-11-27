# ./bench/compare_models.py
"""
Compare model packages side by side from bench/evaluate.py reports (docs/benchmark.md, "Upstream against the new models").

A package is a directory with detect.onnx, recognize.onnx and recognize-vertical.onnx (Hotaru's models/meiki/ layout).
Score each one with evaluate.py --out <dir>/<engine>_<device>_<package>_<set>_p<pass>.json, for example
meikiocr_cpu_upstream_real-game_p1.json. Accuracy comes from pass 1. Speed is the median time per screen over every
pass after the first, pooled: the first includes the one-off cost of each new input shape (most of all on the GPU),
and a set of a few screens is noisy, so run it several times.

    python bench/compare_models.py bench/results/seg/tmbb --package upstream=DIR --package new=DIR \
        --out bench/results/models.json

It prints Markdown tables (sizes, accuracy per engine, speed) and --out keeps only the summaries, so a report on
private screenshots can be committed without their text.
"""

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import percentile  # noqa: E402

NAME = re.compile(r"^(?P<engine>[a-z]+)_(?P<device>[a-z]+)_(?P<package>[A-Za-z0-9-]+)_(?P<set>[A-Za-z0-9-]+)_p(?P<pass>\d+)$")
FILES = {"detector": "detect.onnx", "horizontal": "recognize.onnx", "vertical": "recognize-vertical.onnx"}
ENGINES = {"meikiocr": "meikiocr", "hotaru": "Hotaru"}
# (column title, set, summary key, higher is better)
REAL = [("Games: page CER", "real-game", "page_cer", False), ("line CER", "real-game", "line_cer", False),
        ("small CER", "real-game", "line_cer_small", False), ("recall", "real-game", "det_recall", True),
        ("Desktop: page CER", "real-desktop", "page_cer", False), ("line CER", "real-desktop", "line_cer", False),
        ("small CER", "real-desktop", "line_cer_small", False), ("recall", "real-desktop", "det_recall", True)]
SYNTH = [("synth-v2: page CER", "synth-v2", "page_cer", False), ("horizontal CER", "synth-v2", "line_cer_horizontal", False),
         ("vertical CER", "synth-v2", "line_cer_vertical", False), ("small CER", "synth-v2", "line_cer_small", False),
         ("recall", "synth-v2", "det_recall", True)]


def parse_name(stem):
    """Report file stem -> (engine, device, package, set, pass), or None if it doesn't follow the naming."""
    m = NAME.match(stem)
    if not m:
        return None
    return m["engine"], m["device"], m["package"], m["set"], int(m["pass"])


def load_reports(directory):
    """{(engine, device, package, set): {pass: (summary, per-image ms)}} from the reports in directory."""
    out = {}
    for path in sorted(Path(directory).glob("*.json")):
        key = parse_name(path.stem)
        if key is None:
            continue
        with open(path, encoding="utf-8") as f:
            report = json.load(f)
        ms = [im["latency_ms"] for im in report.get("per_image", [])]
        out.setdefault(key[:4], {})[key[4]] = (report["summary"], ms)
    return out


def timed_ms(passes):
    """Per-image ms of every pass after the first (of the first if it's the only one), pooled."""
    later = [n for n in passes if n > min(passes)] or [min(passes)]
    return [ms for n in sorted(later) for ms in passes[n][1]]


def onnx_info(path):
    """(megabytes, millions of parameters) of an ONNX file; parameters are its initializers' elements."""
    import onnx  # only needed here, not by the rest of the benchmark

    model = onnx.load(str(path), load_external_data=False)
    params = 0
    for t in model.graph.initializer:
        n = 1
        for d in t.dims:
            n *= d
        params += n
    return Path(path).stat().st_size / 1e6, params / 1e6


def bold_best(values, higher):
    """Format values (None for missing) as strings, the best one bold (all ties bold; nothing bold if only one)."""
    present = [v for v in values if v is not None]
    best = (max if higher else min)(present) if len(present) > 1 else None
    out = []
    for v in values:
        if v is None:
            out.append("")
            continue
        s = f"{v:.3f}"
        out.append(f"**{s}**" if best is not None and round(v, 3) == round(best, 3) else s)
    return out


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def accuracy_table(reports, engine, device, packages, columns):
    """Rows: packages; columns: (title, set, key, higher). Uses pass 1 (accuracy doesn't depend on the pass)."""
    cols = []
    for _, set_name, key, higher in columns:
        vals = []
        for p in packages:
            passes = reports.get((engine, device, p, set_name))
            vals.append(passes[min(passes)][0].get(key) if passes else None)
        cols.append(bold_best(vals, higher))
    if not any(any(c) for c in cols):
        return None
    rows = [[p] + [c[i] for c in cols] for i, p in enumerate(packages)]
    return table([""] + [c[0] for c in columns], rows)


def speed_table(reports, packages, sets=("real-game", "real-desktop")):
    """Median ms per screen (timed_ms), one column per engine, device and set."""
    combos = sorted({(e, d) for e, d, _, s in reports if s in sets}, key=lambda c: (c[0] != "meikiocr", c[0], c[1]))
    header, cols = [""], []
    for e, d in combos:
        for s in sets:
            vals = []
            for p in packages:
                passes = reports.get((e, d, p, s))
                vals.append(percentile(timed_ms(passes), 50) if passes else None)
            if any(v is not None for v in vals):
                header.append(f"{ENGINES.get(e, e)} {d.upper()}: {s.removeprefix('real-')}")
                best = min(v for v in vals if v is not None)
                cols.append(["" if v is None else (f"**{v:.0f}**" if round(v) == round(best) else f"{v:.0f}") for v in vals])
    rows = [[p] + [c[i] for c in cols] for i, p in enumerate(packages)]
    return table(header, rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", help="Directory of evaluate.py reports named <engine>_<device>_<package>_<set>_p<pass>.json")
    ap.add_argument("--package", action="append", default=[], metavar="NAME=DIR",
                    help="A package directory (repeat; table order). Without any, packages come from the report names.")
    ap.add_argument("--out", help="Write the summaries (no per-image data) and model sizes here as JSON")
    args = ap.parse_args()

    reports = load_reports(args.results)
    if not reports:
        sys.exit(f"error: no reports named <engine>_<device>_<package>_<set>_p<pass>.json in {args.results}")
    dirs = dict(p.split("=", 1) for p in args.package)
    packages = list(dirs) or sorted({k[2] for k in reports})

    sizes = {}
    if dirs:
        rows = []
        for p in packages:
            info = {role: onnx_info(Path(dirs[p]) / f) for role, f in FILES.items()}
            sizes[p] = {role: {"mb": round(mb, 2), "params_m": round(pm, 3)} for role, (mb, pm) in info.items()}
            rows.append([p] + [f"{mb:.1f} MB, {pm:.2f} M" for mb, pm in info.values()]
                        + [f"{sum(mb for mb, _ in info.values()):.1f} MB"])
        print(table(["", "Detector", "Horizontal recognizer", "Vertical recognizer", "Total"], rows), "\n")

    for engine, device in sorted({(e, d) for e, d, _, _ in reports}, key=lambda c: (c[0] != "meikiocr", c)):
        if device != "cpu":
            continue  # accuracy is measured on the CPU; other devices only add speed
        for columns in (REAL, SYNTH):
            t = accuracy_table(reports, engine, device, packages, columns)
            if t:
                print(f"{ENGINES.get(engine, engine)}, {device.upper()}:\n\n{t}\n")
    print("Median ms per screen:\n\n" + speed_table(reports, packages))

    if args.out:
        summary = {f"{e}_{d}_{p}_{s}": {"timed_ms_p50": percentile(timed_ms(passes), 50),
                                         **{f"p{n}": v[0] for n, v in sorted(passes.items())}}
                   for (e, d, p, s), passes in sorted(reports.items()) if p in packages}
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"packages": sizes, "reports": summary}, f, indent=1)
            f.write("\n")


if __name__ == "__main__":
    main()
