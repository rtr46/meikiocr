# ./training/det/train.py
"""
Train (or fine-tune) the segmentation text detector.

    .venv-train/Scripts/python training/det/train.py --name run1 --iters 20000
    .venv-train/Scripts/python training/det/train.py --name ft --init training/runs/run1/best.pt --iters 10000 \
        --lr 3e-4 --art-ratio 0.3 --icon-ratio 0.4 --styled-ratio 0.3 --pseudo-dir training/pseudo/games \
        --extra-val bench/data/det-val-art --extra-val bench/data/det-val-ui

Training crops come from synthetic screens rendered on the fly (tools/synth/screens.py; --art-ratio,
--icon-ratio and --styled-ratio add game-art backgrounds, UI icon rows and game lettering) and, with
--pseudo-dir, from teacher-labeled real screenshots (training/pseudo_label.py).

Validation sets are fixed screens on disk (--val-data, default tools/synth/screens.py --seed 1000, plus
any --extra-val, which may be pseudo-labeled), scored the way the pipeline reads: meikiocr's input
sizing, _boxes_from_text_map and _suppress_contained_boxes, then line boxes matched at IoU 0.5
(precision / recall / F1, recall by text size and orientation). With --extra-val, "f1" is the mean F1
over all the sets and each set's own numbers are logged with its name as prefix.

The prediction previews are real screenshots: --previews of them, taken in turn from the
hand-labelled sets in --preview-data (by default the benchmark's real sets that exist). They're for
watching only: no real screenshot is scored into "f1" or picks best.pt, so the benchmark sets stay
unfitted. Without any real set, the previews are synthetic screens and the synthetic set's worst, as
before. (Its worst tends to be a near-empty screen with two 9 px labels, so it isn't shown beside real
ones; the breakdown lists the worst synthetic screens.) Outputs go to
training/runs/<name>/: log.txt, metrics.jsonl, previews/, last.pt, best.pt (by "f1"). Progress shows in
a live terminal panel; for charts and the prediction previews run `python training/watch.py` (see
docs/training.md).
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT))

from data import ScreenDataset, ScreenSampler  # noqa: E402
from diagnostics import ValStats, analyze, pick_preview_items, pick_real_previews, render_preview  # noqa: E402
from loss import kernel_loss  # noqa: E402
from metrics import drop_ignored, match_boxes  # noqa: E402
from model import TextDetector  # noqa: E402
from monitor import RunMonitor  # noqa: E402
from pseudo_label import imread, load_pseudo  # noqa: E402

from meikiocr.ocr import _boxes_from_text_map, _seg_input_size, _suppress_contained_boxes  # noqa: E402

VAL_COLUMNS = ["precision", "recall", "f1", "recall_small", "recall_medium", "recall_large", "recall_vertical",
               "fn", "fp", "ms_per_image"]
# hand-labelled real screenshots previewed by default (display only), games first
PREVIEW_SETS = [ROOT / "bench" / "data" / s for s in ("real-heldout", "real-desktop", "real-heldout-taiko", "real-game")]


def load_val(data_dir):
    """[(image path, lines, ignore boxes)]: synthetic screens and hand-labelled screenshots (the "image"
    beside the JSON) or teacher pseudo-labels (training/pseudo_label.py: "image_path" and "ignore")."""
    items = []
    for js in sorted(Path(data_dir).glob("*.json")):
        gt = json.loads(js.read_text(encoding="utf-8"))
        path = (Path(gt["image_path"]) if gt.get("image_path")
                else js.parent / gt["image"] if gt.get("image") else js.with_suffix(".png"))
        for l in gt["lines"]:  # pseudo-labels carry no text size: use the box's thickness
            x1, y1, x2, y2 = l["bbox"]
            l.setdefault("size", min(x2 - x1, y2 - y1))
        items.append((path, gt["lines"], gt.get("ignore", [])))
    return items



@torch.no_grad()
def detect(model, image, max_side, conf_threshold=0.5):
    """The pipeline's detection path, in PyTorch: returns ([{'bbox', 'conf'}] in image pixels, probability map)."""
    h, w = image.shape[:2]
    iw, ih = _seg_input_size(w, h, max_side)
    x = cv2.resize(image, (iw, ih), interpolation=cv2.INTER_AREA if iw < w else cv2.INTER_LINEAR)
    x = torch.from_numpy(x.transpose(2, 0, 1)).float().div(255).unsqueeze(0).cuda()
    prob = model(x)[0, 0].float().cpu().numpy()
    boxes = _boxes_from_text_map(prob, w / prob.shape[1], h / prob.shape[0], w, h, conf_threshold)
    return _suppress_contained_boxes(boxes), prob


def evaluate(model, items, max_side, preview=(), preview_dir=None, it=0, progress=None, real_previews=()):
    """Scores the val set. With a preview_dir, also renders the items whose index is in preview, then the
    real_previews ([(set name, item)], rendered but not scored into the result), then, without real
    previews, the worst-scoring image. ms_per_image counts detection only, not image loading or scoring."""
    model.eval()
    stats, previews, by_name = ValStats(), [], {}
    t, det_time = time.perf_counter(), 0.0

    def save_preview(path, lines, image, pred, prob, matched, tag, ignore=(), source=None):
        a = analyze(lines, pred, matched)
        where = f"{source}/{path.stem}" if source else path.stem
        label = f"iter {it}  {where} ({tag})  TP {a['tp']}  missed {a['fn']}  false+ {a['fp']}  F1 {a['f1']:.3f}"
        name = f"iter_{it:06d}_{len(previews)}_{path.stem}.jpg"
        cv2.imwrite(str(preview_dir / name), render_preview(image, prob, lines, pred, matched, label, ignore=ignore),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
        previews.append({"file": name, "image": path.stem, "tag": tag, "f1": round(a["f1"], 4)}
                        | ({"set": source} if source else {}))

    for i, (path, lines, ignore) in enumerate(items):
        image = imread(path)
        td = time.perf_counter()
        pred, prob = detect(model, image, max_side)
        det_time += time.perf_counter() - td
        pred = drop_ignored(pred, ignore)
        matched = match_boxes([l["bbox"] for l in lines], [p["bbox"] for p in pred], 0.5)
        stats.add(path.stem, analyze(lines, pred, matched))
        by_name[path.stem] = i
        if preview_dir is not None and i in preview:
            save_preview(path, lines, image, pred, prob, matched, "fixed")
        if progress and (i % 10 == 0 or i == len(items) - 1):
            progress(i + 1, len(items))
    out = stats.summarize()
    out["ms_per_image"] = det_time * 1000 / max(1, len(items))
    if preview_dir is not None:
        for source, (path, lines, ignore) in real_previews:
            image = imread(path)
            pred, prob = detect(model, image, max_side)
            pred = drop_ignored(pred, ignore)
            matched = match_boxes([l["bbox"] for l in lines], [p["bbox"] for p in pred], 0.5)
            save_preview(path, lines, image, pred, prob, matched, "real", ignore, source)
    if preview_dir is not None and out["worst"] and not real_previews:
        path, lines, ignore = items[by_name[out["worst"][0]["image"]]]
        image = imread(path)
        pred, prob = detect(model, image, max_side)
        pred = drop_ignored(pred, ignore)
        matched = match_boxes([l["bbox"] for l in lines], [p["bbox"] for p in pred], 0.5)
        save_preview(path, lines, image, pred, prob, matched, "worst", ignore)
    out["previews"] = previews
    out["seconds"] = time.perf_counter() - t
    model.train()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--variant", choices=["large", "small"], default="small", help="MobileNetV3 backbone")
    ap.add_argument("--stride", type=int, choices=[2, 4], default=2)
    ap.add_argument("--crop", type=int, default=640)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--iters", type=int, default=20000)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--val-data", default=str(ROOT / "bench" / "data" / "det-val"))
    ap.add_argument("--val-every", type=int, default=2000)
    ap.add_argument("--val-max-side", type=int, default=1600)
    ap.add_argument("--art-ratio", type=float, default=0.0,
                    help="share of synthetic screens on procedural game-art backgrounds (hard negatives)")
    ap.add_argument("--icon-ratio", type=float, default=0.0, help="share of synthetic screens with UI icon rows (not text)")
    ap.add_argument("--tight-ratio", type=float, default=0.0,
                    help="share of synthetic text blocks whose rows almost touch (dense dialogue)")
    ap.add_argument("--spaced-ratio", type=float, default=0.0,
                    help="share of synthetic text blocks with separate items far apart on one row, each its own line")
    ap.add_argument("--spaced-gap", type=float, default=1.5,
                    help="those items are at least this many text sizes apart (at most 4)")
    ap.add_argument("--spaced-icons", type=float, default=0.0,
                    help="share of those rows with a UI icon (not text) before each item, items 0.3-1.5 sizes apart")
    ap.add_argument("--styled-ratio", type=float, default=0.0,
                    help="game lettering on synthetic screens: chance of a stylized title (blocks: 0.4x)")
    ap.add_argument("--extra-val", action="append", default=[],
                    help="another val set (repeatable; e.g. bench/data/det-val-art), logged with its name as prefix; "
                         "best.pt is then chosen by the mean F1 over all sets")
    ap.add_argument("--pseudo-dir", help="teacher-labeled screenshots (training/pseudo_label.py) to mix in")
    ap.add_argument("--pseudo-ratio", type=float, default=0.3, help="share of screens drawn from --pseudo-dir")
    ap.add_argument("--negative-weight", type=float, default=1.0,
                    help="loss weight of the pseudo-labels' negatives (pseudo_label.py --teacher-authority)")
    ap.add_argument("--negative-crops", type=float, default=0.0,
                    help="share of a pseudo-labeled screen's crops centred on one of its negatives")
    ap.add_argument("--init", type=Path, help="start from these weights (e.g. another run's best.pt)")
    ap.add_argument("--resume", action="store_true", help="continue from runs/<name>/last.pt")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--previews", type=int, default=10,
                    help="screens to preview at each validation (0: none)")
    ap.add_argument("--preview-data", action="append", default=None,
                    help="hand-labelled real screenshots to preview from, in turn (repeatable; default: "
                         "bench/data/real-heldout, real-desktop, real-heldout-taiko, real-game where present); "
                         "shown only, never scored into f1")
    ap.add_argument("--no-live", action="store_true", help="plain log lines instead of the live terminal panel")
    args = ap.parse_args()

    run = ROOT / "training" / "runs" / args.name
    run.mkdir(parents=True, exist_ok=True)
    preview_dir = run / "previews" if args.previews > 0 else None
    if preview_dir:
        preview_dir.mkdir(exist_ok=True)

    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    model = TextDetector(args.variant, args.stride).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    start, best, ck = 0, -1.0, None
    if args.resume and (run / "last.pt").exists():
        ck = torch.load(run / "last.pt", map_location="cuda")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start, best = ck["iter"], ck.get("best", -1.0)
    elif args.init:
        model.load_state_dict(torch.load(args.init, map_location="cuda")["model"])
    config = vars(args) | {"params": sum(p.numel() for p in model.parameters()), "init": str(args.init) if args.init else None}
    (run / "config.json").write_text(json.dumps(config, indent=1), encoding="utf-8")
    mon = RunMonitor(run, args.iters, start_iter=start, val_every=args.val_every, config=config, best_f1=best,
                     live=False if args.no_live else None, val_columns=VAL_COLUMNS)
    if ck is not None:
        mon.say(f"resumed at iter {start}")
    mon.say(f"config: {json.dumps(config)}")

    def lr_at(i):
        if i < args.warmup:
            return args.lr * (i + 1) / args.warmup
        return args.lr * 0.5 * (1 + math.cos(math.pi * (i - args.warmup) / max(1, args.iters - args.warmup)))

    pseudo = load_pseudo(args.pseudo_dir) if args.pseudo_dir else []
    if args.pseudo_dir:
        mon.say(f"{len(pseudo)} pseudo-labeled screens from {args.pseudo_dir}, ratio {args.pseudo_ratio}")
    sampler = ScreenSampler(crop=args.crop, stride=args.stride, seed=args.seed + start, pseudo=pseudo,
                            pseudo_ratio=args.pseudo_ratio, art_ratio=args.art_ratio, icon_ratio=args.icon_ratio,
                            styled_ratio=args.styled_ratio, tight_ratio=args.tight_ratio,
                            spaced_ratio=args.spaced_ratio, spaced_gap=args.spaced_gap,
                            spaced_icons=args.spaced_icons, negative_weight=args.negative_weight,
                            negative_crops=args.negative_crops)
    loader = torch.utils.data.DataLoader(ScreenDataset(sampler), batch_size=args.batch, num_workers=args.workers,
                                         pin_memory=True, persistent_workers=args.workers > 0,
                                         prefetch_factor=4 if args.workers else None)
    val = load_val(args.val_data) if Path(args.val_data).is_dir() else []
    if not val:
        mon.event(f"no validation data at {args.val_data}")
    preview_dirs = [Path(d) for d in args.preview_data] if args.preview_data else [d for d in PREVIEW_SETS if d.is_dir()]
    real_previews = pick_real_previews([(d.name, load_val(d)) for d in preview_dirs], args.previews)
    preview_items = set() if real_previews else set(pick_preview_items(val, args.previews))
    if real_previews:
        mon.say(f"previews: {len(real_previews)} real screenshots from {', '.join(d.name for d in preview_dirs)}")
    extra_val = [(Path(d).name.replace("-", "_"), load_val(d)) for d in args.extra_val]

    model.train()
    it, t0, wait, stats = start, time.perf_counter(), 0.0, []
    t_fetch = time.perf_counter()
    try:
        for img, kernel, mask in loader:
            wait += time.perf_counter() - t_fetch
            if it >= args.iters:
                break
            for g in opt.param_groups:
                g["lr"] = lr_at(it)
            pos_frac = float(((kernel * mask) > 0).sum() / (mask > 0).sum().clamp(min=1))
            img, kernel, mask = img.cuda(non_blocking=True), kernel.cuda(non_blocking=True), mask.cuda(non_blocking=True)
            loss, parts = kernel_loss(model.logits(img), kernel, mask)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0))
            opt.step()
            stats.append((float(loss.detach()), parts["bce"], parts["dice"], gnorm, pos_frac))
            it += 1
            mon.tick(it, stats[-1][0])

            if it % 50 == 0:
                el = time.perf_counter() - t0
                m = np.nanmean(stats, axis=0)
                mon.train(it, loss=m[0], bce=m[1], dice=m[2], lr=lr_at(it), its=len(stats) / el,
                          data_wait=wait / el, grad_norm=m[3], grad_norm_max=max(s[3] for s in stats),
                          pos_frac=m[4])
                t0, wait, stats = time.perf_counter(), 0.0, []
            if (it % args.val_every == 0 or it == args.iters) and val:
                r = evaluate(model, val, args.val_max_side, preview_items, preview_dir, it, mon.val_progress,
                             real_previews)
                if extra_val:  # f1 (and so best.pt) becomes the mean over all sets; each set's own numbers are kept
                    f1s = [r["f1"]]
                    r["f1_main"] = r["f1"]
                    for name, items in extra_val:
                        e = evaluate(model, items, args.val_max_side)
                        r["seconds"] += e["seconds"]
                        for k in ("precision", "recall", "f1", "fp"):
                            r[f"{name}_{k}"] = e[k]
                        f1s.append(e["f1"])
                    r["f1"] = float(np.mean(f1s))
                if mon.val(it, r, r.pop("seconds")):
                    best = r["f1"]
                    torch.save({"model": model.state_dict(), "config": config, "iter": it, "val": r}, run / "best.pt")
                    mon.event(f"new best val F1 {best:.4f}", "info")
                t0, wait, stats = time.perf_counter(), 0.0, []
            if it % 1000 == 0 or it == args.iters:
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "iter": it, "best": best,
                            "config": config}, run / "last.pt")
            t_fetch = time.perf_counter()
    except KeyboardInterrupt:
        mon.close(f"interrupted at iter {it}; --resume continues from the last 1000-iter checkpoint")
        raise SystemExit(130)
    mon.close(f"done at iter {it}, best val F1 {best:.4f}")


if __name__ == "__main__":
    main()
