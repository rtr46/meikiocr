# ./training/det/train.py
"""
Train the segmentation text detector on synthetic screens rendered on the fly.

    .venv-train/Scripts/python training/det/train.py --name smoke --iters 1000
    .venv-train/Scripts/python training/det/train.py --name run1 --iters 20000 --val-data bench/data/det-val

The validation set is fixed screens on disk (tools/synth/screens.py --seed 1000) and is scored
the way the pipeline reads: meikiocr's input sizing, _boxes_from_text_map and
_suppress_contained_boxes, then line boxes matched at IoU 0.5 (precision / recall / F1, and
recall by text size). Outputs go to training/runs/<name>/: log.txt, last.pt, best.pt (by F1).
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
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT))

from data import ScreenSampler, make_dataset  # noqa: E402
from loss import kernel_loss  # noqa: E402
from metrics import match_boxes  # noqa: E402
from model import TextDetector  # noqa: E402

from meikiocr.ocr import _boxes_from_text_map, _seg_input_size, _suppress_contained_boxes  # noqa: E402

SIZE_BUCKETS = (("small", 0, 16), ("medium", 16, 24), ("large", 24, 10**9))


def load_val(data_dir):
    items = []
    for js in sorted(Path(data_dir).glob("*.json")):
        gt = json.loads(js.read_text(encoding="utf-8"))
        items.append((js.with_suffix(".png"), gt["lines"]))
    return items


@torch.no_grad()
def detect(model, image, max_side, conf_threshold=0.5):
    """The pipeline's detection path, in PyTorch: returns [{'bbox', 'conf'}] in image pixels."""
    h, w = image.shape[:2]
    iw, ih = _seg_input_size(w, h, max_side)
    x = cv2.resize(image, (iw, ih), interpolation=cv2.INTER_AREA if iw < w else cv2.INTER_LINEAR)
    x = torch.from_numpy(x.transpose(2, 0, 1)).float().div(255).unsqueeze(0).cuda()
    prob = model(x)[0, 0].float().cpu().numpy()
    boxes = _boxes_from_text_map(prob, w / prob.shape[1], h / prob.shape[0], w, h, conf_threshold)
    return _suppress_contained_boxes(boxes)


def evaluate(model, items, max_side):
    model.eval()
    tp = n_pred = n_gt = 0
    by_size = {name: [0, 0] for name, _, _ in SIZE_BUCKETS}
    t = time.perf_counter()
    for path, lines in items:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        pred = detect(model, image, max_side)
        matched = match_boxes([l["bbox"] for l in lines], [p["bbox"] for p in pred], 0.5)
        tp, n_pred, n_gt = tp + len(matched), n_pred + len(pred), n_gt + len(lines)
        for gi, line in enumerate(lines):
            name = next(n for n, lo, hi in SIZE_BUCKETS if lo <= line["size"] < hi)
            by_size[name][0] += gi in matched
            by_size[name][1] += 1
    model.train()
    p, r = tp / max(1, n_pred), tp / max(1, n_gt)
    out = {"precision": p, "recall": r, "f1": 2 * p * r / max(1e-9, p + r),
           "ms_per_image": (time.perf_counter() - t) * 1000 / max(1, len(items))}
    out.update({f"recall_{k}": v[0] / max(1, v[1]) for k, v in by_size.items()})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--variant", choices=["large", "small"], default="large")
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
    ap.add_argument("--val-max-side", type=int, default=1280)
    ap.add_argument("--resume", action="store_true", help="continue from runs/<name>/last.pt")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    run = ROOT / "training" / "runs" / args.name
    run.mkdir(parents=True, exist_ok=True)
    log = open(run / "log.txt", "a", encoding="utf-8")

    def say(msg):
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()

    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    model = TextDetector(args.variant, args.stride).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    start, best = 0, -1.0
    if args.resume and (run / "last.pt").exists():
        ck = torch.load(run / "last.pt", map_location="cuda")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start, best = ck["iter"], ck.get("best", -1.0)
        say(f"resumed at iter {start}")
    config = vars(args) | {"params": sum(p.numel() for p in model.parameters())}
    (run / "config.json").write_text(json.dumps(config, indent=1), encoding="utf-8")
    say(f"config: {json.dumps(config)}")

    def lr_at(i):
        if i < args.warmup:
            return args.lr * (i + 1) / args.warmup
        return args.lr * 0.5 * (1 + math.cos(math.pi * (i - args.warmup) / max(1, args.iters - args.warmup)))

    sampler = ScreenSampler(crop=args.crop, stride=args.stride, seed=args.seed + start)
    loader = torch.utils.data.DataLoader(make_dataset(sampler), batch_size=args.batch, num_workers=args.workers,
                                         pin_memory=True, persistent_workers=args.workers > 0,
                                         prefetch_factor=4 if args.workers else None)
    val = load_val(args.val_data) if Path(args.val_data).is_dir() else []
    if not val:
        say(f"warning: no validation data at {args.val_data}")

    model.train()
    it, t0, wait, stats = start, time.perf_counter(), 0.0, []
    t_fetch = time.perf_counter()
    for img, kernel, mask in loader:
        wait += time.perf_counter() - t_fetch
        if it >= args.iters:
            break
        for g in opt.param_groups:
            g["lr"] = lr_at(it)
        img, kernel, mask = img.cuda(non_blocking=True), kernel.cuda(non_blocking=True), mask.cuda(non_blocking=True)
        loss, parts = kernel_loss(model.logits(img), kernel, mask)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        stats.append((float(loss), parts["bce"], parts["dice"]))
        it += 1

        if it % 50 == 0:
            el = time.perf_counter() - t0
            m = np.mean(stats, axis=0)
            say(f"iter {it} loss {m[0]:.4f} bce {m[1]:.4f} dice {m[2]:.4f} lr {lr_at(it):.2e} "
                f"{50 / el:.2f} it/s data-wait {wait / el:.0%}")
            t0, wait, stats = time.perf_counter(), 0.0, []
        if (it % args.val_every == 0 or it == args.iters) and val:
            r = evaluate(model, val, args.val_max_side)
            say("val " + " ".join(f"{k} {v:.4f}" for k, v in r.items()) + f" (iter {it})")
            if r["f1"] > best:
                best = r["f1"]
                torch.save({"model": model.state_dict(), "config": config, "iter": it, "val": r}, run / "best.pt")
            t0 = time.perf_counter()
        if it % 1000 == 0 or it == args.iters:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "iter": it, "best": best,
                        "config": config}, run / "last.pt")
        t_fetch = time.perf_counter()
    say(f"done at iter {it}, best val F1 {best:.4f}")


if __name__ == "__main__":
    main()
