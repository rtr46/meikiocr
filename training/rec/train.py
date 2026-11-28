# ./training/rec/train.py
"""
Train a character recognizer student (vertical or horizontal) on lines rendered on the fly.

    .venv-train/Scripts/python training/rec/train.py --name vrec-smoke --vertical --iters 1000
    .venv-train/Scripts/python training/rec/train.py --name vrec1 --vertical --iters 60000

Validation reads fixed synthetic screens (bench/data/rec-val-v or rec-val-h, see docs/training.md)
through meikiocr's own recognition path (_recognize_boxes: cutting, segments, NMS), with the
student standing in for the ONNX session, on ground-truth line boxes widened the way the
segmentation detector boxes them. It reports character precision / recall / F1 (longest common
subsequence with the ground truth) and CER, overall and by text size; best.pt is chosen by F1.
The teacher's numbers on the same boxes are logged once at the start for reference.
"""

import argparse
import json
import math
import sys
import time
import unicodedata
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT))

from data import LineDataset  # noqa: E402
from metrics import edit_distance  # noqa: E402
from model import Exported, Recognizer  # noqa: E402
from monitor import RunMonitor  # noqa: E402
from pseudo_label import load_pseudo  # noqa: E402
from vocab import load_vocab  # noqa: E402

from meikiocr import MeikiOCR  # noqa: E402

BANDS = (("small", 0, 16), ("medium", 16, 24), ("large", 24, 10 ** 9))
VAL_COLUMNS = ["precision", "recall", "f1", "cer", "cer_small", "cer_medium", "cer_large", "first_char_miss"]


def norm(s):
    return unicodedata.normalize("NFKC", s)


def lcs(a, b):
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for ca in a:
        cur = [0]
        for j, cb in enumerate(b):
            cur.append(prev[j] + 1 if ca == cb else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


# --- loss ---------------------------------------------------------------------------------------------

def rec_loss(heat_logits, cls_logits, reg, t_heat, t_cls, t_reg, t_mask, smoothing=0.05):
    """CenterNet focal loss on the heat, cross-entropy on the class and L1 on the box at core slots."""
    p = torch.sigmoid(heat_logits).clamp(1e-4, 1 - 1e-4)
    pos = (t_heat >= 1.0).float() * t_mask
    neg = (1 - pos) * t_mask
    pos_loss = -(torch.log(p) * (1 - p) ** 2 * pos).sum()
    neg_loss = -(torch.log(1 - p) * p ** 2 * (1 - t_heat) ** 4 * neg).sum()
    n_pos = pos.sum().clamp(min=1)
    heat = (pos_loss + neg_loss) / n_pos
    core = t_cls >= 0
    if core.any():
        cls = F.cross_entropy(cls_logits[core], t_cls[core], label_smoothing=smoothing)
        box = F.l1_loss(reg[core], t_reg[core])
    else:
        cls = box = heat_logits.new_zeros(())
    return heat + cls + 5 * box, {"heat": float(heat.detach()), "cls": float(cls.detach()), "reg": float(box.detach())}


# --- validation -----------------------------------------------------------------------------------

class TorchSession:
    """Stands in for an onnxruntime session in MeikiOCR, running the student."""

    def __init__(self, exported, device):
        self.exported, self.device = exported, device

    @torch.no_grad()
    def run(self, _outputs, feeds):
        x = torch.from_numpy(feeds["images"]).to(self.device)
        size = torch.from_numpy(feeds["orig_target_sizes"]).to(self.device)
        return [t.cpu().numpy() for t in self.exported(x, size)]


def load_val(data_dir, vertical, limit=None):
    """[(image path, [(gt text, box, size)])] for the lines of the wanted orientation; boxes widened like
    the segmentation detector's (0.1 of the thickness per side across, 0.1 at each end)."""
    items = []
    for js in sorted(Path(data_dir).glob("*.json"))[:limit]:
        gt = json.loads(js.read_text(encoding="utf-8"))
        lines = []
        for l in gt["lines"]:
            if l["is_vertical"] != vertical or not l["text"]:
                continue
            x1, y1, x2, y2 = l["bbox"]
            t = (x2 - x1) if vertical else (y2 - y1)
            d = 0.1 * t
            box = [max(0, int(round(x1 - d))), max(0, int(round(y1 - d))),
                   min(gt["width"], int(round(x2 + d))), min(gt["height"], int(round(y2 + d)))]
            lines.append((l["text"], box, l.get("size", t)))
        if lines:
            items.append((js.with_suffix(".png"), lines))
    return items


def score(ocr, items, seg_crop=False, progress=None):
    """Reads every val line through ocr._recognize_boxes; returns the metrics dict."""
    hits = n_pred = n_gt = errors = first_miss = n_lines = 0
    band_err, band_n = {b[0]: 0 for b in BANDS}, {b[0]: 0 for b in BANDS}
    saved = ocr.det_kind
    ocr.det_kind = "seg" if seg_crop else "dfine"
    try:
        for i, (path, lines) in enumerate(items):
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            boxes = [{"bbox": b, "conf": 1.0} for _, b, _ in lines]
            results = ocr._recognize_boxes(image, boxes, 0.1, 1.0)
            for (text, _, size), r in zip(lines, results):
                g, p = norm("".join(text.split())), norm(r["text"])
                e = edit_distance(g, p)
                hits += lcs(g, p); n_pred += len(p); n_gt += len(g); errors += e; n_lines += 1
                first_miss += int(bool(g) and (not p or p[0] != g[0]))
                band = next(b[0] for b in BANDS if b[1] <= size < b[2])
                band_err[band] += e; band_n[band] += len(g)
            if progress and i % 20 == 0:
                progress(i + 1, len(items))
    finally:
        ocr.det_kind = saved
    prec, rec = hits / max(1, n_pred), hits / max(1, n_gt)
    out = {"precision": prec, "recall": rec, "f1": 2 * prec * rec / max(1e-9, prec + rec), "cer": errors / max(1, n_gt),
           "first_char_miss": first_miss / max(1, n_lines)}
    for b in band_n:
        out[f"cer_{b}"] = band_err[b] / band_n[b] if band_n[b] else float("nan")
    return out


# --- main -----------------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--vertical", action="store_true")
    ap.add_argument("--width", type=float, default=1.0, help="backbone channel multiplier")
    ap.add_argument("--dim", type=int, default=192)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--iters", type=int, default=60000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--val-data", default=None, help="default: bench/data/rec-val-v or rec-val-h")
    ap.add_argument("--val-limit", type=int, default=300)
    ap.add_argument("--val-every", type=int, default=5000)
    ap.add_argument("--pseudo-dir", help="teacher-labeled screenshots (training/pseudo_label.py) to mix in")
    ap.add_argument("--pseudo-ratio", type=float, default=0.3, help="share of lines drawn from --pseudo-dir")
    ap.add_argument("--pseudo-max-repeats", type=int, default=0,
                    help="keep at most this many pseudo lines with the same text (0: all)")
    ap.add_argument("--pseudo-hard-weight", type=float, default=1.0,
                    help="draw lines the student misread when labelled (pseudo_label.py --teacher-text) this many "
                         "times as often")
    ap.add_argument("--latin-ratio", type=float, default=0.0,
                    help="share of horizontal lines that are Latin-script text (English, URLs, code, numbers)")
    ap.add_argument("--cite-ratio", type=float, default=0.0,
                    help="share of horizontal rendered lines with Wikipedia-style citation marks ([58], [要出典])")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--init", type=Path, help="start from these weights (e.g. another run's best.pt)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--no-live", action="store_true")
    args = ap.parse_args()

    run = ROOT / "training" / "runs" / args.name
    run.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    lut, vocab = load_vocab(args.vertical)
    model = Recognizer(len(lut), args.vertical, args.width, args.dim, args.layers).cuda()
    decay = [p for n, p in model.named_parameters() if p.ndim > 1]
    no_decay = [p for n, p in model.named_parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=args.lr)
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
    mon.say(f"config: {json.dumps(config)}")

    val_dir = args.val_data or str(ROOT / "bench" / "data" / ("rec-val-v" if args.vertical else "rec-val-h"))
    val = load_val(val_dir, args.vertical, args.val_limit) if Path(val_dir).is_dir() else []
    ocr = MeikiOCR(provider="CPUExecutionProvider")
    exported = Exported(model, lut, 24 if args.vertical else 48).cuda()
    student = TorchSession(exported, "cuda")
    key = "vrec_session" if args.vertical else "rec_session"
    if val and start == 0:
        t = time.perf_counter()
        teacher = score(ocr, val, seg_crop=True)
        mon.say("teacher " + " ".join(f"{k} {v:.4f}" for k, v in teacher.items())
                + f" ({len(val)} images, {time.perf_counter() - t:.0f} s)")
    setattr(ocr, key, student)

    def lr_at(i):
        if i < args.warmup:
            return args.lr * (i + 1) / args.warmup
        return args.lr * 0.5 * (1 + math.cos(math.pi * (i - args.warmup) / max(1, args.iters - args.warmup)))

    pseudo = load_pseudo(args.pseudo_dir) if args.pseudo_dir else []
    if args.pseudo_dir:
        mon.say(f"{len(pseudo)} pseudo-labeled screens from {args.pseudo_dir}, ratio {args.pseudo_ratio}")
    loader = torch.utils.data.DataLoader(LineDataset(args.vertical, vocab, model.stride, args.seed + start, pseudo,
                                                     args.pseudo_ratio, args.latin_ratio, args.pseudo_max_repeats,
                                                     args.pseudo_hard_weight, args.cite_ratio),
                                         batch_size=args.batch, num_workers=args.workers, pin_memory=True,
                                         persistent_workers=args.workers > 0,
                                         prefetch_factor=4 if args.workers else None)
    model.train()
    it, t0, wait, stats = start, time.perf_counter(), 0.0, []
    t_fetch = time.perf_counter()
    try:
        for img, heat, cls, reg, mask in loader:
            wait += time.perf_counter() - t_fetch
            if it >= args.iters:
                break
            for g in opt.param_groups:
                g["lr"] = lr_at(it)
            img, heat, cls, reg, mask = (t.cuda(non_blocking=True) for t in (img, heat, cls, reg, mask))
            out = model(img)
            loss, parts = rec_loss(*out, heat, cls, reg, mask)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0))
            opt.step()
            stats.append((float(loss), parts["heat"], parts["cls"], parts["reg"], gnorm))
            it += 1
            mon.tick(it, stats[-1][0])
            if it % 50 == 0:
                el = time.perf_counter() - t0
                m = np.nanmean(stats, axis=0)
                mon.train(it, loss=m[0], heat=m[1], cls=m[2], reg=m[3], lr=lr_at(it), its=len(stats) / el,
                          data_wait=wait / el, grad_norm=m[4], grad_norm_max=max(s[4] for s in stats))
                t0, wait, stats = time.perf_counter(), 0.0, []
            if (it % args.val_every == 0 or it == args.iters) and val:
                t = time.perf_counter()
                model.eval()
                r = score(ocr, val, progress=mon.val_progress)
                model.train()
                if mon.val(it, r, time.perf_counter() - t):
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
