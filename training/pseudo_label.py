# ./training/pseudo_label.py
"""
Teacher pseudo-labels for unlabeled screenshots (distillation onto real game footage).

    # training labels: a second pipeline (the student) must agree on each box; one game held out
    python training/pseudo_label.py training/shots --out training/pseudo/games --tiles --per-source 350 \
        --exclude STEINS --agree-det-model det-seg.onnx --agree-vrec-model vrec.onnx
    # a validation set: the teacher's boxes alone, persistent UI counted once
    python training/pseudo_label.py training/shots --out training/pseudo/val --tiles --per-source 150 \
        --include STEINS --teacher-boxes --demote-persistent --agree-det-model det-seg.onnx
    # game frames only: the teacher's word is final, the student's extra boxes are taught as background
    python training/pseudo_label.py training/shots --out training/pseudo/games-auth --tiles --per-source 350 \
        --exclude STEINS --teacher-authority --agree-det-model det-seg.onnx --agree-rec-model rec.onnx

A teacher pipeline (the upstream models by default; --det-model / --rec-model / --vrec-model change
it) reads every image, and with --agree-* a second pipeline gives a second opinion. Labels have two
levels of trust, because a detector needs only a line's box and a recognizer needs its text:
  - box label: the teacher reads the line with mean character confidence >= --min-box-conf, and the
    second pipeline has a box there (IoU >= 0.5; --teacher-boxes drops that condition, for validation
    sets that mustn't favour the second pipeline's detector);
  - trusted text ("text_ok", the only lines training/rec uses): mean >= --min-line-conf, no character
    below --min-char-conf, and the second pipeline reads the same (NFKC) text there.
Everything else the teacher found becomes an "ignore" region, masked out of the loss (taught neither as
text nor as background). So does a line the second pipeline reads with mean confidence >= --ignore-conf
that matches no label: probably text the teacher missed. The second pipeline's low-confidence finds stay
background; on game art those are its hallucinations, which is the lesson.

--teacher-authority (real game frames only; never desktop pages, where the teacher misses most small text)
makes the teacher's word final, so the student is also taught what isn't text:
  - furigana (meikiocr.ocr._furigana_lines on the teacher's lines) are never labels but "negatives";
  - a second-pipeline line that touches no teacher box (neither has more than 0.2 of its area inside the
    other) is a negative too: an icon, a button glyph, a texture. Unless the teacher's recognizer, run on
    that box, reads at least 2 kana/kanji there with mean confidence >= --veto-conf: then it's text the
    teacher's detector missed, and an ignore region.
Negatives are background like any unlabelled pixel, but training/det weights them (--negative-weight)
and centres some crops on them (--negative-crops). With --teacher-boxes as well, the teacher's lines are
labels without the second pipeline's agreement, so the student is also taught the lines it misses, but
only the ones where the teacher reads at least 2 kana/kanji with mean confidence >= --miss-conf; the
others (unconfident reads, and the counters, button glyphs and map letters it reads confidently) are
ignore regions. So the student is punished for a miss, never for being right where the teacher is wrong.
With --teacher-text as well, a line's text is trusted ("text_ok", what training/rec learns from) on the
teacher's reading alone when it reads 2+ kana/kanji with mean confidence >= --text-conf and no character
below --text-min-char, whatever the student reads. Each line also records "agrees" (did the student read
the same?): the lines it misread are the recognizer's hard examples, which the agreement rule never kept.

--tiles makes the teacher much less conservative on dense text. Read whole, a screen is shrunk to the
teacher's 960x544 and capped at 64 lines, so it misses most of a dense page. With --tiles it also reads
overlapping tiles of about its input size (2x2 on 1080p, 4x4 on 4K), merged by merge_tiled.

--per-source N keeps N frames per video, evenly spaced (frames from tools/capture/collect.py are named
<source>-<seconds>s); --include / --exclude are regexes on file names. --demote-persistent keeps a label
that recurs in the same place with the same text (an AUTO button, a HUD) in its first frame only.

Writes <out>/<stem>.json per image (images are referenced, not copied):
    {"image": "x.png", "image_path": "<absolute path>", "width": W, "height": H,
     "lines": [{"text", "is_vertical", "bbox", "text_ok", "chars": [{"char", "bbox", "conf"}]}],
     "ignore": [[x1, y1, x2, y2], ...], "negatives": [[x1, y1, x2, y2], ...],
     "meta": {"source": "pseudo", "teacher", "agree", the thresholds, "teacher_boxes", "tiles",
              "teacher_authority"}}
Line boxes are the union of the character boxes, the closest thing the teacher gives to the ink box the
synthetic labels use. Train with --pseudo-dir <out> (training/det/train.py, training/rec/train.py).
"""

import argparse
import json
import math
import re
import sys
import unicodedata
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def union_box(boxes):
    return [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]


def _norm(s):
    return unicodedata.normalize("NFKC", s)


def select_lines(results, det_boxes, min_line_conf, min_char_conf, agree=None, iou_threshold=0.5,
                 min_box_conf=0.5, box_agree=True, alone_conf=None, teacher_text=None):
    """Splits a teacher's run_ocr results (index-aligned with det_boxes) into (labels, ignore boxes).

    Two levels of trust, because a detector needs only the box and a recognizer needs the text:
    - a line is a label (its box) when its mean character confidence is >= min_box_conf and, with
      `agree` (a second pipeline's [(text, bbox)]), that pipeline has a box with IoU >= iou_threshold;
    - its text is trusted too ("text_ok") when the mean is >= min_line_conf, no character is below
      min_char_conf and, with `agree`, the overlapping box reads the same (NFKC) text.
    Requiring identical text for the box as well would drop nearly every long dialogue line (one
    differing dash or digit is enough), leaving the detector few real lines to learn from.
    With box_agree=False the boxes are the teacher's alone (for a validation set that mustn't favour
    the second pipeline's detector); `agree` then only decides text_ok. With alone_conf as well, a line the
    second pipeline has no box for (a line the student missed) is a label only when the teacher reads at least
    2 kana/kanji in it with mean >= alone_conf (teacher_reads_text): the student mustn't be taught to box what
    the teacher itself reads unconfidently (a heart, a texture), nor the counters, button glyphs (R1) and map
    letters (N) it reads confidently but the labels don't count as text.
    With teacher_text = (mean, lowest), the text is trusted on the teacher's reading alone, whatever the second
    pipeline reads: 2+ kana/kanji, mean confidence >= mean and no character below lowest (game frames only: on
    the hand-labelled game screenshots, 0.9 / 0.6 gives 1.1% CER and 89% of lines exact). Each line then records
    "agrees", whether the second pipeline read the same text there: the lines it misread are the recognizer's
    hard examples, which the agreement rule above never lets it train on."""
    from metrics import iou
    lines, ignore = [], []
    for res, det in zip(results, det_boxes):
        chars = res["chars"]
        if not chars:
            ignore.append(list(det["bbox"]))
            continue
        box = union_box([c["bbox"] for c in chars])
        confs = [c["conf"] for c in chars]
        mean = sum(confs) / len(confs)
        near = [t for t, b in agree if iou(box, b) >= iou_threshold] if agree is not None else None
        box_ok = mean >= min_box_conf and (near is None or not box_agree or bool(near))
        if box_ok and alone_conf is not None and near is not None and not near and not teacher_reads_text(res, alone_conf):
            box_ok = False
        agrees = near is not None and any(_norm(t) == _norm(res["text"]) for t in near)
        if teacher_text is not None:
            text_ok = box_ok and teacher_reads_text(res, teacher_text[0]) and min(confs) >= teacher_text[1]
        else:
            text_ok = (box_ok and mean >= min_line_conf and min(confs) >= min_char_conf
                       and (near is None or agrees))
        if box_ok:
            lines.append({"text": res["text"], "is_vertical": res["is_vertical"], "bbox": box, "text_ok": text_ok,
                          "chars": [{"char": c["char"], "bbox": c["bbox"], "conf": round(c["conf"], 4)} for c in chars]}
                         | ({"agrees": agrees} if teacher_text is not None else {}))
        else:
            ignore.append(union_box([det["bbox"], box]))
    return lines, ignore


def imread(path):
    """cv2.imread that also opens non-ASCII paths on Windows (video titles in frame names)."""
    data = np.fromfile(str(path), np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def ignore_unconfirmed(second, kept, min_conf, iou_threshold=0.3):
    """Boxes of the second pipeline's lines [(text, box, mean conf)] that match no kept label (IoU below
    iou_threshold) yet read with mean confidence >= min_conf: probably real text the teacher missed."""
    from metrics import iou
    return [list(b) for _, b, conf in second
            if conf >= min_conf and not any(iou(b, l["bbox"]) >= iou_threshold for l in kept)]


def split_furigana(results, det_boxes):
    """The teacher's lines (run_ocr results, index-aligned with det_boxes) without their furigana:
    (results, det_boxes, furigana boxes). A furigana box is the union of its detection and characters."""
    from meikiocr.ocr import _furigana_lines
    boxes = [union_box([list(d["bbox"])] + [c["bbox"] for c in r["chars"]]) for r, d in zip(results, det_boxes)]
    furi = _furigana_lines([{"text": r["text"], "bbox": b, "is_vertical": r["is_vertical"]}
                            for r, b in zip(results, boxes)])
    keep = [i for i in range(len(results)) if i not in furi]
    return [results[i] for i in keep], [det_boxes[i] for i in keep], [boxes[i] for i in sorted(furi)]


def unseen_by_teacher(found, teacher_boxes, share=0.2):
    """Indices of the second pipeline's lines [(text, box, mean conf)] that touch no teacher box: neither
    has more than `share` of its area inside the other."""
    from metrics import inside
    return [i for i, (_, b, _) in enumerate(found)
            if not any(inside(b, t) > share or inside(t, b) > share for t in teacher_boxes)]


def teacher_reads_text(result, min_conf, min_chars=2):
    """Does the teacher's reading of a box (a run_ocr result) hold at least min_chars kana/kanji, with mean
    character confidence >= min_conf? Then the box is text its detector missed, not a false find."""
    from meikiocr.ocr import _has_kanji, _is_kana
    chars = result["chars"]
    if not chars or sum(c["conf"] for c in chars) / len(chars) < min_conf:
        return False
    return sum(_is_kana(c["char"]) or _has_kanji(c["char"]) for c in chars) >= min_chars


def pick_frames(paths, per_source):
    """Up to `per_source` paths per source (name minus a trailing -<seconds>s), evenly spaced in time."""
    groups = {}
    for p in sorted(paths):
        groups.setdefault(re.sub(r"-\d+s$", "", p.stem), []).append(p)
    out = []
    for frames in groups.values():
        if len(frames) <= per_source:
            out += frames
        else:
            out += [frames[int(i * len(frames) / per_source)] for i in range(per_source)]
    return sorted(out)


def plan_tiles(w, h, tile_w=1000, tile_h=560, overlap=0.15):
    """Overlapping tiles [(x1, y1, x2, y2)] of about the teacher's input size covering a w x h image (so
    text is read near 1:1 rather than shrunk); just the image itself when it is that small already."""
    nx, ny = max(1, math.ceil(w / tile_w)), max(1, math.ceil(h / tile_h))
    if nx == 1 and ny == 1:
        return [(0, 0, w, h)]
    tw, th = w / nx, h / ny
    ox, oy = tw * overlap, th * overlap
    return [(max(0, int(j * tw - ox)), max(0, int(i * th - oy)), min(w, int((j + 1) * tw + ox)), min(h, int((i + 1) * th + oy)))
            for i in range(ny) for j in range(nx)]


def merge_tiled(full, tiled, w, h, margin=2):
    """Merges a whole-image detection `full` ([{'bbox', 'conf'}]) with per-tile detections `tiled`
    ([(tile, [{'bbox', 'conf'}])], boxes in image coordinates). Returns (boxes, ignore boxes).

    A tile box touching an inner tile edge (within `margin` px) may be a cut-off line: it becomes an
    ignore region unless a kept box covers it. The rest, tile boxes first, are kept unless they repeat a
    kept box (IoU >= 0.5, or mostly inside one) or contain two or more kept boxes (a full-frame box
    swallowing several lines)."""
    from metrics import inside, iou
    whole, cut = [], []
    for (tx1, ty1, tx2, ty2), boxes in tiled:
        for b in boxes:
            x1, y1, x2, y2 = b["bbox"]
            edge = ((tx1 > 0 and x1 <= tx1 + margin) or (ty1 > 0 and y1 <= ty1 + margin)
                    or (tx2 < w and x2 >= tx2 - margin) or (ty2 < h and y2 >= ty2 - margin))
            (cut if edge else whole).append(b)
    kept = []
    for b in sorted(whole, key=lambda b: -b["conf"]) + sorted(full, key=lambda b: -b["conf"]):
        bb = b["bbox"]
        if any(iou(bb, k["bbox"]) >= 0.5 or inside(bb, k["bbox"]) > 0.8 for k in kept):
            continue
        if sum(inside(k["bbox"], bb) > 0.8 for k in kept) >= 2:
            continue
        kept.append(b)
    ignore = [list(c["bbox"]) for c in cut if not any(inside(c["bbox"], k["bbox"]) > 0.8 for k in kept)]
    return kept, ignore


def tiled_detection(ocr, image):
    """The teacher's boxes from the whole image plus its tiles (see merge_tiled): (boxes, ignore boxes)."""
    h, w = image.shape[:2]
    full = ocr.run_detection(image)
    tiles = plan_tiles(w, h)
    if len(tiles) == 1:
        return full, []
    return merge_tiled(full, [(t, ocr.run_detection(image, region=t)) for t in tiles], w, h)


def demote_persistent(records, share=0.1, min_frames=5, iou_threshold=0.8):
    """Labels with the same text in the same place in many frames (persistent UI: an AUTO button, a HUD)
    would dominate a validation set's recall (one button in 130 of 150 frames). A label whose text and
    box (IoU >= iou_threshold) recur in more than max(min_frames, share x frames) frames is kept in the
    first one only; its other copies become ignore regions. Dialogue sits in the same place too, but its
    text changes, so it stays. Edits `records` in place; returns how many were demoted."""
    from metrics import iou
    same = lambda a, b: _norm(a[1]) == _norm(b[1]) and iou(a[0], b[0]) >= iou_threshold
    clusters = []  # [(box, text), count]
    for rec in records:
        for l in rec["lines"]:
            key = (l["bbox"], l.get("text", ""))
            for c in clusters:
                if same(c[0], key):
                    c[1] += 1
                    break
            else:
                clusters.append([key, 1])
    limit = max(min_frames, share * len(records))
    persistent = [c[0] for c in clusters if c[1] > limit]
    seen, demoted = set(), 0
    for rec in records:
        keep = []
        for l in rec["lines"]:
            k = next((i for i, c in enumerate(persistent) if same(c, (l["bbox"], l.get("text", "")))), None)
            if k is None or k not in seen:
                keep.append(l)
                if k is not None:
                    seen.add(k)
            else:
                rec["ignore"].append(list(l["bbox"]))
                demoted += 1
        rec["lines"] = keep
    return demoted


def load_pseudo(directory):
    """[{'image_path', 'width', 'height', 'lines', 'ignore'}] from a pseudo_label.py output folder."""
    out = []
    for js in sorted(Path(directory).glob("*.json")):
        d = json.loads(js.read_text(encoding="utf-8"))
        if Path(d["image_path"]).exists():
            out.append(d)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", type=Path, help="folder of screenshots (searched recursively)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--det-model"); ap.add_argument("--rec-model"); ap.add_argument("--vrec-model")
    ap.add_argument("--agree-det-model"); ap.add_argument("--agree-rec-model"); ap.add_argument("--agree-vrec-model")
    ap.add_argument("--min-box-conf", type=float, default=0.5, help="mean char confidence to label a line's box")
    ap.add_argument("--min-line-conf", type=float, default=0.7, help="mean char confidence to trust its text")
    ap.add_argument("--min-char-conf", type=float, default=0.4, help="lowest character confidence in trusted text")
    ap.add_argument("--ignore-conf", type=float, default=0.5,
                    help="second-pipeline lines this confident that match no label are ignored, not background")
    ap.add_argument("--tiles", action="store_true",
                    help="the teacher also reads overlapping tiles at about its input size: finds dense and small text")
    ap.add_argument("--teacher-boxes", action="store_true",
                    help="label boxes from the teacher alone (validation sets: don't favour the --agree detector)")
    ap.add_argument("--teacher-authority", action="store_true",
                    help="real game frames only: furigana and the second pipeline's finds that no teacher box touches "
                         "are negatives (taught as background), unless the teacher reads Japanese there")
    ap.add_argument("--veto-conf", type=float, default=0.6,
                    help="with --teacher-authority: the teacher reading 2+ kana/kanji this confidently in an unseen "
                         "box makes it an ignore region instead of a negative")
    ap.add_argument("--miss-conf", type=float, default=0.7,
                    help="with --teacher-authority --teacher-boxes: a teacher line the second pipeline has no box for "
                         "is a label only when it holds 2+ kana/kanji read this confidently (else ignored)")
    ap.add_argument("--teacher-text", action="store_true",
                    help="with --teacher-authority: trust a line's text on the teacher's confident reading alone "
                         "(2+ kana/kanji, --text-conf, --text-min-char), and record whether the student agreed")
    ap.add_argument("--text-conf", type=float, default=0.9, help="with --teacher-text: mean character confidence")
    ap.add_argument("--text-min-char", type=float, default=0.6, help="with --teacher-text: lowest character confidence")
    ap.add_argument("--per-source", type=int, default=0, help="frames per video, evenly spaced (0: all)")
    ap.add_argument("--include", help="regex: only file names matching it")
    ap.add_argument("--exclude", help="regex: skip file names matching it")
    ap.add_argument("--provider", default=None)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--demote-persistent", action="store_true",
                    help="afterwards, keep labels that recur in the same place in many frames (persistent UI) in "
                         "their first frame only (for validation sets)")
    args = ap.parse_args()
    if args.teacher_authority and not any((args.agree_det_model, args.agree_rec_model, args.agree_vrec_model)):
        ap.error("--teacher-authority needs a second pipeline (--agree-*) whose extra boxes it judges")
    if args.teacher_text and not args.teacher_authority:
        ap.error("--teacher-text only makes sense with --teacher-authority (game frames, where the teacher's word is final)")

    from meikiocr import MeikiOCR
    teacher_cfg = {"det_model": args.det_model, "rec_model": args.rec_model, "vrec_model": args.vrec_model}
    teacher = MeikiOCR(provider=args.provider, **teacher_cfg)
    agree_cfg = {"det_model": args.agree_det_model, "rec_model": args.agree_rec_model, "vrec_model": args.agree_vrec_model}
    second = MeikiOCR(provider=args.provider, **agree_cfg) if any(agree_cfg.values()) else None

    args.out.mkdir(parents=True, exist_ok=True)
    paths = sorted(p for p in args.images.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
    if args.include:
        paths = [p for p in paths if re.search(args.include, p.name)]
    if args.exclude:
        paths = [p for p in paths if not re.search(args.exclude, p.name)]
    if args.per_source:
        paths = pick_frames(paths, args.per_source)
    print(f"{len(paths)} images", flush=True)
    n_lines = n_ignored = n_negatives = 0
    for i, path in enumerate(paths):
        dst = args.out / f"{path.stem}.json"
        if dst.exists() and not args.overwrite:
            continue
        image = imread(path)
        if image is None:
            print(f"skipping unreadable {path}", file=sys.stderr)
            continue
        if args.tiles:
            det, cut = tiled_detection(teacher, image)
        else:
            det, cut = teacher.run_detection(image), []
        results = teacher._recognize_boxes(image, det, 0.1, 1.0)
        negatives = []
        if args.teacher_authority:
            results, det, negatives = split_furigana(results, det)
        agree = found = None
        if second is not None:
            d2 = second.run_detection(image)
            r2 = second._recognize_boxes(image, d2, 0.1, 1.0)
            read = [(r, d) for r, d in zip(r2, d2) if r["chars"]]
            agree = [(r["text"], union_box([c["bbox"] for c in r["chars"]])) for r, _ in read]
            found = [(r["text"], union_box([c["bbox"] for c in r["chars"]] + [d["bbox"]]),
                      sum(c["conf"] for c in r["chars"]) / len(r["chars"])) for r, d in read]
        lines, ignore = select_lines(results, det, args.min_line_conf, args.min_char_conf, agree,
                                     min_box_conf=args.min_box_conf, box_agree=not args.teacher_boxes,
                                     alone_conf=args.miss_conf if args.teacher_authority and args.teacher_boxes else None,
                                     teacher_text=(args.text_conf, args.text_min_char) if args.teacher_text else None)
        if found is not None and args.teacher_authority:
            from metrics import inside
            teacher_boxes = ([union_box([list(d["bbox"])] + [c["bbox"] for c in r["chars"]]) for r, d in zip(results, det)]
                             + [list(c) for c in cut] + negatives)
            unseen = unseen_by_teacher(found, teacher_boxes)
            reads = teacher._recognize_boxes(image, [read[k][1] for k in unseen], 0.1, 1.0) if unseen else []
            for k, r in zip(unseen, reads):
                (ignore if teacher_reads_text(r, args.veto_conf) else negatives).append(found[k][1])
            # the rest keep the usual rule, except a find lying on furigana: that stays a negative
            seen = [f for k, f in enumerate(found) if k not in set(unseen)
                    and not any(inside(f[1], n) > 0.5 for n in negatives)]
            ignore += ignore_unconfirmed(seen, lines, args.ignore_conf)
        elif found is not None:
            ignore += ignore_unconfirmed(found, lines, args.ignore_conf)
        ignore += cut
        n_lines += len(lines); n_ignored += len(ignore); n_negatives += len(negatives)
        h, w = image.shape[:2]
        dst.write_text(json.dumps({
            "image": path.name, "image_path": str(path.resolve()), "width": w, "height": h,
            "lines": lines, "ignore": ignore, "negatives": negatives,
            "meta": {"source": "pseudo", "teacher": {k: v for k, v in teacher_cfg.items() if v},
                     "agree": {k: v for k, v in agree_cfg.items() if v} if second else None,
                     "min_box_conf": args.min_box_conf, "min_line_conf": args.min_line_conf,
                     "min_char_conf": args.min_char_conf,
                     "ignore_conf": args.ignore_conf if second else None, "teacher_boxes": args.teacher_boxes,
                     "tiles": args.tiles, "teacher_authority": args.teacher_authority,
                     "miss_conf": args.miss_conf if args.teacher_authority and args.teacher_boxes else None,
                     "teacher_text": [args.text_conf, args.text_min_char] if args.teacher_text else None},
        }, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[{i + 1}/{len(paths)}] {path.name}: {len(lines)} lines kept, {len(ignore)} ignored, "
              f"{len(negatives)} negatives", flush=True)
    print(f"done: {n_lines} lines kept, {n_ignored} ignored, {n_negatives} negatives, in {args.out}")
    if args.demote_persistent:
        files = sorted(args.out.glob("*.json"))
        records = [json.loads(f.read_text(encoding="utf-8")) for f in files]
        n = demote_persistent(records)
        for f, rec in zip(files, records):
            f.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"demoted {n} copies of persistent labels to ignore regions")


if __name__ == "__main__":
    main()
