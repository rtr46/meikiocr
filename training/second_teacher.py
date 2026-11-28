# ./training/second_teacher.py
"""
A second teacher's reading of pseudo-labelled lines: keep a line's text ("text_ok") only where two independent
readers agree, so the student copies neither teacher's own mistakes.

    python training/second_teacher.py training/pseudo/rec-games5 --out training/pseudo/rec-games5-2t \
        --module PATH/reader.py --model PATH/reader.onnx

The second teacher is another Japanese line recognizer, kept outside this repository: --module is a Python file
exposing Recognizer(model_path, threads=N) whose .read(grey_crop, invert=bool) returns an object with .text,
.conf_mean and .conf_min, plus grey_of(rgb_image) and line_dark(grey, (x, y, w, h)); --model is the model file it
loads.

On the hand-labelled real sets (Japanese horizontal lines), where rtr46's reader and the second teacher agree, the text
is right 97.4% of the time on the held-out games (CER 0.21%), 96.4% on the game screenshots and 91.7% on desktop pages.
rtr46's confidence gate alone (pseudo_label.py --teacher-text) gives 89% and 1.1%.

Each horizontal line of each record is read the way the second teacher reads a line: the frame scaled to fit
--frame (960x544, what it was trained on; "full" keeps the frame's own size), the line's box widened 0.1 of its height
per side, cut from the grey frame, with its own dark-text flag. On 1080p frames, full size reads better: fitting the
frame to 960x544 halves small text. The record is written to --out with "text_ok" true only where the first teacher's text
(the label's) and the second's agree after NFKC and with 2+ kana/kanji in it; the first teacher's confidence no longer
matters. Each line also gets "teacher2" (the second teacher's text). Vertical lines are left untrusted (the second
teacher reads rows only).

With --distill, the second teacher is the teacher on its own: a line's text becomes its reading wherever it is
confident (mean character confidence >= --conf, none below --min-char, 2+ kana/kanji), whatever the first teacher read.
On the hand-labelled real game sets, 0.95 / 0.5 is 87.8% exact (CER 1.4%) on 53% of the lines. Character boxes always
come from the first teacher: the second teacher's own character positions sat up to half a character off its ink, and
training on them taught wrong character centres. So it overrules the first teacher only where both read the same number
of characters (substitutions: its characters on the first teacher's boxes); where it adds or drops characters the line
isn't trusted.
"""

import argparse
import importlib.util
import json
import sys
import unicodedata
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def norm(s):
    return "".join(unicodedata.normalize("NFKC", s).split())


def japanese_chars(s):
    return sum(1 for c in s if "぀" <= c <= "ヿ" or "一" <= c <= "鿿")


def teacher_box(bbox, scale, w, h, pad=0.1):
    """A line box (frame px) in the scaled frame, widened pad x its height per side: (x, y, w, h) or None if tiny."""
    x1, y1, x2, y2 = bbox
    d = pad * (y2 - y1)
    bx1, by1 = max(0, int(round((x1 - d) * scale))), max(0, int(round((y1 - d) * scale)))
    bx2, by2 = min(w, int(round((x2 + d) * scale))), min(h, int(round((y2 + d) * scale)))
    return (bx1, by1, bx2 - bx1, by2 - by1) if bx2 - bx1 >= 2 and by2 - by1 >= 2 else None


def agree(first, second, min_japanese=2):
    """Do two readings agree well enough to trust the text?"""
    a = norm(first)
    return bool(a) and a == norm(second) and japanese_chars(a) >= min_japanese


def overrule(chars, text):
    """The first teacher's characters ([{'char', 'bbox', ...}]) relabelled with the second teacher's text, when that
    has as many characters (substitutions only); None when it adds or drops characters."""
    if len(text) != len(chars):
        return None
    return [dict(c, char=t) for c, t in zip(chars, text)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pseudo", type=Path, help="a pseudo_label.py output folder")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--module", type=Path, required=True, help="the second teacher's Python module (see above)")
    ap.add_argument("--model", type=Path, required=True, help="the second teacher's model file")
    ap.add_argument("--frame", default="960x544", help="the frame size the second teacher reads at (WxH), or full")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--distill", action="store_true", help="the second teacher alone, where it's confident")
    ap.add_argument("--conf", type=float, default=0.95, help="--distill: its mean character confidence")
    ap.add_argument("--min-char", type=float, default=0.5, help="--distill: its lowest character confidence")
    args = ap.parse_args()

    spec = importlib.util.spec_from_file_location("second_teacher_module", args.module)
    teacher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(teacher)
    rec = teacher.Recognizer(str(args.model), threads=args.threads)
    full = args.frame.lower() == "full"
    fw, fh = (0, 0) if full else (int(v) for v in args.frame.lower().split("x"))

    args.out.mkdir(parents=True, exist_ok=True)
    files = sorted(args.pseudo.glob("*.json"))
    n_h = n_was = n_now = n_both = 0
    for i, js in enumerate(files):
        rec_json = json.loads(js.read_text(encoding="utf-8"))
        img = cv2.imdecode(np.fromfile(rec_json["image_path"], np.uint8), cv2.IMREAD_COLOR)
        if img is not None:
            H, W = img.shape[:2]
            sc = 1.0 if full else min(fw / W, fh / H)
            small = img if sc == 1.0 else cv2.resize(img, (round(W * sc), round(H * sc)),
                                                     interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_CUBIC)
            g = teacher.grey_of(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        for line in rec_json["lines"]:
            was = bool(line.get("text_ok"))
            line["text_ok"] = False
            if line["is_vertical"] or img is None:
                continue
            n_h += 1
            n_was += was
            box = teacher_box(line["bbox"], sc, g.shape[1], g.shape[0])
            if box is None:
                continue
            dark = teacher.line_dark(g, box)
            x, y, w, h = box
            ln = rec.read(np.ascontiguousarray(g[y:y + h, x:x + w]), invert=bool(dark))
            line["teacher2"] = ln.text
            if args.distill:
                ok = ln.conf_mean >= args.conf and ln.conf_min >= args.min_char and japanese_chars(norm(ln.text)) >= 2
                if ok and not agree(line["text"], ln.text):
                    chars = overrule(line["chars"], ln.text)
                    if chars is None:
                        ok = False
                    else:
                        line["text"], line["chars"], line["overruled"] = ln.text, chars, True
                line["text_ok"] = ok
            else:
                line["text_ok"] = agree(line["text"], line["teacher2"])
            n_now += line["text_ok"]
            n_both += was and line["text_ok"]
        rec_json.setdefault("meta", {})["teacher2"] = (f"second teacher at {args.frame}, "
                                                      + (f"distill {args.conf} / {args.min_char}" if args.distill else "agreement"))
        (args.out / js.name).write_text(json.dumps(rec_json, ensure_ascii=False, indent=1), encoding="utf-8")
        if (i + 1) % 500 == 0:
            print(f"[{i + 1}/{len(files)}] {n_now} of {n_h} horizontal lines agree", flush=True)
    print(f"done: {len(files)} records, {n_h} horizontal lines; text trusted before {n_was}, now {n_now} "
          f"(both {n_both}), in {args.out}")


if __name__ == "__main__":
    main()
