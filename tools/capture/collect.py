# ./tools/capture/collect.py
"""
Collect unlabeled screenshots for teacher pseudo-labeling (training/pseudo_label.py).

From the screen while you play (Ctrl+C to stop):
    python tools/capture/collect.py screen --out training/shots --every 5

From video files (gameplay recordings, let's plays):
    python tools/capture/collect.py video playthrough.mp4 other.mkv --out training/shots --every 4

A frame is saved only when it differs enough from the last saved one (--min-change, the mean
absolute pixel difference on a small gray thumbnail, 0-255), so idle screens and slow pans don't
fill the folder with near-copies. Screen mode captures the primary monitor, or the --region given.
Frames are PNG (screen) or high-quality JPEG (video), named by source and time.

Keep this folder separate from any test set: pseudo-labeling is for training only.
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np


def thumb(img):
    return cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)


class Saver:
    def __init__(self, out, min_change):
        self.out, self.min_change, self.last, self.saved = out, min_change, None, 0
        out.mkdir(parents=True, exist_ok=True)

    def offer(self, img, name, ext):
        t = thumb(img)
        if self.last is not None and float(np.abs(t - self.last).mean()) < self.min_change:
            return False
        self.last = t
        params = [cv2.IMWRITE_JPEG_QUALITY, 95] if ext == ".jpg" else []
        cv2.imencode(ext, img, params)[1].tofile(str(self.out / f"{name}{ext}"))
        self.saved += 1
        return True


def from_screen(args, saver):
    from PIL import ImageGrab
    bbox = tuple(args.region) if args.region else None
    print(f"capturing every {args.every} s into {args.out} (Ctrl+C to stop)", flush=True)
    try:
        while True:
            t0 = time.time()
            img = cv2.cvtColor(np.asarray(ImageGrab.grab(bbox=bbox)), cv2.COLOR_RGB2BGR)
            if saver.offer(img, time.strftime("screen-%Y%m%d-%H%M%S"), ".png"):
                print(f"\rsaved {saver.saved}", end="", flush=True)
            time.sleep(max(0.0, args.every - (time.time() - t0)))
    except KeyboardInterrupt:
        print(f"\nstopped: {saver.saved} screenshots in {args.out}")


def from_videos(args, saver):
    for path in args.videos:
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            print(f"can't open {path}", file=sys.stderr)
            continue
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        step = max(1, int(round(fps * args.every)))
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        before = saver.saved
        for i in range(0, frames or 10**9, step):
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, img = cap.read()
            if not ok:
                break
            saver.offer(img, f"{path.stem[:40]}-{int(i / fps):06d}s", ".jpg")
        cap.release()
        print(f"{path.name}: {saver.saved - before} frames")
    print(f"done: {saver.saved} frames in {args.out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["screen", "video"])
    ap.add_argument("videos", nargs="*", type=Path, help="video files (video mode)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--every", type=float, default=5.0, help="seconds between frames")
    ap.add_argument("--min-change", type=float, default=6.0, help="skip frames closer than this to the last saved one")
    ap.add_argument("--region", type=int, nargs=4, metavar=("X1", "Y1", "X2", "Y2"), help="screen mode: capture only this rectangle")
    args = ap.parse_args()
    saver = Saver(args.out, args.min_change)
    if args.mode == "screen":
        from_screen(args, saver)
    elif not args.videos:
        ap.error("video mode needs at least one video file")
    else:
        from_videos(args, saver)


if __name__ == "__main__":
    main()
