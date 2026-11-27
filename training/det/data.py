# ./training/det/data.py
"""Training data for the segmentation text detector.

Each item is a random crop of a screen, scaled as inference scales it (long side limited to a max side
of 960, 1280 or 1600, never enlarged; a 2560-wide screen read at 1280 halves its text) with +-30%
jitter, plus augmentation, and its targets:
    kernel  1 inside every line box shrunk by SEG_SHRINK of its thickness per side (meikiocr/ocr.py)
    mask    0 where the loss is ignored: lines cut by the crop edge, and a pseudo-label's ignore regions;
            the loss weight elsewhere: 1, or negative_weight on a pseudo-label's negatives (what the teacher
            says isn't text: the student's false finds, furigana)
The screens are synthetic, rendered on the fly by tools/synth/screens.py (optionally on game-art
backgrounds, with UI icon rows and game lettering), or teacher-labeled real screenshots
(training/pseudo_label.py). Images are BGR in [0, 1], as the pipeline feeds them; the model normalizes
internally.
"""

import math
import random
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "synth"))
sys.path.insert(0, str(ROOT))

from meikiocr.ocr import SEG_SHRINK  # noqa: E402


def kernel_targets(boxes, width, height, stride, shrink=SEG_SHRINK, ignore=(), negatives=(), neg_weight=1.0):
    """Kernel and loss-mask maps of size (height/stride, width/stride) for line boxes in pixels.

    Each box is shrunk by shrink * thickness per side and rasterized onto map cells
    (a kernel smaller than a cell still marks the cell holding its centre). Boxes in
    `ignore` are masked out of the loss instead of drawn. The background cells of
    `negatives` that aren't masked weigh neg_weight in the loss instead of 1.
    """
    mh, mw = math.ceil(height / stride), math.ceil(width / stride)
    kernel = np.zeros((mh, mw), np.float32)
    mask = np.ones((mh, mw), np.float32)

    def cells(x1, y1, x2, y2):
        cx1, cy1 = int(math.floor(x1 / stride)), int(math.floor(y1 / stride))
        cx2, cy2 = int(math.ceil(x2 / stride)), int(math.ceil(y2 / stride))
        cx1, cy1 = max(0, min(cx1, mw - 1)), max(0, min(cy1, mh - 1))
        return cx1, cy1, max(cx1 + 1, min(cx2, mw)), max(cy1 + 1, min(cy2, mh))

    for x1, y1, x2, y2 in boxes:
        t = min(x2 - x1, y2 - y1)
        if t <= 0:
            continue
        d = shrink * t
        kx1, ky1, kx2, ky2 = x1 + d, y1 + d, x2 - d, y2 - d
        # cell i covers [i*stride, (i+1)*stride): mark it when its centre lies in the kernel
        cx1, cy1 = max(0, math.ceil(kx1 / stride - 0.5)), max(0, math.ceil(ky1 / stride - 0.5))
        cx2, cy2 = min(mw, math.floor(kx2 / stride - 0.5) + 1), min(mh, math.floor(ky2 / stride - 0.5) + 1)
        if cx2 <= cx1 or cy2 <= cy1:  # thinner than a cell: mark the centre cell
            cx = min(mw - 1, max(0, int((kx1 + kx2) / 2 / stride)))
            cy = min(mh - 1, max(0, int((ky1 + ky2) / 2 / stride)))
            cx1, cy1, cx2, cy2 = cx, cy, cx + 1, cy + 1
        kernel[cy1:cy2, cx1:cx2] = 1.0
    for x1, y1, x2, y2 in ignore:
        cx1, cy1, cx2, cy2 = cells(x1, y1, x2, y2)
        mask[cy1:cy2, cx1:cx2] = 0.0
        kernel[cy1:cy2, cx1:cx2] = 0.0
    for x1, y1, x2, y2 in negatives:
        cx1, cy1, cx2, cy2 = cells(x1, y1, x2, y2)
        m, k = mask[cy1:cy2, cx1:cx2], kernel[cy1:cy2, cx1:cx2]
        m[(m > 0) & (k == 0)] = neg_weight
    return kernel, mask


def crop_boxes(boxes, x0, y0, w, h, keep=0.6):
    """Boxes moved into a crop at (x0, y0) of size w x h: (kept, ignored).

    A box with less than `keep` of its area inside the crop is ignored (its
    visible part is masked out of the loss) rather than taught as a line.
    """
    kept, ignored = [], []
    for x1, y1, x2, y2 in boxes:
        cx1, cy1 = max(x1, x0) - x0, max(y1, y0) - y0
        cx2, cy2 = min(x2, x0 + w) - x0, min(y2, y0 + h) - y0
        if cx2 <= cx1 or cy2 <= cy1:
            continue
        frac = (cx2 - cx1) * (cy2 - cy1) / max(1e-6, (x2 - x1) * (y2 - y1))
        (kept if frac >= keep else ignored).append((cx1, cy1, cx2, cy2))
    return kept, ignored


def augment(rng, img):
    """Photometric augmentation of a BGR uint8 image (capture artefacts, colour shifts)."""
    if rng.random() < 0.5:
        alpha, beta = rng.uniform(0.7, 1.3), rng.uniform(-30, 30)
        img = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)
    if rng.random() < 0.2:
        img = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    if rng.random() < 0.15:
        img = 255 - img
    if rng.random() < 0.3:
        ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(40, 90)])
        img = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    if rng.random() < 0.2:
        noise = np.random.default_rng(rng.randrange(2**32)).normal(0, rng.uniform(2, 10), img.shape)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return img


class ScreenSampler:
    """Draws (image, kernel, mask) training crops from synthetic screens and, with `pseudo` (records from
    training/pseudo_label.load_pseudo), from teacher-labeled real screenshots a `pseudo_ratio` of the time;
    their "ignore" regions are masked out of the loss, and their "negatives" weigh `negative_weight`, with
    `negative_crops` of a screen's crops centred on one. Picklable for DataLoader workers."""

    def __init__(self, crop=640, stride=2, max_sides=(960, 1280, 1600), jitter=1.3, seed=1, crops_per_screen=3,
                 pseudo=(), pseudo_ratio=0.0, art_ratio=0.0, icon_ratio=0.0, styled_ratio=0.0, tight_ratio=0.0,
                 spaced_ratio=0.0, spaced_gap=1.5, spaced_icons=0.0, negative_weight=1.0, negative_crops=0.0):
        self.crop, self.stride, self.max_sides, self.jitter, self.seed = crop, stride, max_sides, jitter, seed
        self.crops_per_screen = crops_per_screen
        self.pseudo, self.pseudo_ratio = list(pseudo), pseudo_ratio if pseudo else 0.0
        self.art_ratio = art_ratio  # synthetic screens on procedural game art (tools/synth/art.py)
        self.icon_ratio, self.styled_ratio = icon_ratio, styled_ratio  # UI icons, game lettering (game_ui.py)
        self.tight_ratio = tight_ratio  # blocks whose rows almost touch (dense dialogue)
        self.spaced_ratio = spaced_ratio  # rows of separate items far apart (buttons, a name beside its line)
        self.spaced_gap = spaced_gap  # ...at least this many text sizes apart
        self.spaced_icons = spaced_icons  # share of those rows with a UI icon before each item (▶ AUTO ▶▶ SKIP)
        self.negative_weight, self.negative_crops = negative_weight, negative_crops  # pseudo-labels' negatives
        self._corpus = self._fonts = None

    def _setup(self):
        if self._corpus is None:
            from generate import Corpus, find_fonts
            self._corpus, self._fonts = Corpus.default(), find_fonts()

    def sample(self, rng):
        """One (image, kernel, mask) crop."""
        return self.samples(rng)[0]

    def samples(self, rng):
        """`crops_per_screen` crops of one rendered screen, each at its own scale and position
        (rendering is the slow part, so each screen is used more than once)."""
        if self.pseudo and rng.random() < self.pseudo_ratio:
            rec = rng.choice(self.pseudo)
            data = np.fromfile(rec["image_path"], np.uint8)  # non-ASCII paths: cv2.imread can't open them on Windows
            screen = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
            if screen is not None:
                return [self._crop(rng, screen, rec["lines"], rec.get("ignore", ()), rec.get("negatives", ()))
                        for _ in range(self.crops_per_screen)]
        from screens import make_screen
        self._setup()
        pil, lines = make_screen(rng, self._corpus, self._fonts, art_ratio=self.art_ratio, icon_ratio=self.icon_ratio,
                                 styled_ratio=self.styled_ratio, tight_ratio=self.tight_ratio,
                                 spaced_ratio=self.spaced_ratio, spaced_gap=self.spaced_gap,
                                 spaced_icons=self.spaced_icons)
        screen = np.asarray(pil)[:, :, ::-1]  # RGB -> BGR
        return [self._crop(rng, screen, lines) for _ in range(self.crops_per_screen)]

    def _crop(self, rng, img, lines, ignore=(), negatives=()):
        h, w = img.shape[:2]
        s = min(1.0, rng.choice(self.max_sides) / max(w, h))
        s *= math.exp(rng.uniform(-math.log(self.jitter), math.log(self.jitter)))
        nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        scale_box = lambda b: [v * nw / w if i % 2 == 0 else v * nh / h for i, v in enumerate(b)]
        boxes = [scale_box(l["bbox"]) for l in lines]
        ignore = [scale_box(b) for b in ignore]
        negatives = [scale_box(b) for b in negatives]

        c = self.crop
        if negatives and rng.random() < self.negative_crops:  # an icon in a corner that near-line crops miss
            bx = rng.choice(negatives)
            cx, cy = (bx[0] + bx[2]) / 2 + rng.uniform(-c / 3, c / 3), (bx[1] + bx[3]) / 2 + rng.uniform(-c / 3, c / 3)
            x0, y0 = int(cx - c / 2), int(cy - c / 2)
        elif boxes and rng.random() < 0.8:  # centre most crops near a line, so crops aren't mostly background
            bx = rng.choice(boxes)
            cx, cy = (bx[0] + bx[2]) / 2 + rng.uniform(-c / 3, c / 3), (bx[1] + bx[3]) / 2 + rng.uniform(-c / 3, c / 3)
            x0, y0 = int(cx - c / 2), int(cy - c / 2)
        else:
            x0, y0 = rng.randint(0, max(0, nw - c)), rng.randint(0, max(0, nh - c))
        x0, y0 = max(0, min(x0, nw - c)), max(0, min(y0, nh - c))
        canvas = np.zeros((c, c, 3), np.uint8)
        part = img[y0:y0 + c, x0:x0 + c]
        canvas[:part.shape[0], :part.shape[1]] = part
        kept, ignored = crop_boxes(boxes, x0, y0, c, c)
        ignored += crop_boxes(ignore, x0, y0, c, c, keep=0.0)[0]  # every visible part of an ignore region
        negatives = crop_boxes(negatives, x0, y0, c, c, keep=0.0)[0]
        canvas = augment(rng, canvas)
        kernel, mask = kernel_targets(kept, c, c, self.stride, ignore=ignored, negatives=negatives,
                                      neg_weight=self.negative_weight)
        return canvas, kernel, mask


try:  # torch is only needed for training; the target functions above work without it
    import torch
    from torch.utils.data import IterableDataset, get_worker_info
except ImportError:  # pragma: no cover
    torch, IterableDataset = None, object


class ScreenDataset(IterableDataset):
    """Endless crops from `sampler`, seeded per DataLoader worker. Module-level so Windows workers can unpickle it."""

    def __init__(self, sampler):
        self.sampler = sampler

    def __iter__(self):
        info = get_worker_info()
        wid = info.id if info else 0
        rng = random.Random(self.sampler.seed * 100003 + wid * 7919 + random.randrange(1 << 30))
        while True:
            for img, kernel, mask in self.sampler.samples(rng):
                yield (torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))).float() / 255.0,
                       torch.from_numpy(kernel)[None], torch.from_numpy(mask)[None])
