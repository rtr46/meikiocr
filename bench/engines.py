# ./bench/engines.py
"""OCR engines the benchmark can score.

Each engine's `run(image)` takes a BGR uint8 image and returns
`(results, det_boxes, ms)`:
    results    list of {'text', 'is_vertical', ...} in output (reading) order
    det_boxes  list of {'bbox': [x1, y1, x2, y2]}, index-aligned with results
    ms         OCR time in milliseconds: run_ocr's wall time for the Python
               package; the server-reported engine time (decode + detect +
               recognize, without HTTP) for Hotaru
"""

import json
import time
import urllib.error
import urllib.request

import cv2


class PythonEngine:
    """This repo's `meikiocr` package."""

    def __init__(self, provider=None, det_threshold=None, rec_threshold=0.1, punct_factor=1.0, models=None):
        import os

        from meikiocr import MeikiOCR

        self.ocr = MeikiOCR(provider=provider, **(models or {}))
        self.params = dict(det_threshold=det_threshold, rec_threshold=rec_threshold, punct_conf_factor=punct_factor)
        self.det_threshold = det_threshold
        self.describe = {
            "engine": "meikiocr-python",
            "provider": self.ocr.active_provider,
            "models": [os.path.basename(self.ocr.model_paths[k]) for k in ("det", "rec", "vrec")],
        }

    def run(self, image):
        t0 = time.perf_counter()
        results = self.ocr.run_ocr(image, **self.params)
        ms = (time.perf_counter() - t0) * 1000
        # run_ocr results are index-aligned with run_detection's boxes (same deterministic detector call)
        det_boxes = self.ocr.run_detection(image, conf_threshold=self.det_threshold)
        return results, det_boxes, ms

    def read(self, image, boxes):
        """Recognition only: reads the given line boxes ([x1, y1, x2, y2]) the way run_ocr reads detected ones."""
        det_boxes = [{"bbox": list(b)} for b in boxes]
        t0 = time.perf_counter()
        results = self.ocr._recognize_boxes(image, det_boxes, self.params["rec_threshold"],
                                            self.params["punct_conf_factor"])
        return results, det_boxes, (time.perf_counter() - t0) * 1000


def hotaru_to_results(ocr_result):
    """Converts a Hotaru `OcrResult` (src/shared/api.ts) into (results, det_boxes).

    Hotaru reports lines only through their characters, so a line's box is the
    union of its character boxes, and lines without characters are absent.
    """
    results, det_boxes = [], []
    for line in ocr_result.get("boxes", []):
        chars = line.get("chars", [])
        if not chars:
            continue
        x1 = min(c["x"] for c in chars)
        y1 = min(c["y"] for c in chars)
        x2 = max(c["x"] + c["w"] for c in chars)
        y2 = max(c["y"] + c["h"] for c in chars)
        results.append({
            "text": line.get("text", ""),
            "is_vertical": bool(line.get("vertical", False)),
            "chars": [{"char": c["c"], "bbox": [c["x"], c["y"], c["x"] + c["w"], c["y"] + c["h"]]} for c in chars],
        })
        det_boxes.append({"bbox": [x1, y1, x2, y2]})
    return results, det_boxes


class HotaruEngine:
    """A running Hotaru server (POST /api/ocr with a PNG body). Uses whatever engine/device it is set to."""

    def __init__(self, url, timeout=120):
        self.url = url.rstrip("/")
        self.timeout = timeout
        settings = self._get("/api/ocr/settings")
        self.describe = {"engine": "hotaru", "url": self.url, "hotaru_settings": settings}
        if not settings.get("ready"):
            raise RuntimeError(f"Hotaru OCR is not ready: {settings.get('error')}")

    def _get(self, route):
        with urllib.request.urlopen(self.url + route, timeout=self.timeout) as r:
            return json.load(r)

    def _ocr(self, image):
        ok, png = cv2.imencode(".png", image)
        if not ok:
            raise RuntimeError("PNG encoding failed")
        req = urllib.request.Request(self.url + "/api/ocr", data=png.tobytes(), method="POST",
                                     headers={"Content-Type": "image/png"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")
            raise RuntimeError(f"Hotaru /api/ocr failed ({e.code}): {body}") from None

    def run(self, image):
        t0 = time.perf_counter()
        out = self._ocr(image)
        wall = (time.perf_counter() - t0) * 1000
        results, det_boxes = hotaru_to_results(out)
        return results, det_boxes, out.get("engineMs", wall)
