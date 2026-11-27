# ./meikiocr/cli.py

import argparse
import sys
import cv2
import json
import logging
import os
from .ocr import MeikiOCR
from . import __version__

def main():
    parser = argparse.ArgumentParser(
        description="High-speed, high-accuracy, local OCR for Japanese video games."
    )
    
    # Positional argument: Input image
    parser.add_argument("image_path", help="Path to the input image file.")
    
    # Optional arguments
    parser.add_argument("--output", "-o", help="Path to save the visualized image with bounding boxes.", default=None)
    parser.add_argument("--json", action="store_true", help="Output results in JSON format instead of plain text.")
    parser.add_argument("--det-threshold", type=float, default=None, help="Confidence threshold for text detection (default: 0.5, or 0.7 for a segmentation detector).")
    parser.add_argument("--rec-threshold", type=float, default=0.1, help="Confidence threshold for character recognition (default: 0.1).")
    parser.add_argument("--punct-factor", type=float, default=1.0, help="Confidence factor for punctuation (default: 1.0).")
    parser.add_argument("--provider", type=str, default=None, help="ONNX Runtime provider (e.g., 'CUDAExecutionProvider', 'CPUExecutionProvider').")
    parser.add_argument("--region", type=str, default=None, help="Read only this part of the image: X1,Y1,X2,Y2 in pixels.")
    parser.add_argument("--point", type=str, default=None, help="Print only the line under X,Y and the character there.")
    parser.add_argument("--window", type=str, default=None, help="With --point: read only a WxH window around the point.")
    parser.add_argument("--det-model", help="Local ONNX detector to use instead of the downloaded one (e.g. a trained segmentation detector).")
    parser.add_argument("--rec-model", help="Local ONNX horizontal recognizer to use instead of the downloaded one.")
    parser.add_argument("--vrec-model", help="Local ONNX vertical recognizer to use instead of the downloaded one.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    args = parser.parse_args()

    # Library warnings (e.g. an unavailable --provider) go to stderr
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")

    def ints(value, n, name):
        try:
            out = tuple(int(v) for v in value.split(","))
            assert len(out) == n
            return out
        except (ValueError, AssertionError):
            parser.error(f"{name} must be {n} comma-separated integers")

    if args.window and not args.point:
        parser.error("--window needs --point")

    region = None
    if args.region:
        try:
            region = tuple(int(v) for v in args.region.split(","))
            assert len(region) == 4
        except (ValueError, AssertionError):
            parser.error("--region must be X1,Y1,X2,Y2 (four integers)")

    # Verify file existence
    if not os.path.exists(args.image_path):
        print(f"Error: File '{args.image_path}' not found.", file=sys.stderr)
        sys.exit(1)

    # Load image
    image = cv2.imread(args.image_path, cv2.IMREAD_COLOR)
    if image is None:
        print(f"Error: Could not decode image '{args.image_path}'.", file=sys.stderr)
        sys.exit(1)

    # Initialize OCR
    try:
        ocr = MeikiOCR(provider=args.provider, det_model=args.det_model, rec_model=args.rec_model,
                       vrec_model=args.vrec_model)
    except Exception as e:
        print(f"Error initializing MeikiOCR: {e}", file=sys.stderr)
        sys.exit(1)

    # Run OCR
    if args.point:
        x, y = ints(args.point, 2, "--point")
        window = ints(args.window.replace("x", ","), 2, "--window") if args.window else None
        hit = ocr.ocr_at_point(image, x, y, window=window, det_threshold=args.det_threshold,
                               rec_threshold=args.rec_threshold, punct_conf_factor=args.punct_factor)
        if args.json:
            print(json.dumps(hit, ensure_ascii=False, indent=2))
        elif hit:
            print(hit['line']['text'])
            print(f"{hit['index']}\t{hit['line']['chars'][hit['index']]['char']}")
        sys.exit(0 if hit else 2)

    try:
        results = ocr.run_ocr(
            image,
            det_threshold=args.det_threshold,
            rec_threshold=args.rec_threshold,
            punct_conf_factor=args.punct_factor,
            region=region,
        )
    except ValueError as e:  # e.g. a --region outside the image
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    # Handle Output
    if args.json:
        print(json.dumps(results, ensure_ascii=False, indent=2))
    else:
        # Default behavior: Print recognized text lines
        valid_lines = [line['text'] for line in results if line['text']]
        if valid_lines:
            print('\n'.join(valid_lines))

    # Handle Visualization
    if args.output:
        vis_image = image.copy()
        for line in results:
            for char_info in line['chars']:
                x1, y1, x2, y2 = char_info['bbox']
                cv2.rectangle(vis_image, (x1, y1), (x2, y2), (0, 255, 0), 1)
        
        cv2.imwrite(args.output, vis_image)
        # Only print status if not in JSON mode to keep stdout clean for piping
        if not args.json:
            print(f"\nSaved visualization to {args.output}")

if __name__ == "__main__":
    main()