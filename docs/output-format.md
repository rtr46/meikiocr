# Output format

`run_ocr`, `run_recognition` and `meikiocr --json` all return a **list of line objects**.

```json
[
  {
    "text": "ナルホド",
    "chars": [
      { "char": "ナ", "bbox": [412, 830, 447, 868], "conf": 0.97 },
      { "char": "ル", "bbox": [449, 831, 483, 868], "conf": 0.95 },
      { "char": "ホ", "bbox": [486, 830, 521, 869], "conf": 0.96 },
      { "char": "ド", "bbox": [523, 829, 559, 869], "conf": 0.94 }
    ],
    "is_vertical": false
  }
]
```

(The values above are only an illustration.)

## Line object

| Field | Type | Meaning |
| --- | --- | --- |
| `text` | `str` | The recognized characters joined in reading order. May be `""`. |
| `chars` | `list` | One entry per character in `text`, in the same order |
| `is_vertical` | `bool` | `true` if the line was treated as vertical text (its detected box was taller than wide) |

## Character object

| Field | Type | Meaning |
| --- | --- | --- |
| `char` | `str` | A single Unicode character |
| `bbox` | `[int, int, int, int]` | `[x1, y1, x2, y2]` in input-image pixels (crop pixels for `run_recognition`) |
| `conf` | `float` | Recognition confidence, roughly 0 to 1. Already multiplied by `punct_conf_factor` for punctuation. |

## Ordering guarantees

- **Blocks** of lines (a dialogue box's wrapped rows, a block of columns) aren't part of the line output. `group_blocks(results)` computes them; see [python-api.md](python-api.md).
- **Lines** follow the detection order, which is reading order. Horizontal lines go top to bottom, then left to right when their top edges are equal. Vertical columns that overlap vertically and stand close together (less than 1.5 column widths apart) form a block read right to left. Each row and each block is placed by its top edge. There's no detection of multi-column page layouts beyond that.
- **Characters** within a line are sorted along the reading axis: by `x1` for horizontal lines, by `y1` for vertical lines. The only exception is the `SWAPPED_PAIRS` fix (see [architecture.md](architecture.md#5-swapped-pair-correction)), which swaps the `char` values of two adjacent entries without moving their boxes.
- In `run_ocr`, `results[i]` corresponds to the `i`-th detection box, so the list length equals the number of detected boxes. That's why lines with empty text are kept rather than removed.

## Invariants useful for consumers

- `len(line["chars"]) == len(line["text"])` and `line["text"] == "".join(c["char"] for c in line["chars"])`.
- Character boxes of a line can overlap a little, because overlap resolution allows up to 30% overlap along the reading axis.
- Line boxes are **not** included in `run_ocr` output. To get them, call `run_detection` (same detection, same order), or take the union of a line's character boxes.
