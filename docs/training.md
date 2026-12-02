# Training

Model training lives in `training/` and uses its own venv (`.venv-train`, see `training/requirements.txt`). It isn't shipped to PyPI. There are two kinds of model: the segmentation text detector (`training/det/`) and character recognizer students (`training/rec/`, vertical or horizontal).

```bash
.venv-train/Scripts/python training/det/train.py --name run1 --iters 20000
.venv-train/Scripts/python training/det/train.py --name run1 --iters 20000 --resume
.venv-train/Scripts/python training/rec/train.py --name vrec1 --vertical --iters 60000
.venv-train/Scripts/python training/watch.py run1          # browser dashboard (any venv; stdlib only)
```

How the pieces fit together (teacher, synthetic data, pseudo-labels, students) is drawn in [distillation.md](distillation.md).

`--resume` continues from `runs/<name>/last.pt`, which is saved every 1000 iterations. Ctrl+C stops a run cleanly. `--init <checkpoint>` starts from another run's weights (fine-tuning).

Memory: every DataLoader worker holds its own copy of the corpus and fonts (~700 MB each). On a 24 GB machine, two runs at once with 8 + 6 workers ran out of commit memory once something else also ran (Windows error 1455). Two runs at once also share the GPU, so each goes at about half speed.

## The segmentation detector

`training/det/` trains a DBNet-style detector to replace D-FINE's 960x544, 64-box detector:

- **Model** (`model.py`): an ImageNet-pretrained MobileNetV3 (`--variant small` or `large`), a light FPN (1x1 laterals summed top-down) and a depthwise-separable head. It outputs a text-kernel probability map at stride 2 (or 4). Input is BGR in [0, 1] at any size that's a multiple of 32; normalization is inside the graph. Small/stride 2 has 0.98 M parameters (a 3.9 MB ONNX file).
- **Targets** (`data.py`): each line box shrunk by `SEG_SHRINK` (0.2) of its thickness per side. A cell is positive when its centre lies in a kernel, and a kernel thinner than a cell still marks its centre cell, so 9 px text keeps a kernel. Boxes cut by a crop are masked out instead of being learned as background.
- **Data**: each screen is scaled as the pipeline would scale it (long side 960/1280/1600, ±30%), then 640 px crops are taken, mostly near text. The screens are:
  - synthetic, rendered on the fly by `tools/synth/screens.py`: dialogue, menus, vertical blocks, labels, dense UI text and clutter, with 35% of text at 9-12 px;
  - with `--art-ratio`, on procedural game-art backgrounds (`tools/synth/art.py`: Bayer dithering, upscaled pixel art, outlined cartoon shapes and figures, foliage, stroke clusters). These are hard negatives; without them the detector boxed game art as text;
  - with `--icon-ratio`, with rows and grids of UI icons, which are never labels. `--styled-ratio` adds game lettering (gradient fills, thick double outlines, drop shadows, bouncing letters) for titles, signs and some blocks (`tools/synth/game_ui.py`);
  - with `--tight-ratio`, that share of blocks has rows (or columns) almost touching, 0-20% of the text size apart, as in dense RPG dialogue;
  - with `--spaced-ratio`, that share of horizontal blocks sets separate items on one row, 1.5-4 text sizes apart, each labelled as its own line: a corpus line split at its spaces, a speaker's name beside their line, or buttons (AUTO, SKIP, LOG, はい, いいえ...). 43% of corpus lines contain a full-width space and are drawn as one line, so without these the detector learned to join anything on a row. `--spaced-gap` sets the minimum gap. With `--spaced-icons`, that share of those blocks puts an unlabelled UI icon just before each item, and the items sit closer (0.3-1.5 text sizes from one item to the next icon), like the button bars of real games (▶ AUTO ▶▶ SKIP 💬 LOG), whose icons bridged the gap;
  - with `--pseudo-dir`, teacher-labelled real screenshots (see below). Their `ignore` regions are masked out of the loss. Their `negatives` (`pseudo_label.py --teacher-authority`, game frames only: the student's false finds and furigana) are background whose cells weigh `--negative-weight` in the loss, and `--negative-crops` of a frame's crops are centred on one. Hearts and button glyphs sit in screen corners that the crops near text rarely reach.
- **Validation** (`--val-data`, plus any `--extra-val`; with extra sets, best.pt is chosen by their mean F1):
  - `bench/data/det-val`: plain screens, `tools/synth/screens.py --count 200 --seed 1000`.
  - `det-val-art`: `--seed 2000 --art-ratio 1.0`.
  - `det-val-ui`: `--seed 3000 --icon-ratio 1.0 --styled-ratio 0.6`.
  - `det-val-tight`: `--count 150 --seed 4000 --tight-ratio 1.0`.
  - `det-val-spaced`: `--count 150 --seed 6000 --spaced-ratio 1.0`. `det-tight-ft` scores F1 0.161 there (15.4 false boxes per screen: it joins each row), D-FINE 0.593.
  - `det-val-iconrows`: `--count 150 --seed 7000 --spaced-ratio 1.0 --spaced-gap 2.0 --spaced-icons 1.0`.
  - A held-out game: pseudo-labels of frames from a video never trained on, with `pseudo_label.py --teacher-boxes --demote-persistent`.
  - `bench/det_eval.py <set> --det-model det-seg.onnx` gives the same numbers for an exported ONNX model.
- **Loss** (`loss.py`): BCE with 3:1 hard-negative mining, plus dice.
- **Export** (`export.py`): `python training/det/export.py training/runs/<name>/best.pt --out det-seg.onnx` writes ONNX with dynamic N/H/W and checks it against PyTorch at four sizes. Load it with `MeikiOCR(det_model="det-seg.onnx")` or `bench/evaluate.py --det-model det-seg.onnx`; meikiocr recognizes a detector with one 4-D output as a segmentation detector (see [architecture.md](architecture.md#segmentation-detector)).

First run, `small-s2-20k` (`--variant small --stride 2 --iters 20000`, batch 12, lr 2e-3, about 80 minutes on a GTX 1070):

| iter | precision | recall | F1 | recall 9-15 px | 16-23 px | 24+ px |
| --- | --- | --- | --- | --- | --- | --- |
| 2000 | 0.851 | 0.818 | 0.834 | 0.761 | 0.927 | 0.989 |
| 10000 | 0.916 | 0.917 | 0.916 | 0.893 | 0.959 | 0.996 |
| 20000 | 0.937 | 0.931 | 0.934 | 0.907 | 0.980 | 0.998 |

Its benchmark results against D-FINE are in [benchmark.md](benchmark.md#segmentation-detector). On real game screenshots, though, it boxed game art as text: 451 lines on a dithered PC-98 screen where there is one. A longer run on the same data wouldn't fix that, so the next versions are fine-tunes that add data. Each starts from the previous one (`--init`), runs 10000 iterations at lr 3e-4 (`det-art-ft`: 5e-4) and is scored by `bench/det_eval.py` on the exported model. F1 at IoU 0.5, false boxes per screen in brackets, all with the seg post-processing as it was during training (threshold 0.5, no band split or fragment merge):

| Run | Added data | Plain | Art | UI | Tight | Held-out game |
| --- | --- | --- | --- | --- | --- | --- |
| upstream D-FINE | | 0.866 (0.97) | 0.825 (0.81) | 0.828 (1.50) | 0.741 (1.32) | its own labels |
| `small-s2-20k` | (synthetic screens) | 0.968 (0.59) | 0.248 (83.0) | 0.782 (5.77) | 0.762 (2.51) | 0.324 (2.73) |
| `det-art-ft` | 40% art screens | **0.969** (0.56) | **0.939** (0.93) | 0.810 (4.86) | 0.801 (2.46) | 0.705 (0.37) |
| `det-real-ft` | 30% art, 30% pseudo-labelled game frames | 0.966 (0.61) | 0.938 (0.96) | 0.810 (4.75) | 0.785 (2.37) | **0.794 (0.11)** |
| `det-ui-ft` | + 40% icon rows, 30% game lettering, tiled-teacher frames | 0.961 (0.68) | 0.924 (1.12) | **0.929 (0.99)** | 0.733 (2.91) | 0.740 (0.21) |
| `det-tight-ft` @4k | + 35% tight blocks (icons 30%, lettering 20%) | 0.960 (0.69) | 0.927 (1.06) | 0.927 (0.98) | 0.799 (2.01) | 0.777 (0.17) |
| `det-tight-ft` @10k | | 0.960 (0.70) | 0.928 (0.99) | **0.929** (1.01) | **0.801 (1.92)** | 0.761 (0.19) |
| `det-tight-ft` @4k, current post-processing | | 0.965 (0.47) | 0.941 (0.47) | 0.949 (0.40) | 0.903 (0.86) | 0.851 (0.03) |
| `det-spaced-ft` @8k | + 30% spaced rows (from `det-tight-ft` @4k) | 0.942 (1.27) | 0.906 (1.62) | 0.904 (1.57) | 0.774 (2.80) | 0.776 (0.13) |
| `det-spaced-ft` @8k, current post-processing | | 0.957 (0.76) | 0.932 (0.80) | 0.936 (0.68) | 0.895 (1.14) | 0.816 (0.07) |
| `det-spaced2-ft` @6k | + 20% spaced rows, 2-4 sizes apart (from `det-tight-ft` @4k) | 0.950 (1.01) | 0.914 (1.45) | 0.914 (1.31) | 0.777 (2.48) | 0.853 (0.06) |
| `det-spaced2-ft` @6k, current post-processing | | 0.962 (0.59) | 0.936 (0.70) | 0.941 (0.60) | 0.900 (1.03) | 0.868 (0.03) |
| `det-icons-ft` @6k | + half the spaced rows with an icon before each item (from `det-spaced2-ft` @6k) | 0.942 (1.25) | 0.909 (1.64) | 0.911 (1.44) | 0.796 (2.23) | 0.763 (0.19) |
| **`det-icons-ft` @6k, current post-processing** | | 0.958 (0.67) | 0.936 (0.68) | 0.942 (0.60) | 0.908 (0.83) | 0.835 (0.05) |

- The data columns are `det-val`, `det-val-art`, `det-val-ui` and `det-val-tight`. The held-out game is `training/pseudo/val-steinsgate-tt`: 150 Steins;Gate frames labelled by the tiled upstream teacher. The training frames come from four other videos. Its labels are the upstream detector's own boxes, so a detector that finds real text the upstream one misses can be counted wrong.
- `det-ui-ft` and `det-tight-ft` train on `training/pseudo/games-tiled`, the same frames labelled by the tiled teacher, which catches more of dense text than the teacher at its own 960x544.
- On these sets the tight-block fine-tune barely moves F1 (0.785 -> 0.801 on tight blocks). The bigger change is in the map: rows stay apart enough for the band split (`_split_bands`) to cut them, which is why the current post-processing gains far more on `det-tight-ft` than on `det-real-ft` (real games line CER 0.210 against 0.451, see [benchmark.md](benchmark.md#hand-labelled-real-screenshots)).
- With the current post-processing, `det-tight-ft` @4k (its best.pt, chosen by mean validation F1) and @10k tie on the validation sets (mean F1 0.922 and 0.921). @4k reads the real game screenshots better (line CER 0.210 against 0.247), so it's the candidate.

`det-spaced-ft` (`--spaced-ratio 0.3`, items 1.5-4 text sizes apart) learns the spaced rows (`det-val-spaced` F1 0.161 -> 0.911 with the current post-processing) but loses 0.008-0.035 F1 on every other set, with more false boxes: it also splits ordinary lines at a full-width space (1 text size), too close to its 1.5 minimum. On the real screenshots it detects better (games precision / recall 0.898 / 0.869 against 0.866 / 0.844, desktop recall 0.856 against 0.800) and reads desktop pages better (line CER 0.228 against 0.256), but in Firefly it reads the game screens worse (page CER 0.202 against 0.186). It stays a candidate (`training/release/cand-spaced8k`); `det-spaced2-ft` tries items at least 2 text sizes apart (`--spaced-gap 2.0`) in 20% of blocks.

`det-spaced2-ft` (best.pt @6k) loses less on the other sets (0.003-0.008 F1 with the current post-processing; held-out game 0.851 -> 0.868) and scores 0.863 on `det-val-spaced`, whose items start 1.5 sizes apart. On the real screenshots, with `hrec-latin` and `vrec-ft`, it's better on desktop (page CER 0.193 -> 0.186, line CER 0.244 -> 0.214, small-text recall 0.540 -> 0.683; in Firefly 0.193 -> 0.186) and worse on games (page CER 0.185 -> 0.194; in Firefly 0.184 -> 0.200). Its last checkpoint (@10k) is worse on both. It now splits a speaker's name from their line, but the AUTO / SKIP / LOG bar and a reply option's button row stay joined: an icon sits right before each label and bridges the gap. `det-icons-ft` adds such rows (`--spaced-icons 0.5`, from `det-spaced2-ft` @6k).

`det-icons-ft` (6000 iterations; best.pt is the last) learns part of it (`det-val-iconrows` F1 0.117 -> 0.674, `det-val-spaced` 0.863 -> 0.883), the other synthetic sets stay within 0.004 F1 or improve (tight blocks 0.900 -> 0.908); the held-out game drops 0.868 -> 0.835. It's the best detector on the real screenshots so far, on both sets and in both engines, with `hrec-latin` and `vrec-ft` (against `det-tight-ft` @4k):

| | Games: page CER | line CER | recall | Desktop: page CER | line CER | recall |
| --- | --- | --- | --- | --- | --- | --- |
| meikiocr, `det-tight-ft` @4k | 0.185 | 0.203 | 0.844 | 0.193 | 0.244 | 0.800 |
| meikiocr, `det-icons-ft` | **0.167** | **0.176** | **0.885** | **0.179** | 0.210 | **0.875** |
| Firefly, `det-tight-ft` @4k | 0.184 | 0.200 | 0.836 | 0.193 | 0.243 | 0.800 |
| Firefly, `det-icons-ft` | 0.180 | 0.185 | 0.852 | **0.179** | **0.207** | **0.875** |

It replaces `det-tight-ft` @4k in the package. The AUTO / SKIP / LOG bar is still one box: its icons light up in the map as if they were characters (▶ is one), and the items are only ~0.5 text sizes apart.

Remaining weak spots: large stylized logos and signs, cartoon faces on busy title screens boxed as characters, buttons cut off at the screen edge, and furigana merged with its line.

**Round 8: rtr46's models judge the training games** (`pseudo_label.py --teacher-authority`, see below). Both runs start from `det-icons-ft` with its config and add `--negative-weight 3 --negative-crops 0.3`:
- `det-auth-ft` (A) is taught only what isn't text: the student's extra boxes and furigana.
- `det-auth-tb-ft` (B) is also taught the lines only the teacher found (`--teacher-boxes`).

They're scored with the current recognizers in meikiocr (CPU, `--iou 0.3`); the last four columns are page CER:

| | held-out games: recall | precision | page CER | Taiko | game screenshots | desktop pages |
| --- | --- | --- | --- | --- | --- | --- |
| `det-icons-ft` | 0.869 | 0.827 | 0.264 | 0.638 | 0.167 | **0.179** |
| `det-auth-ft` (A) | 0.844 | **0.888** | **0.249** | **0.633** | 0.192 | 0.192 |
| `det-auth-tb-ft` (B) | **0.900** | 0.842 | 0.261 | 0.634 | **0.164** | 0.190 |

- **A** leaves icons alone. Held-out precision rose from 0.827 to 0.888, above rtr46's detector (0.858). It's the best on the held-out games, but it finds fewer lines everywhere, which costs it on the game screenshots and desktop pages.
  - The synthetic icon rows agree: `det-val-iconrows` F1 0.674 -> 0.738.
  - The other validation sets stay within 0.005.
- **A's speed is unchanged.** Its graph is the same as `det-icons-ft`'s; only the weights differ. A clean timing (median per screen, passes 2-3, nothing else running) gave 143 against 148 ms on game screenshots, 169 against 177 on the held-out games, 190 against 231 on Taiko and 560 against 513 on desktop pages. The desktop figure rests on 5 pages whose passes varied by more than that.
  - The dashboard's 2x (`ms_per_image`) was measured while labelling ran on the same CPU.
- **B** gets the lines back (held-out recall 0.900, the best) and is the best on the game screenshots. But 282 of the 610 lines only the teacher found were counters, button glyphs and the minimap's "N", so it relearned to box icons. The miss rule now needs 2+ kana/kanji. Run C (`det-auth-tbj-ft`, the fixed labels) and run D (`det-auth5-ft`, plus SpongeBob as a fifth game) test it.
- **E** (`det-auth-all-ft`) is run C's recipe on every frame of its four games: 6,108 frames against C's 1,129 (350 per game), labelled the same way. It learned the icons better and some text worse. Page CER with the R4 reader, against run C:
  - Zelda 0.498 -> 0.399, better on 9 frames and worse on none. It stops boxing the hearts, and the line beside the ZR button no longer stretches over it. rtr46's models get 0.426 there.
  - Final Fantasy 0.114 -> 0.132: it cuts the ellipsis off lines like "レイン：……。", since a dot run looks like the icon junk it learned to leave out.
  - Steins;Gate 0.134 -> 0.133, game screenshots 0.164 -> 0.171, desktop pages 0.179 -> 0.180, Taiko 0.624 -> 0.651.
  - Held-out games overall 0.185 -> 0.176, precision 0.857 -> 0.878. The validation sets move within about 0.01 (Steins;Gate frames 0.853 -> 0.860).
- Firefly's Desktop pages set ships A (branch `feat/desktop-detector-icons`). Measured there: held-out games 0.267 -> 0.248 (precision 0.827 -> 0.888), desktop pages 0.179 -> 0.193, game screenshots 0.180 -> 0.198.

## Recognizer students

`training/rec/` trains drop-in replacements for the upstream recognizers. A student keeps their ONNX contract exactly: inputs `images` and `orig_target_sizes`; outputs `char_codes`, `boxes` and `scores`, the top 24 (vertical) or 48 (horizontal) by score. It also uses the teacher's 4372-code-point vocabulary (`char_code_lut`, read from the upstream model by `vocab.py`). Load one with `MeikiOCR(vrec_model=...)` / `rec_model=...` or `bench/evaluate.py --vrec-model`; Firefly takes it as `recognize-vertical.onnx` / `recognize.onnx`.

- **Model** (`model.py`, 1.84 M parameters; the teacher recognizers have 3.2-4.6 M):
  - a small MobileNetV2-style CNN collapses the 32 px thickness;
  - two transformer layers read along the line;
  - per-slot heads (one slot per 4 px) predict a character-centre heat map, the class, and the character's box.
  - Decoding is in the graph: a slot whose heat is a local maximum is a character, with score heat × class probability.
  - Vertical inputs are transposed and read by the same network.
- **Data** (`data.py`):
  - Lines are rendered on the fly with the synth fonts, panels and effects, at 9-48 px.
  - Each line is boxed the way a detector would box it: each side moved by a random fraction of the thickness, so neighbours intrude and edges clip.
  - Lines are then cut by the pipeline's own `_plan_*_segments` and `_crop_interpolation`, so the student sees exactly what inference feeds it.
  - Vertical text includes the forms the benchmark generator can't draw (ー「」…～ rotated, small kana and 、。 top-right).
  - A character more than 60% inside a piece is a target. One 25-60% inside is masked out of the loss.
  - Corpus lines that appear in any `bench/data/*` set are never used.
  - With `--latin-ratio`, that share of horizontal lines is Latin-script text from `tools/synth/latin.py`: English sentences, URLs, file paths, commands and code, numbers, dates and prices, random letters, and product names inside Japanese ("VSCodeで..."). The vocabulary has no class for `+ - < = >`, so they're never drawn.
- **Validation**:
  - The sets are `bench/data/rec-val-v` and `rec-val-h`: `tools/synth/generate.py --count 300 --seed 5000 --vertical-ratio 1.0`, and `--seed 5001 --vertical-ratio 0.0`.
  - The student is scored through `MeikiOCR._recognize_boxes`, so cutting, segments and NMS are the pipeline's. It reads ground-truth boxes widened by 0.1 of the thickness per side, as the seg detector boxes them.
  - Reported metrics: character precision/recall/F1 (by longest common subsequence), CER by size, and how often the first character is missed. The teacher's numbers on the same boxes are logged at the start.
- **Export**: `python training/rec/export.py training/runs/<name>/best.pt --out vrec.onnx` writes the ONNX file and checks it against PyTorch. A vertical student's file carries the metadata `meikiocr.vrec_seg_crop = "0,0"`, because it reads segmentation-detector boxes as they are (see [architecture.md](architecture.md#segmentation-detector)).
- **Pseudo-labels**: with `--pseudo-dir`, some lines come from real screenshots, but only lines whose text the labeller trusts (`text_ok`).
  - By default `text_ok` needs the student to read the same text, so the student never trains on the lines it gets wrong. On game frames, `pseudo_label.py --teacher-text` trusts the teacher's confident reading alone (see below), and marks the lines the student misread (`"agrees": false`).
  - `training/second_teacher.py` adds a second, independent teacher: another Japanese recognizer, loaded from outside the repository (`--module`, `--model`). A line's text is then trusted only where rtr46's reader and the second teacher read it identically (2+ kana/kanji).
    - On the hand-labelled real sets, agreed lines are 97.4% exact (CER 0.21%) on the held-out games, 96.4% on the game screenshots and 91.7% on desktop pages. rtr46's confidence gate alone gives 89% and 1.1%.
    - On the five training games' 13,185 horizontal lines, the two agree on 8,635. That's 2,000 more than the confidence gate trusted, and 570 of its lines drop out.
    - With `--distill`, the second teacher is the teacher on its own wherever it's confident. The thresholds are mean ≥ 0.95 and lowest ≥ 0.5; on the hand-labelled real game sets that gives 87.8% exact and CER 1.4%, on 53% of the lines.
      - Its reading replaces the first teacher's only on substitutions (the same number of characters), relabelling the first teacher's boxes. Where it adds or drops characters, the line isn't trusted.
      - The second teacher's own character positions sit up to half a character off its ink. A first run that trained on them learned wrong character centres: heat loss started at 0.36 against the usual 0.05.
      - On the training games it trusts 7,934 lines, and 657 of them overrule rtr46's reader. That's mostly fixed quote marks; a sampled few are the second teacher's own kanji slips (凹 as 四, 槙 as 模).
  - `--pseudo-hard-weight W` draws those misread lines W times as often.
  - `--pseudo-max-repeats N` keeps at most N lines with the same text, because dialogue stays on screen across several frames.
- **Fonts**: synthetic lines use the Windows Japanese fonts, any installed in the user's font folder, and any in `tools/synth/fonts/` (git-ignored, never shipped). For the recognizer round after `hrec-latin`, 29 free Google Fonts (OFL) went there, chosen for game-like styles:
  - pixel: DotGothic16;
  - rounded and pop: Kiwi Maru, Mochiy Pop One, Hachi Maru Pop, Darumadrop One;
  - brush and calligraphy: Yuji Syuku, Potta One, Reggae One;
  - heavy display: Dela Gothic One, RocknRoll One, M PLUS 1p Black, Zen Kaku Gothic New Black, Kaisei Tokumin, Rampart One, Train One;
  - handwritten: Yomogi, Klee One, Zen Kurenaido, Stick;
  - mincho: Shippori Mincho, Hina Mincho, New Tegomin, Zen Antique, Kaisei Decol;
  - plain gothic: BIZ UDPGothic Bold, Sawarabi Gothic, M PLUS 1p Medium, Zen Kaku Gothic New.
  
  The discovery isn't recursive, so a subfolder (`tools/synth/fonts/parked/`) keeps fonts out of a run.

Results so far, on the validation sets:

| Student | CER (teacher) | Character F1 (teacher) | First character missed (teacher) |
| --- | --- | --- | --- |
| `vrec-60k`, vertical, best at 50k | 0.029 (0.225) | 0.974 (0.821) | 0.8% (19.7%) |
| `hrec-60k`, horizontal, best at 45k | 0.020 (0.024) | 0.981 (0.979) | 0.55% (2.1%) |
| `vrec-ft`, vertical, 15k more on the fixed data | 0.0021 (0.225) | 0.998 (0.821) | 0.27% (19.7%) |
| `hrec-ft`, horizontal, 20k more on the fixed data | 0.0027 (0.024) | 0.997 (0.979) | 0.41% (2.1%) |
| `hrec-latin`, horizontal, 20k more with 25% Latin lines | 0.0027 (0.024) | 0.997 (0.979) | 0.41% (2.1%) |

The vertical student's benchmark results are in [benchmark.md](benchmark.md#vertical-recognizer-student).

**Font and real-line rounds for the horizontal student.** Scored alone on the labelled line boxes (`bench/evaluate.py --gt-boxes`, [benchmark.md](benchmark.md#readers-alone-fonts-they-have-and-havent-seen)):
- `hrec-fonts` (R1): `hrec-latin`'s recipe, 20k iterations, with 34 fonts instead of 12.
- `hrec-2t` (R2): from R1, plus the real lines both teachers agree on.
- `hrec-r3` (R3): from R1, plus the second teacher's confident readings, half the lines real.

R2 and R3 each ran 10k iterations. Characters wrong, per set:

| | held-out games | game screenshots | desktop pages | Taiko | unseen fonts | Steins;Gate dialogue right |
| --- | --- | --- | --- | --- | --- | --- |
| rtr46's reader | **0.039** | **0.099** | 0.192 | 0.384 | 0.048 | 95.8% |
| `hrec-latin` | 0.129 | 0.171 | 0.181 | 0.367 | 0.076 | 78.7% |
| `hrec-fonts` (R1) | 0.098 | 0.139 | **0.163** | 0.329 | 0.051 | **85.5%** |
| `hrec-2t` (R2) | 0.110 | 0.133 | 0.169 | **0.326** | **0.047** | 84.2% |
| `hrec-r3` (R3) | 0.105 | 0.137 | 0.171 | 0.340 | 0.052 | 84.8% |

- More fonts is what helped: R1 improved every real set by 10-24% and closed the unseen-font gap to rtr46's reader.
- Real lines from the five training games, however they were labelled, didn't add to it: R2 and R3 are within noise of R1.
- Steins;Gate's dialogue font draws strokes with gaps (た in two pieces reads as 太, と's stroke ends as ど). None of the training games or fonts has that style, and a teacher can only correct the student on what the training frames show. The next levers are a broken-stroke augmentation for synthetic lines, or real frames from a game with a related font.
- `hrec-r4a` (R4) follows the lead the Steins;Gate font gave: from R1, a short distillation from the second teacher (3k iterations, lr 2e-4, half the lines real) that also sees the 378 Steins;Gate pool frames.
  - Its labels add 108 trusted Steins;Gate lines; the test frames themselves aren't used.
  - training/rec drops real lines that are benchmark lines. That removed 11 Steins;Gate lines still on screen in neighbouring frames. Two half-typed copies (the game types its dialogue out) slipped past that exact match; the guard now also drops real lines of 8+ characters that are part of a test line or contain one.
  - Result: Steins;Gate dialogue 85.5% -> 94.7% of characters right, 10 of 21 lines perfect. rtr46's reader: 95.8%, 6 of 21. Without the two leaked lines it's 94.5% and 9 of 19, against rtr46's 95.4% and 4 of 19.
  - Held-out games 0.098 -> 0.065. FF, Zelda, Taiko, desktop pages and the unseen fonts stay within noise of R1.
  - Steins;Gate is no longer an unseen game for this reader; FF, Zelda and Taiko are.
- Round 9 tried more of the same footage. Every frame of the six training videos was labelled (6,928, up from 3,899; `training/pseudo/rec-all`), and the second teacher read the lines from full-size crops (`second_teacher.py --frame full`). On 1080p frames that reads better than fitting the frame to 960x544 first, which halves small text. Each run is R4's recipe from R1, changing one thing:
  - `hrec-r5`: R4's frames, full-size labels;
  - `hrec-r6`: every frame (15,439 trusted lines against 13,099);
  - `hrec-r6l`: every frame, 8k iterations instead of 3k.

  | | held-out games | game screenshots | desktop pages | Taiko | unseen fonts |
  | --- | --- | --- | --- | --- | --- |
  | `hrec-r4` (R4) | 0.065 | **0.127** | 0.170 | **0.322** | 0.053 |
  | `hrec-r5` | **0.063** | 0.136 | 0.171 | 0.332 | 0.053 |
  | `hrec-r6` | 0.064 | 0.146 | **0.165** | 0.329 | 0.053 |
  | `hrec-r6l` | 0.068 | 0.134 | 0.170 | **0.322** | **0.052** |

  None is a step: every real set moves within noise, and the game screenshots, made of games none of them trained on, get slightly worse. In the full pipeline all four are within 0.005 page CER of R4 on every set. More frames from the same six videos repeat what the reader already knows; new games or new fonts would be new information.
- Round 10 targets the commonest desktop symbol error. On the user's own desktop pages ([benchmark.md](benchmark.md#the-users-own-desktop-real-desktop2)), more than half of the reader's symbol mistakes in Japanese lines are Wikipedia's small raised citation marks.
  - With `--cite-ratio R`, that share of horizontal rendered lines gets 1-2 citation marks after random characters: `[58]`, `[要出典]`, `[注釈3]` or a run like `[2][3]`. They're drawn at 0.55-0.7 of the size, with their tops at the line's top, usually in link blue (light blue on dark panels).
  - At 0, nothing changes, not even the random draws.
  - `hrec-r7` continues from R4 on R4's data (3k iterations, lr 1e-4) with citation marks on 15% of lines; `hrec-r7c` is the same without them, as a control.
  - On the user's desktop pages, read alone: R4 0.095, R7c 0.094, R7 **0.082** line CER. In Japanese lines, bracket errors fall from 82 to 12. Symbols go from 20% to 11% wrong, Latin letters and digits from 10.8% to 8.9%, kana and kanji from 1.2% to 1.1%. The control moves none of them, so the gain is the citation marks, not the extra training.
  - Full pipeline with run C, page CER:

    | | user's desktop | game screenshots | old desktop pages | held-out games | Taiko |
    | --- | --- | --- | --- | --- | --- |
    | R4, meikiocr | 0.117 | 0.164 | **0.179** | 0.185 | **0.624** |
    | R7c, meikiocr | 0.116 | 0.167 | 0.180 | 0.186 | 0.628 |
    | R7, meikiocr | **0.110** | **0.160** | 0.180 | **0.183** | **0.624** |
    | R4, Firefly | 0.116 | 0.177 | 0.182 | **0.185** | **0.730** |
    | R7, Firefly | **0.110** | **0.174** | **0.181** | 0.186 | **0.730** |

  - Read alone, the game screenshots' small-text lines get worse with both R7 and R7c (0.075 -> 0.129 and 0.124 line CER, on few characters). That comes from the extra training, not the marks, and the full pipeline on that set still improves.

The horizontal student was faster than the teacher, but worse on the benchmark's short lines. Full pipeline with the seg detector:

| Set | Teacher's line CER | Student's line CER | Lines read exactly: teacher / student | Read time (median) |
| --- | --- | --- | --- | --- |
| synth | 0.012 | 0.020 | 0.871 / 0.769 | 20 ms faster |
| synth-v2 | 0.023 | 0.026 | 0.826 / 0.788 | 14 ms faster |
| synth-long | 0.071 | **0.054** | 0.455 / 0.360 | 43 ms faster |

The cause was a data bug. The teacher's vocabulary has ？！１Ａ：（） only as their ASCII forms, and the data filter dropped every corpus line containing a character without a class of its own: 21% of lines, including every one with full-width punctuation. So the student had practically never seen ？ or ！, and read them as 7, 2, つ, 「 or リ. `vocab_class` now maps such characters to their NFKC form's class, which is what the teacher outputs for them. A tenth of lines are also random kana/kanji strings now, for the rare kanji it misread (冶→治, 日→目). Both students are being fine-tuned on the fixed data (`hrec-ft`, `vrec-ft`).

`hrec-ft` (20k iterations from `hrec-60k`, 15% tiled-teacher game lines) fixed that and beats the teacher on every synthetic set, but not on real screenshots. Full pipeline with `det-tight-ft` and the vertical student, horizontal line CER:

| Set | Teacher | `hrec-ft` | `hrec-latin` |
| --- | --- | --- | --- |
| synth | 0.014 | **0.005** | 0.006 |
| synth-v2 | 0.024 | **0.003** | **0.003** |
| synth-long | 0.071 | **0.039** | 0.041 |
| 15 real game screenshots | **0.146** | 0.203 | 0.147 |
| 5 real desktop pages | 0.198 | 0.377 | **0.184** |

On the real lines it can't read Latin script: lowercase English comes out as kana, `l` as `1`, URLs and commands fall apart (`curl -sSL https://raw.github...` -> `CP1・ー5Sし・ト七セっs://Paw.g1...`). The corpus is Japanese, so it had seen Latin only in short UI strings (HP, LV, START). Real desktop pages, and game menus and dialogue too, mix in English, URLs and numbers. `hrec-latin` continues from `hrec-ft` with 25% Latin lines (`--latin-ratio 0.25`) and 30% game lines.

`hrec-latin` (20k iterations) fixed that and keeps most of the synthetic gains. English, commands and mixed words now read (`Memset`, `Unit3`, `N5,N4相当`, `SMARTDrive`). In the full pipeline with `det-tight-ft` and `vrec-ft`, it beats the teacher on both real sets: page CER on games 0.190 -> 0.185, on desktop 0.204 -> 0.193; small-text line CER 0.156 -> 0.124 and 0.446 -> 0.431. End-to-end latency on the real sets was 12-15% lower, in meikiocr and in Firefly (measured with training running; synth-v2 within noise). Where it's still worse than the teacher: voicing marks (ボ/ポ, ブ/プ, こ/ご on one dense RPG screen), large game text (24+ px line CER 0.126 -> 0.147), a run of dots dropped, and some tiny (8 px) menu text. With Firefly's shipped detector's boxes it loses on games (page CER 0.141 -> 0.153, [benchmark.md](benchmark.md#hand-labelled-real-screenshots)), so it's packaged only with the seg detector.

`vrec-ft` (15k iterations from `vrec-60k`, same data fixes, 15% game lines) with `det-tight-ft`: vertical line CER on synth-v2 0.045 -> 0.010, on synth 0.018 -> 0.002, nothing else changed. There is no real vertical text to check it on: the 20 labelled screenshots have one vertical line (missed by every detector), and the user's other screenshots one short column. It replaces `vrec-60k`, with that caveat.

## Teacher pseudo-labels (real screenshots)

Synthetic screens can't show a model real game art. `training/pseudo_label.py` distils the teacher (the upstream models) onto unlabelled screenshots or video frames:

```bash
# 1. frames: one every few seconds, near-duplicates skipped (screen capture or video files)
.venv/Scripts/python tools/capture/collect.py video playthrough.mp4 --out training/shots --every 4
# 2. labels; one game held out for validation
.venv/Scripts/python training/pseudo_label.py training/shots --out training/pseudo/games --tiles \
    --per-source 350 --exclude STEINS --agree-det-model det-seg.onnx --agree-vrec-model vrec.onnx
.venv/Scripts/python training/pseudo_label.py training/shots --out training/pseudo/val --tiles \
    --per-source 150 --include STEINS --teacher-boxes --demote-persistent --agree-det-model det-seg.onnx
# 3. fine-tune
.venv-train/Scripts/python training/det/train.py --name det-real --init training/runs/det-art-ft/best.pt \
    --pseudo-dir training/pseudo/games --pseudo-ratio 0.3 --art-ratio 0.3 --iters 10000 --lr 3e-4 \
    --extra-val bench/data/det-val-art --extra-val training/pseudo/val
```

How a frame is labelled (the module docstring has the details):

- **Second opinion:** the teacher reads every frame, and with `--agree-*` the current student pipeline reads it too.
- **Box labels:** a line's box becomes a label when the teacher reads it with mean confidence ≥ 0.5 and the student has a box in the same place. Requiring identical *text* as well would drop nearly every long dialogue line.
- **Text labels (`text_ok`):** the line's text is trusted, and used for recognizer training, only under the stricter rule: mean ≥ 0.7, no character below 0.4, and the same text from both pipelines.
- **Ignore regions:** everything else the teacher found becomes an `ignore` region, masked out of the loss. So does a line the student reads confidently that matches no label: probably text the teacher missed, which must not be taught as background. The student's unconfident finds stay background. On game art those are its hallucinations, and unlearning them is the point.
- **`--teacher-authority`** (real game frames only, never desktop pages, where the teacher misses most small text): the teacher's word is final, so the student is also taught what isn't text. Synthetic screens are never teacher-labelled; they keep their own exact labels.
  - Furigana are `negatives`, never labels. rtr46's detector boxes them as lines of their own. The rule is `meikiocr.ocr._furigana_lines`: a kana-only line at most 0.65 as thick as a line with kanji, sitting just above it (or right of a vertical one).
  - A student line that touches no teacher box at all is a negative: a button glyph (R3), a counter, an icon, the uploader's "Cinematic Gameplay" watermark. The exception is when the teacher's recognizer, run on that box, reads at least 2 kana/kanji there with mean confidence ≥ `--veto-conf` (0.6). Then it's text the teacher's detector missed, such as a Hogwarts Legacy subtitle, and an `ignore` region.
  - In a 100-frame sample, 15 of the 16 negatives were right. The odd one out was a blurry Monster Hunter HUD label.
  - With `--teacher-boxes` as well, the teacher's lines are labels without the student's agreement, so the lines the student misses are taught too. That only holds for lines where the teacher reads at least 2 kana/kanji with mean confidence ≥ `--miss-conf` (0.7); the others are ignore regions. A confidence guard alone wasn't enough: in `det-auth-tb-ft`'s labels, 282 of the 610 lines only the teacher found were counters ("10", "0"), button glyphs (R1, R2), the minimap's "N" and a score, all read confidently. They taught it to box icons again.
  - With `--teacher-text` as well, a line's text is trusted for the recognizer (`text_ok`) on the teacher's reading alone, whatever the student reads. The reading needs 2+ kana/kanji, mean confidence ≥ `--text-conf` (0.9) and no character below `--text-min-char` (0.6).
    - Calibrated on the hand-labelled real sets (400 teacher lines matched to ground truth), with 2+ kana/kanji:

      | Trusted when | Lines | Exact | CER |
      | --- | --- | --- | --- |
      | any reading | 306 | 56% | 9.7% |
      | mean 0.7, lowest 0.4 (the old threshold) | 231 | 71% | 4.4% |
      | mean 0.85, lowest 0.5 | 182 | 80% | 2.0% |
      | mean 0.9, lowest 0.6 | 125 | 89% | 1.1% |

    - On game frames alone that's 91% exact; on desktop pages only 54%, one more reason this is for game frames only.
    - About 1 in 7 of the lines the teacher reads right are ones the student misreads, exactly the lines the agreement rule never let it train on. Both directions follow one rule: the student is punished for being wrong, never for being right where the teacher is wrong.
- **`--tiles`:** read whole, a screen is shrunk to the teacher's 960×544 and capped at 64 lines, so the teacher misses most of a dense page. `--tiles` also has it read overlapping tiles at about its input size and merges the boxes. On a 2560×1440 Wikipedia page it then finds 157 lines instead of 64; on a dithered PC-98 game screen it still finds the one dialogue line.
- **Validation sets:** use `--teacher-boxes`, which takes boxes from the teacher alone so the set doesn't favour the student's detector. `--demote-persistent` counts a label that recurs with the same text in the same place (an AUTO button, a HUD) once. Without it, one half-cut AUTO button made up most of a held-out game's labels.
- **File names:** frames named after video titles have non-ASCII paths, which `cv2.imread` can't open on Windows. Everything here reads them through `np.fromfile`.

## Watching a run

Runs last hours, so there are two live views. Both read the same files, and neither affects training.

### Terminal panel

When stdout is a terminal (and `rich` is installed), `train.py` shows a live panel instead of a stream of lines:

- progress bar, elapsed time and ETA (which counts the validation runs still to come)
- status (training / validating k/N), it/s (latest and average), data-wait, learning rate, share of text pixels in the batch
- loss, its parts (detector: bce, dice; recognizer: heat, cls, reg) and gradient norm, each with its latest value and a sparkline of up to the last 400 logging windows (20k iterations). The loss also gets its moving average and minimum. The gradient norm shows its window max and flags `(clipped)` above 5.
- GPU: utilisation, temperature, power (with `nvidia-ml-py`), and torch and device memory
- the last 8 validation runs, with arrows against the previous one and the best F1 starred
- warnings: a NaN/Inf loss, a loss spike (more than 3x the moving average) and each new best checkpoint

With `--no-live`, or when output is piped, it prints the old plain lines, with grad norm and ETA added.

### Browser dashboard

```bash
python training/watch.py                 # newest run
python training/watch.py run1 --port 8677 --no-open
```

`watch.py` serves a page on `127.0.0.1` that refreshes every 5 s. It can attach to a run that's already going, and it lists every run under `training/runs/`. Every label with a dotted underline explains itself when you hover over it or tab to it. It shows:

- cards: progress, time left, speed, loss, best and latest val F1, GPU memory/utilisation/temperature, model config
- charts (hover for values): training loss and its parts on a log scale with adjustable smoothing, val P/R/F1 (and CER for a recognizer), recall by text size and orientation, precision by box thickness, learning rate, grad norm, text-pixel share, it/s, data-wait and GPU, with the best checkpoint marked. "Compare with" overlays another run as dashed lines.
- the validation table. For a detector run, clicking a row shows its **error breakdown**: recall by size and orientation, precision by thickness, missed lines, false positives and the 5 worst val images.
- **prediction previews** for each validation of a detector run, real screenshots:
  - `--previews` (10) screens from the hand-labelled real sets, taking turns between `real-heldout`, `real-desktop`, `real-heldout-taiko` and `real-game` (whichever exist; `--preview-data DIR` picks others). Each set gives the densest screen of each game or page first, so all three held-out games show.
  - The real screenshots are for watching only. They're scored for their caption, but never into F1, and never pick best.pt, so the benchmark sets aren't fitted to.
  - Found lines are green, missed lines red, false positives orange, regions the labels don't judge grey, and the probability map is on the right. A slider steps through the validations to show how predictions develop.
  - Without any real set, the previews are synthetic screens (the most small-text, vertical, large-text and dense ones) plus the synthetic set's worst. Beside real screenshots that worst isn't shown: it's usually a near-empty screen with two 9 px labels. The error breakdown still lists the worst synthetic screens.

Runs from before `metrics.jsonl` existed are read from their `log.txt`. Their losses, speed and val P/R/F1 by size show up, but they have no previews, GPU data or breakdown.

## Files in a run

`training/runs/<name>/` (git-ignored):

| File | Contents |
| --- | --- |
| `config.json` | the arguments and parameter count |
| `log.txt` | human-readable log, in the same format as always |
| `metrics.jsonl` | one JSON record per line: `start`, `train` (every 50 iters), `val`, `event`. On `--resume`, records past the checkpoint are dropped. |
| `previews/iter_<NNNNNN>_<k>_<image>.jpg` | prediction previews (`--previews N`, 0 disables) |
| `last.pt`, `best.pt` | latest checkpoint (with optimizer) and best val F1 weights |

The shared code is `training/monitor.py` (records, ETA, GPU stats, terminal panel) and `training/watch.py` + `training/dashboard.html`, used by both trainers. The detector-specific breakdown and previews are in `training/det/diagnostics.py`.
