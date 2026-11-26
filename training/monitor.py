# ./training/monitor.py
"""
Run monitoring shared by the training scripts: a structured metrics log, health checks, GPU stats
and a live terminal panel.

Every record goes to runs/<name>/metrics.jsonl as one JSON object per line:

    {"type": "start", "iter", "time", "total_iters", "val_every", "config"}
    {"type": "train", "iter", "time", "loss", ..., "its", "eta_s", "gpu_*"}
    {"type": "val",   "iter", "time", "f1", ..., "seconds", "best"}
    {"type": "event", "iter", "time", "level", "msg"}

The human log.txt keeps its old line format. training/watch.py serves both to a browser dashboard.
The pure helpers (ema, eta_seconds, sparkline, parse_legacy_log) don't need torch or rich.
"""

import json
import math
import re
import sys
import time
from collections import deque
from pathlib import Path

SPARK = "▁▂▃▄▅▆▇█"


NOT_LOSS_PARTS = {"loss", "lr", "its", "data_wait", "grad_norm", "grad_norm_max", "pos_frac", "loss_ema"}


def loss_parts(scalars):
    """The loss components in a train record, in the order the loop gave them (detector: bce, dice)."""
    return [k for k, v in scalars.items() if k not in NOT_LOSS_PARTS and isinstance(v, (int, float))]


def ema(prev, x, alpha=0.1):
    """Exponential moving average; the first value seeds it."""
    if prev is None or not math.isfinite(prev):
        return x
    return prev + alpha * (x - prev)


def vals_left(it, total, val_every):
    """Validation runs still to come after iteration it (one every val_every, plus one at the end)."""
    if val_every <= 0 or it >= total:
        return 0
    n = total // val_every - it // val_every
    return n + (total % val_every != 0)


def eta_seconds(it, total, its, val_every=0, val_seconds=0.0):
    """Seconds until iteration total at its iterations/second, counting the validation runs left."""
    if it >= total:
        return 0.0
    if not its or its <= 0:
        return None
    return (total - it) / its + vals_left(it, total, val_every) * (val_seconds or 0.0)


def fmt_duration(seconds):
    if seconds is None or not math.isfinite(seconds):
        return "--:--"
    seconds = int(round(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def sparkline(values, width=40):
    """Unicode sparkline of the last values, resampled to at most width cells (bucket means)."""
    values = [v for v in values if v is not None and math.isfinite(v)]
    if not values:
        return ""
    if len(values) > width:
        step = len(values) / width
        values = [sum(b) / len(b) for b in (values[int(i * step):max(int(i * step) + 1, int((i + 1) * step))]
                                            for i in range(width))]
    lo, hi = min(values), max(values)
    if hi - lo < 1e-12:
        return SPARK[len(SPARK) // 2] * len(values)
    return "".join(SPARK[min(len(SPARK) - 1, int((v - lo) / (hi - lo) * len(SPARK)))] for v in values)


_TRAIN_RE = re.compile(r"^iter (\d+) loss (\S+) bce (\S+) dice (\S+) lr (\S+) (\S+) it/s data-wait (\d+)%")
_VAL_RE = re.compile(r"^val (.*) \(iter (\d+)\)$")
_RESUME_RE = re.compile(r"^resumed at iter (\d+)")


def parse_legacy_log(text):
    """Records from a log.txt written before metrics.jsonl existed. Times are unknown (None).

    A 'resumed at iter N' line drops the records after N that the interrupted run wrote past its last checkpoint.
    """
    records, config = [], None
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("config: "):
            config = json.loads(line[len("config: "):])
            records.append({"type": "start", "iter": 0, "time": None, "total_iters": config.get("iters"),
                            "val_every": config.get("val_every"), "config": config})
        elif m := _TRAIN_RE.match(line):
            records.append({"type": "train", "iter": int(m[1]), "time": None, "loss": float(m[2]),
                            "bce": float(m[3]), "dice": float(m[4]), "lr": float(m[5]), "its": float(m[6]),
                            "data_wait": int(m[7]) / 100})
        elif m := _VAL_RE.match(line):
            toks = m[1].split()
            rec = {"type": "val", "iter": int(m[2]), "time": None}
            rec.update({k: float(v) for k, v in zip(toks[::2], toks[1::2])})
            records.append(rec)
        elif m := _RESUME_RE.match(line):
            n = int(m[1])
            records = [r for r in records if r["type"] == "start" or r["iter"] <= n]
            records.append({"type": "event", "iter": n, "time": None, "level": "info", "msg": line})
    best = -1.0
    for r in records:
        if r["type"] == "val" and "f1" in r:
            best = max(best, r["f1"])
            r["best"] = best
    return records


def load_records(run_dir):
    """metrics.jsonl if the run has one, else records parsed from a legacy log.txt."""
    run_dir = Path(run_dir)
    jsonl = run_dir / "metrics.jsonl"
    if jsonl.exists():
        out = []
        for line in jsonl.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass  # a line still being written
        return out, False
    log = run_dir / "log.txt"
    if log.exists():
        return parse_legacy_log(log.read_text(encoding="utf-8")), True
    return [], False


class GpuStats:
    """torch memory plus NVML utilisation/temperature/power when nvidia-ml-py is installed."""

    def __init__(self, device=0):
        self.device, self.nvml = device, None
        try:
            import pynvml
            pynvml.nvmlInit()
            self.nvml = pynvml
            self.handle = pynvml.nvmlDeviceGetHandleByIndex(device)
        except Exception:
            self.nvml = None

    def read(self):
        out = {}
        try:
            import torch
            if torch.cuda.is_available():
                out["gpu_mem_gb"] = torch.cuda.memory_allocated(self.device) / 2**30
                out["gpu_peak_gb"] = torch.cuda.max_memory_allocated(self.device) / 2**30
        except Exception:
            pass
        if self.nvml:
            n = self.nvml
            try:
                out["gpu_util"] = n.nvmlDeviceGetUtilizationRates(self.handle).gpu / 100
                out["gpu_temp"] = n.nvmlDeviceGetTemperature(self.handle, n.NVML_TEMPERATURE_GPU)
                out["gpu_power_w"] = n.nvmlDeviceGetPowerUsage(self.handle) / 1000
                mem = n.nvmlDeviceGetMemoryInfo(self.handle)
                out["gpu_used_gb"], out["gpu_total_gb"] = mem.used / 2**30, mem.total / 2**30
            except Exception:
                pass
        return out


class RunMonitor:
    """Writes metrics.jsonl and log.txt, tracks speed/ETA/health and drives the live terminal panel.

    The training loop calls tick() every iteration, train() for each logging window, val_progress()
    while validating, val() with the results and event() for anything worth flagging.
    """

    def __init__(self, run_dir, total_iters, start_iter=0, val_every=0, config=None, live=None, title=None,
                 val_columns=None, best_f1=-1.0):
        self.run_dir = Path(run_dir)
        self.total, self.start_iter, self.val_every = total_iters, start_iter, val_every
        self.config = config or {}
        self.title = title or self.run_dir.name
        self.val_columns = val_columns
        self.it = start_iter
        self.t_start = time.time()
        self.status = "starting"
        self.its_ema = None
        self.loss_ema = None
        self.val_seconds = 0.0
        self.last_train = {}
        self.history = {k: deque(maxlen=400) for k in ("loss", "grad_norm", "its")}
        self.loss_parts = []  # the loss components the training loop reports (detector: bce, dice)
        self.vals, self.events, self.gpu = [], deque(maxlen=6), {}
        self.best, self.best_f1 = None, best_f1
        self._gpu = GpuStats()
        self._tick_t, self._tick_it = time.perf_counter(), start_iter
        self._bad_loss_logged = False

        self._resume_records()
        self.log = open(self.run_dir / "log.txt", "a", encoding="utf-8")
        self.metrics = open(self.run_dir / "metrics.jsonl", "a", encoding="utf-8")
        self._write({"type": "start", "iter": start_iter, "total_iters": total_iters, "val_every": val_every,
                     "config": self.config})

        self.live = None
        if live is None:
            live = sys.stdout.isatty()
        if live:
            try:
                from rich.console import Console
                from rich.live import Live
                self.console = Console()
                self.live = Live(get_renderable=self._render, console=self.console, refresh_per_second=2,
                                 transient=False, redirect_stdout=True, redirect_stderr=True)
                self.live.start()
            except ImportError:
                print("rich isn't installed (pip install rich); falling back to plain log lines", flush=True)
                self.live = None

    # -- records ---------------------------------------------------------------------------------

    def _resume_records(self):
        """On resume, drop records past the checkpoint (the interrupted run wrote them) and reload history."""
        path = self.run_dir / "metrics.jsonl"
        if not path.exists():
            return
        records, _ = load_records(self.run_dir)
        kept = [r for r in records if r.get("iter", 0) <= self.start_iter]
        if len(kept) != len(records):
            with open(path, "w", encoding="utf-8") as f:
                for r in kept:
                    f.write(json.dumps(r) + "\n")
        for r in kept:
            if r["type"] == "train":
                for k in loss_parts({k: v for k, v in r.items() if k not in ("type", "iter", "time", "elapsed_s", "eta_s")
                                     and not k.startswith("gpu")}):
                    if k not in self.history:
                        self.history[k] = deque(maxlen=400)
                        self.loss_parts.append(k)
                for k in self.history:
                    if r.get(k) is not None:
                        self.history[k].append(r[k])
                self.loss_ema = ema(self.loss_ema, r.get("loss", float("nan")), 0.2)
            elif r["type"] == "val":
                self.vals.append(r)
                if r.get("f1") is not None and (self.best is None or r["f1"] > self.best["f1"]):
                    self.best = r
                    self.best_f1 = max(self.best_f1, r["f1"])

    def _write(self, rec):
        rec = {"type": rec.pop("type"), "iter": rec.pop("iter", self.it), "time": time.time(), **rec}
        self.metrics.write(json.dumps(rec, default=_json_default) + "\n")
        self.metrics.flush()
        return rec

    def say(self, msg):
        """A line for log.txt, also printed (above the live panel when there is one)."""
        self.log.write(msg + "\n")
        self.log.flush()
        if self.live:
            self.console.print(msg, markup=False, highlight=False)
        else:
            print(msg, flush=True)

    def event(self, msg, level="warn"):
        self._write({"type": "event", "level": level, "msg": msg})
        self.events.append((self.it, level, msg))
        self.say(f"[{level}] {msg} (iter {self.it})")

    # -- training ----------------------------------------------------------------------------------

    def tick(self, it, loss=None):
        """Per-iteration: progress for the panel and a NaN/Inf check on the loss."""
        self.it = it
        if self.status != "validating":
            self.status = "training"
        if loss is not None and not math.isfinite(loss) and not self._bad_loss_logged:
            self._bad_loss_logged = True
            self.event(f"loss is {loss}", "error")

    def train(self, it, quiet=False, **scalars):
        """One logging window: writes the record, updates speed/ETA/health, prints the legacy line."""
        self.it = it
        now = time.perf_counter()
        its = scalars.get("its")
        if its is None:
            its = (it - self._tick_it) / max(1e-9, now - self._tick_t)
        self._tick_t, self._tick_it = now, it
        self.its_ema = ema(self.its_ema, its, 0.2)
        loss = scalars.get("loss")
        if loss is not None and math.isfinite(loss):
            if self.loss_ema is not None and len(self.history["loss"]) >= 10 and loss > 3 * self.loss_ema:
                self.event(f"loss spike: {loss:.4f} vs moving average {self.loss_ema:.4f}")
            self.loss_ema = ema(self.loss_ema, loss, 0.2)
            self._bad_loss_logged = False
        for k in loss_parts(scalars):
            if k not in self.history:
                self.history[k] = deque(maxlen=400)
                self.loss_parts.append(k)
        for k in self.history:
            if scalars.get(k) is not None:
                self.history[k].append(scalars[k])
        self.gpu = self._gpu.read()
        eta = eta_seconds(it, self.total, self.its_ema, self.val_every, self.val_seconds)
        rec = {"type": "train", "iter": it, **scalars, "its": its, "loss_ema": self.loss_ema,
               "elapsed_s": time.time() - self.t_start, "eta_s": eta, **self.gpu}
        self.last_train = self._write(rec)
        if not quiet:
            parts = "".join(f" {k} {scalars[k]:.4f}" for k in loss_parts(scalars))
            line = (f"iter {it} loss {scalars['loss']:.4f}{parts} "
                    f"lr {scalars['lr']:.2e} {its:.2f} it/s data-wait {scalars.get('data_wait', 0):.0%}")
            if self.live:  # the panel shows it; keep log.txt complete without flooding the terminal
                self.log.write(line + "\n")
                self.log.flush()
            else:
                extra = f" gnorm {scalars['grad_norm']:.2f}" if "grad_norm" in scalars else ""
                print(line + extra + f" ETA {fmt_duration(eta)}", flush=True)
                self.log.write(line + "\n")
                self.log.flush()

    def val_progress(self, done, total):
        self.status = f"validating {done}/{total}"

    def val(self, it, metrics, seconds=None):
        """Validation results: record + legacy log line. Returns True when it's a new best F1."""
        self.it = it
        if seconds is not None:
            self.val_seconds = seconds
        f1 = metrics.get("f1")
        is_best = f1 is not None and f1 > self.best_f1
        if is_best:
            self.best_f1 = f1
        rec = self._write({"type": "val", "iter": it, **metrics, "seconds": seconds, "best": self.best_f1})
        self.vals.append(rec)
        if is_best:
            self.best = rec
        scalars = {k: v for k, v in metrics.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
        self.say("val " + " ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in scalars.items())
                 + f" (iter {it})")
        self.status = "training"
        self._tick_t, self._tick_it = time.perf_counter(), it
        return is_best

    def close(self, msg=None):
        self.status = "done"
        if msg:
            self.say(msg)
        self._write({"type": "event", "level": "info", "msg": msg or "done"})
        if self.live:
            self.live.stop()
        self.log.close()
        self.metrics.close()

    # -- terminal panel ----------------------------------------------------------------------------

    def _render(self):
        from rich import box
        from rich.console import Group
        from rich.panel import Panel
        from rich.progress_bar import ProgressBar
        from rich.table import Table
        from rich.text import Text

        it, total = self.it, self.total
        elapsed = time.time() - self.t_start
        eta = eta_seconds(it, total, self.its_ema, self.val_every, self.val_seconds)

        head = Table.grid(padding=(0, 2))
        head.add_column(width=36)
        head.add_column()
        head.add_row(ProgressBar(total=max(1, total), completed=it, width=36),
                     Text(f"{it}/{total}  {it / max(1, total):.1%}   elapsed {fmt_duration(elapsed)}   "
                          f"ETA {fmt_duration(eta)}", style="bold"))
        t = self.last_train
        status_style = "yellow" if self.status.startswith("validating") else "green"
        line2 = Text()
        line2.append(f"{self.status}", style=status_style)
        if t:
            line2.append(f"   {t.get('its', 0):.2f} it/s (avg {self.its_ema or 0:.2f})"
                         f"   data-wait {t.get('data_wait', 0):.0%}   lr {t.get('lr', 0):.2e}")
            if t.get("pos_frac") is not None:
                line2.append(f"   text px {t['pos_frac']:.1%}")
        head.add_row("", line2)

        stats = Table.grid(padding=(0, 2))
        stats.add_column(style="bold", width=6)
        stats.add_column(justify="right", width=8)
        stats.add_column(style="cyan")
        stats.add_column(style="dim")
        for key, label in [("loss", "loss")] + [(k, k) for k in self.loss_parts] + [("grad_norm", "grad")]:
            h = self.history[key]
            if not h:
                continue
            extra = ""
            if key == "loss" and self.loss_ema is not None:
                extra = f"ema {self.loss_ema:.4f}  min {min(h):.4f}"
            elif key == "grad_norm" and t.get("grad_norm_max") is not None:
                extra = f"max {t['grad_norm_max']:.2f}" + ("  (clipped)" if t["grad_norm_max"] > 5 else "")
            stats.add_row(label, f"{h[-1]:.4f}", sparkline(h, 48), extra)

        g = self.gpu
        if g:
            parts = []
            if "gpu_util" in g:
                parts.append(f"{g['gpu_util']:.0%} util")
            if "gpu_temp" in g:
                parts.append(f"{g['gpu_temp']}°C")
            if "gpu_power_w" in g:
                parts.append(f"{g['gpu_power_w']:.0f} W")
            if "gpu_mem_gb" in g:
                parts.append(f"torch {g['gpu_mem_gb']:.2f} GB (peak {g['gpu_peak_gb']:.2f})")
            if "gpu_used_gb" in g:
                parts.append(f"device {g['gpu_used_gb']:.1f}/{g['gpu_total_gb']:.1f} GB")
            hot = g.get("gpu_temp", 0) >= 83
            stats.add_row("gpu", "", Text("   ".join(parts), style="red" if hot else ""), "")

        parts = [head, Text(""), stats]
        if self.vals:
            cols = self.val_columns or [k for k, v in self.vals[-1].items()
                                        if isinstance(v, float) and k not in ("time", "seconds", "best")]
            vt = Table(box=box.SIMPLE_HEAD, padding=(0, 1), title="validation", title_justify="left",
                       title_style="bold")
            vt.add_column("iter", justify="right")
            for c in cols:
                vt.add_column(c.replace("recall_", "R ").replace("precision_", "P ").replace("ms_per_image", "ms"),
                              justify="right")
            prev = None
            for r in self.vals[-8:]:
                best = self.best is not None and r is self.best
                cells = []
                for c in cols:
                    v = r.get(c)
                    if v is None:
                        cells.append("")
                        continue
                    s = f"{v:.0f}" if c in ("ms_per_image", "fn", "fp") else f"{v:.3f}"
                    if prev is not None and prev.get(c) is not None and c in ("f1", "precision", "recall"):
                        s += " ↑" if v > prev[c] + 1e-4 else " ↓" if v < prev[c] - 1e-4 else "  "
                    cells.append(s)
                vt.add_row(("★ " if best else "") + str(r["iter"]), *cells, style="bold green" if best else None)
                prev = r
            parts += [Text(""), vt]
        if self.events:
            ev = Text()
            for i, (eit, level, msg) in enumerate(self.events):
                ev.append(("\n" if i else "") + f"iter {eit}: {msg}",
                          style={"error": "bold red", "warn": "yellow"}.get(level, "dim"))
            parts += [Text(""), ev]
        sub = ""
        c = self.config
        if c:
            sub = "  ".join(f"{k} {c[k]}" for k in ("variant", "stride", "batch", "crop", "lr") if k in c)
            if "params" in c:
                sub += f"  params {c['params'] / 1e6:.2f}M"
        return Panel(Group(*parts), title=f"[bold]{self.title}[/]", subtitle=sub, border_style="blue")


def _json_default(o):
    try:
        return float(o)
    except (TypeError, ValueError):
        return str(o)
