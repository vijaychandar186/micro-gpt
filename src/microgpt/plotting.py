"""Live plotting helpers for microgpt training."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
TEMPLATE_DIR = REPO_ROOT / "templates"
HTML_TEMPLATE_PATH = REPO_ROOT / "templates" / "loss_plot_template.html"


class LossPlotter:
    """Matplotlib-backed live loss plotter with optional file snapshots."""

    def __init__(
        self,
        enabled: bool,
        show_window: bool = True,
        output_path: str | None = None,
        update_every: int = 1,
    ):
        self.enabled = enabled
        self.show_window = show_window
        self.output_path = output_path
        self.update_every = max(1, int(update_every))
        self.available = False
        self.error = None
        self.losses = []

        if not self.enabled:
            return

        try:
            if not self.show_window and self.output_path:
                import matplotlib

                matplotlib.use("Agg")

            import matplotlib.pyplot as plt

            self.plt = plt
            self.fig, self.ax = plt.subplots(figsize=(8, 4.5))
            (self.line,) = self.ax.plot([], [], linewidth=2)
            self.ax.set_title("Training Loss")
            self.ax.set_xlabel("Step")
            self.ax.set_ylabel("Loss")
            self.ax.grid(True, alpha=0.3)

            if self.show_window:
                self.plt.ion()
                self.plt.show(block=False)

            self.available = True
        except Exception as exc:
            self.error = str(exc)

    def update(self, step: int, loss_value: float):
        if not self.available:
            return

        self.losses.append(loss_value)
        if step % self.update_every != 0 and step != 1:
            return

        xs = list(range(1, len(self.losses) + 1))
        self.line.set_data(xs, self.losses)
        self.ax.relim()
        self.ax.autoscale_view()
        self.ax.set_title(f"Training Loss (step {step}, loss {loss_value:.4f})")

        if self.output_path:
            self.fig.savefig(self.output_path, dpi=120, bbox_inches="tight")

        if self.show_window:
            self.plt.pause(0.001)

    def close(self):
        if not self.available:
            return

        if self.output_path and self.losses:
            self.fig.savefig(self.output_path, dpi=120, bbox_inches="tight")

        if self.show_window:
            self.plt.ioff()


class HtmlLossPlotter:
    """Self-refreshing HTML loss chart rendered with plain JavaScript canvas."""

    def __init__(
        self,
        enabled: bool,
        output_path: str = "artifacts/loss.html",
        data_path: str | None = None,
        update_every: int = 1,
        refresh_seconds: int = 1,
    ):
        self.enabled = enabled
        self.output_path = Path(output_path)
        self.data_path = (
            Path(data_path) if data_path is not None else self.output_path.with_suffix(".data.json")
        )
        self.update_every = max(1, int(update_every))
        self.refresh_seconds = max(1, int(refresh_seconds))
        self.losses = []
        self._html_written = False

    def update(self, step: int, loss_value: float):
        if not self.enabled:
            return

        self.losses.append(loss_value)
        if step % self.update_every != 0 and step != 1:
            return
        self._ensure_html_written()
        self._write_data(step)

    def close(self):
        if not self.enabled:
            return
        self._ensure_html_written()
        self._write_data(len(self.losses))

    def _ensure_html_written(self):
        if self._html_written:
            return
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.output_path.with_suffix(self.output_path.suffix + ".tmp")
        tmp.write_text(self._render_html(), encoding="utf-8")
        tmp.replace(self.output_path)
        self._html_written = True

    def _write_data(self, step: int):
        self.data_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "step": step,
            "latest_loss": self.losses[-1] if self.losses else None,
            "losses": self.losses,
        }
        tmp = self.data_path.with_suffix(self.data_path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        tmp.replace(self.data_path)

    def _render_html(self) -> str:
        template = HTML_TEMPLATE_PATH.read_text(encoding="utf-8")
        poll_ms = str(self.refresh_seconds * 1000)
        data_url = os.path.relpath(self.data_path, start=self.output_path.parent)
        asset_prefix = os.path.relpath(TEMPLATE_DIR, start=self.output_path.parent)
        asset_bust = str(int(time.time()))
        return (
            template.replace("__POLL_MS__", poll_ms)
            .replace("__DATA_JSON__", data_url.replace("\\", "/"))
            .replace("__ASSET_PREFIX__", asset_prefix.replace("\\", "/"))
            .replace("__ASSET_BUST__", asset_bust)
        )
