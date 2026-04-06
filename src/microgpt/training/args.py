"""CLI argument parsing for training."""

from __future__ import annotations

import argparse
import os


def parse_args():
    parser = argparse.ArgumentParser(description="Train and sample from micro-gpt.")
    parser.add_argument(
        "--plot",
        choices=("0", "1"),
        default=os.environ.get("MICROGPT_PLOT"),
        help="Enable live loss plot: 1=yes, 0=no. If unset, defaults to 1 on TTY and 0 otherwise.",
    )
    parser.add_argument(
        "--plot-file",
        default=os.environ.get("MICROGPT_PLOT_FILE", ""),
        help="Optional matplotlib image output path (e.g. artifacts/loss.png).",
    )
    parser.add_argument(
        "--plot-html",
        default=os.environ.get("MICROGPT_PLOT_HTML", ""),
        help="Optional self-refreshing HTML chart path (e.g. artifacts/loss.html).",
    )
    parser.add_argument(
        "--plot-html-open",
        choices=("0", "1"),
        default=os.environ.get("MICROGPT_PLOT_HTML_OPEN", "1"),
        help="Auto-open served HTML preview when --plot-html is enabled: 1=yes, 0=no.",
    )
    parser.add_argument(
        "--plot-html-refresh",
        type=int,
        default=int(os.environ.get("MICROGPT_PLOT_HTML_REFRESH", "1")),
        help="HTML polling interval in seconds.",
    )
    parser.add_argument(
        "--plot-every",
        type=int,
        default=int(os.environ.get("MICROGPT_PLOT_EVERY", "1")),
        help="Update plot every N steps.",
    )
    return parser.parse_args()


def resolve_plot_enabled(plot_arg, is_tty):
    if plot_arg is None:
        return is_tty
    return plot_arg == "1"
