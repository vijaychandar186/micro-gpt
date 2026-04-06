"""Training pipeline entrypoint."""

from __future__ import annotations

import random
import sys

from src.microgpt.core import (
    ModelConfig,
    build_vocab,
    flatten_params,
    init_state_dict,
    softmax,
    tokenize_document,
)
from src.microgpt.plotting import HtmlLossPlotter, LossPlotter
from src.microgpt.training.args import parse_args, resolve_plot_enabled
from src.microgpt.training.data import load_docs
from src.microgpt.training.model import gpt
from src.microgpt.training.preview import HtmlPreviewServer


def main():
    args = parse_args()
    random.seed(42)

    docs = load_docs()
    print(f"num docs: {len(docs)}")

    use_tty_progress = sys.stdout.isatty()
    plot_enabled = resolve_plot_enabled(args.plot, use_tty_progress)
    plot_file = args.plot_file.strip() or None
    plot_html = args.plot_html.strip() or None
    html_open = args.plot_html_open == "1"
    mpl_requested = plot_enabled and (use_tty_progress or bool(plot_file))

    uchars, bos, vocab_size = build_vocab(docs)
    print(f"vocab size: {vocab_size}")

    cfg = ModelConfig(n_layer=1, n_embd=16, block_size=16, n_head=4)
    state_dict = init_state_dict(vocab_size, cfg)
    params = flatten_params(state_dict)
    print(f"num params: {len(params)}")

    learning_rate, beta1, beta2, eps_adam = 0.01, 0.85, 0.99, 1e-8
    m = [0.0] * len(params)
    v = [0.0] * len(params)

    num_steps = 1000
    plotter = LossPlotter(
        enabled=mpl_requested,
        show_window=use_tty_progress,
        output_path=plot_file,
        update_every=args.plot_every,
    )
    html_plotter = HtmlLossPlotter(
        enabled=plot_enabled and bool(plot_html),
        output_path=plot_html or "artifacts/loss.html",
        data_path="artifacts/loss.data.json",
        update_every=args.plot_every,
        refresh_seconds=args.plot_html_refresh,
    )

    preview_server = None
    if mpl_requested and not plotter.available:
        print(
            f"warning: plotting disabled ({plotter.error}). "
            "Install matplotlib to enable real plotting.",
            flush=True,
        )
    if plot_enabled and plot_html:
        print(f"html plot: {plot_html}", flush=True)
        preview_server = HtmlPreviewServer(plot_html, auto_open=html_open)
        preview_server.start()

    for step in range(num_steps):
        doc = docs[step % len(docs)]
        tokens = tokenize_document(doc, uchars, bos)
        n = min(cfg.block_size, len(tokens) - 1)

        keys, values = [[] for _ in range(cfg.n_layer)], [[] for _ in range(cfg.n_layer)]
        losses = []
        for pos_id in range(n):
            token_id, target_id = tokens[pos_id], tokens[pos_id + 1]
            logits = gpt(token_id, pos_id, keys, values, state_dict, cfg)
            probs = softmax(logits)
            loss_t = -probs[target_id].log()
            losses.append(loss_t)
        loss = (1 / n) * sum(losses)

        loss.backward()

        lr_t = learning_rate * (1 - step / num_steps)
        for i, p in enumerate(params):
            m[i] = beta1 * m[i] + (1 - beta1) * p.grad
            v[i] = beta2 * v[i] + (1 - beta2) * p.grad**2
            m_hat = m[i] / (1 - beta1 ** (step + 1))
            v_hat = v[i] / (1 - beta2 ** (step + 1))
            p.data -= lr_t * m_hat / (v_hat**0.5 + eps_adam)
            p.grad = 0

        progress = f"step {step+1:4d} / {num_steps:4d} | loss {loss.data:.4f}"
        plotter.update(step + 1, loss.data)
        html_plotter.update(step + 1, loss.data)
        if use_tty_progress:
            print(progress, end="\r", flush=True)
        else:
            print(progress, flush=True)

    plotter.close()
    html_plotter.close()
    if preview_server is not None:
        preview_server.stop()

    temperature = 0.5
    print("\n--- inference (new, hallucinated names) ---")
    for sample_idx in range(20):
        keys, values = [[] for _ in range(cfg.n_layer)], [[] for _ in range(cfg.n_layer)]
        token_id = bos
        sample = []
        for pos_id in range(cfg.block_size):
            logits = gpt(token_id, pos_id, keys, values, state_dict, cfg)
            probs = softmax([l / temperature for l in logits])
            token_id = random.choices(range(vocab_size), weights=[p.data for p in probs])[0]
            if token_id == bos:
                break
            sample.append(uchars[token_id])
        print(f"sample {sample_idx+1:2d}: {''.join(sample)}")
