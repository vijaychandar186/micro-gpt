# micro-gpt

A tiny, dependency-free GPT training and inference project in pure Python.

This repository is organized for readability and study:

- `train.py`: thin CLI launcher.
- `main.py`: convenience launcher.
- `src/microgpt/`: reusable core primitives (autograd, math helpers, model setup).
- `src/microgpt/training/`: separated training modules (`args.py`, `data.py`, `model.py`, `preview.py`, `pipeline.py`).
- `data/`: dataset files (`data/input.txt` by default).
- `templates/`: HTML template, local Angular vendor files, and plot UI assets.
- `artifacts/`: optional generated outputs.
- `tests/`: lightweight unit tests for core behavior and docs coverage.
- `docs/`: full conceptual walkthrough, split into focused markdown files.
- `CREDIT.md`: attribution and acknowledgements.

## Quick Start

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

1. Run training and inference:

```bash
python train.py
```

Toggle plotting with `1` (have) or `0` (not have):

```bash
python train.py --plot 1
python train.py --plot 0
```

You can also set `MICROGPT_PLOT=1` or `MICROGPT_PLOT=0`.
Training data is read from `data/input.txt` (auto-downloaded if missing).

Matplotlib output options:

```bash
python train.py --plot 1              # live matplotlib window (if display exists)
python train.py --plot 1 --plot-file artifacts/loss.png
```

HTML + basic JS output:

```bash
python train.py --plot 1 --plot-html artifacts/loss.html
```

This now auto-starts a Python preview server and tries to open the page for you.
Use `--plot-html-open 0` to disable auto-open.
The chart updates in place by polling JSON data (no full page refresh).

### Plot UI Structure

- `templates/loss_plot_template.html`: HTML shell
- `templates/assets/css/loss_plot.css`: plot page styling
- `templates/assets/js/loss_plot.js`: AngularJS controller + canvas renderer
- `templates/vendor/angular/1.8.3/`: vendored AngularJS assets (local, no CDN)
- `artifacts/loss.html`: generated runtime page
- `artifacts/loss.data.json`: generated live loss data used by the page

2. Run training and append output to `artifacts/train.log`:

```bash
python train.py >> artifacts/train.log 2>&1
```

Monitor logs live in another terminal:

```bash
tail -f artifacts/train.log
```

3. Run tests:

```bash
python -m unittest discover -s tests -p 'test_*.py' -v
```

## Documentation Index

- [Overview](docs/00-overview.md)
- [Dataset](docs/01-dataset.md)
- [Tokenizer](docs/02-tokenizer.md)
- [Autograd](docs/03-autograd.md)
- [Parameters](docs/04-parameters.md)
- [Architecture](docs/05-architecture.md)
- [Training Loop](docs/06-training-loop.md)
- [Inference](docs/07-inference.md)
- [Run Guide](docs/08-run-guide.md)
- [Progression](docs/09-progression.md)
- [Production Scaling Notes](docs/10-real-stuff.md)
- [FAQ](docs/11-faq.md)

## Notes

- The implementation intentionally favors clarity over performance.
- The algorithmic flow mirrors a GPT-style transformer at toy scale.
- This repository is educational and intended for experimentation.
