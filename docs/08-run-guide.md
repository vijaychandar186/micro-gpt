# Run Guide

Requirements: Python 3 only, no external dependencies.

Run training and sampling:

```bash
python train.py
```

Run tests:

```bash
python -m unittest discover -s tests -p 'test_*.py' -v
```

Expected training logs include:

- number of documents
- vocabulary size
- number of parameters
- per-step loss
- generated name samples
