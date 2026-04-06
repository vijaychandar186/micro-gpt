# Dataset

The model trains on a text dataset where each line is treated as one document.

Default behavior in `train.py`:

- use `input.txt` from the project root
- if missing, download `names.txt` from Karpathy's `makemore` repository
- strip blank lines
- shuffle documents before training

Each training sample is later wrapped with a special BOS token at both ends.
