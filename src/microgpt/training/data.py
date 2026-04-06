"""Data loading for microgpt training."""

from __future__ import annotations

import os
import random
import urllib.request


def load_docs(path: str = "data/input.txt"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not os.path.exists(path):
        names_url = "https://raw.githubusercontent.com/karpathy/makemore/refs/heads/master/names.txt"
        urllib.request.urlretrieve(names_url, path)
    docs = [line.strip() for line in open(path, encoding="utf-8") if line.strip()]
    random.shuffle(docs)
    return docs
