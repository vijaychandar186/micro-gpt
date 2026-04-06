# Tokenizer

The tokenizer is character-level.

Process:

- collect all unique characters from the dataset
- sort them into a deterministic vocabulary (`uchars`)
- reserve one extra token id for BOS (Beginning of Sequence)

Vocabulary values are discrete symbols with no intrinsic numeric meaning. The model learns semantics through embeddings and optimization.
