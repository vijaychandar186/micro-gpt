# Inference

After training, parameters are frozen and sampling runs autoregressively:

- start from BOS
- compute logits for next token
- apply temperature scaling
- sample next token from softmax probabilities
- stop on BOS or max context length

Lower temperature yields more conservative outputs; higher temperature yields more diverse outputs.
