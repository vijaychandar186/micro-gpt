# Architecture

The model is GPT-2-like with simplifications for readability:

- RMSNorm instead of LayerNorm
- ReLU activation
- no bias terms

Flow per token position:

- token + positional embeddings
- attention block (with KV cache)
- residual connection
- MLP block
- residual connection
- projection to logits over vocabulary

Attention handles cross-token communication; the MLP handles per-token transformation.
