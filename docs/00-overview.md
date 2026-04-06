# Overview

`micro-gpt` is a minimal educational implementation of GPT-style language modeling in pure Python.

The project demonstrates the complete training/inference loop in a compact form:

- prepare text documents
- tokenize documents into integer ids
- run forward passes through a transformer-style model
- backpropagate loss through a tiny autograd engine
- update parameters with Adam
- sample generated text autoregressively

The emphasis is algorithmic clarity, not speed.
