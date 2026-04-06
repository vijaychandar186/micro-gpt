# Training Loop

Each training step:

- select one document
- encode with BOS delimiters
- run forward token-by-token
- compute cross-entropy loss for next-token prediction
- call `loss.backward()`
- apply Adam update to every parameter
- clear gradients

The loop uses linear learning-rate decay over fixed `num_steps`.
