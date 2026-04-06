# FAQ

## Does the model understand language?
It learns statistical structure for next-token prediction. Philosophical interpretation varies.

## Why does it work?
Gradients and optimization tune parameters to reduce prediction error on training data.

## Is this related to ChatGPT?
Yes at the core objective level (next-token prediction), but this project is tiny and educational.

## Why are hallucinations possible?
Sampling favors plausible continuations, not guaranteed truth.

## How do I improve output quality?
Train longer, use larger model settings, and/or use better data.

## Can I use a different dataset?
Yes. Replace `input.txt` with line-delimited text for your target domain.
