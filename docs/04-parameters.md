# Parameters

Model parameters are initialized as small random numbers and stored in `state_dict` matrices.

Main groups:

- token embeddings (`wte`)
- positional embeddings (`wpe`)
- attention projections (`attn_wq`, `attn_wk`, `attn_wv`, `attn_wo`)
- MLP projections (`mlp_fc1`, `mlp_fc2`)
- output projection (`lm_head`)

All matrices are flattened into one `params` list for optimizer updates.
