# Full Clean Model

This directory is a cleaned implementation of the final model. It removes the
exploration-only branches kept in `full/` and keeps only the final mechanism.

## Model

Server-side global item representation:

```text
g_i = E[i]
```

Global semantic anchors are produced by normed k-means over `E` and smoothed
with EMA:

```text
C_t = 0.8 C_{t-1} + 0.2 C_new
```

Candidate item anchor mixture:

```text
beta_i = softmax(-dist(norm(g_i), norm(C_k))^2)
```

Client history anchor prior:

```text
r_u = mean_{j in I_u+} beta_j
```

Personalized residual routing:

```text
beta'_ui = Normalize(beta_i * r_u)
d_ui = beta'_ui R_u
p_ui = g_i + lambda_u d_ui
score_ui = PrivateAffine_u(p_ui)
```

## Fixed Defaults

```text
latent_dim = 256
num_clusters = 8
item_emb_init_path = data/ml-100k/item_256d.npy
residual_gate = user
cluster_ema_decay = 0.8
num_round = 150
early_stop_patience = 20
```

The cleaned implementation intentionally removes the tuning-only controls for
rho, user-anchor temperature, user-anchor smoothing, hard/floor masks,
prototype/history recomposition, anchor-private adapters, and user towers.
