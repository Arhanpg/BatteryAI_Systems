# Baseline protocol

The final paper must compare the selected research model against baselines on the **same cell-disjoint leave-one-source-out split**:

1. Ridge regression over engineered features (a feature-based battery-health baseline).
2. PCR plus Ridge (a low-dimensional linear baseline).
3. Feature-history GRU.
4. Hierarchical curve-temporal model: a CNN encodes the per-cycle 128-point voltage curve and a GRU models cycle history. This is **CPLSTM-inspired**, independently implemented, and must not be called an exact reproduction unless the original authors' preprocessing and hyperparameters are replicated.

The existing Phase 2 runner implements these. Report the implementation identity, split, seed, preprocessing contract, and output folder for every baseline. Do not compare against a number copied from another paper with a different dataset/split.

RUL must be labeled as `observed-EOL only`, because it excludes censored cells.
