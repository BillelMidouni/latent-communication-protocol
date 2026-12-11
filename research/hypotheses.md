# Research hypotheses

## H1 — Learned transmission

Jointly trained sender/receiver agents can predict held-out synthetic attribute combinations better than a no-message baseline.

**Metric:** exact-scene accuracy and per-attribute accuracy on held-out compositions, across at least five random seeds.

## H2 — Channel efficiency

Some continuous message dimensions provide similar task accuracy to a larger channel with lower communication payload.

**Metrics:** accuracy versus message bytes (FP32 and FP16), measured encoder/decoder runtime, and variance across seeds. Equal-information equivalence is not assumed.

## H3 — Protocol transfer (not yet implemented)

A new receiver trained with a frozen sender can decode messages about unseen compositions.

**Control:** new receiver must not receive the sender's input; compare to a freshly jointly trained pair.

## H4 — Independent protocol alignment (not yet implemented)

Two independently trained pairs can be aligned with a small calibration dataset, with performance compared to random alignment and paired full retraining.

## Threats to validity

- Dataset generation can leak attributes or rely on shortcuts.
- Reconstruction of three toy attributes is not evidence for language-like semantics.
- Shared initialization or joint training can hide alignment difficulties.
- Continuous payload size is not equal to natural-language token count or information content.
- Small benchmarks can overfit; report holdout splits and seeds.
