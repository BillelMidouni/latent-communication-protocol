# Research hypotheses

## H1 — Learned transmission

Jointly trained sender/receiver agents can predict held-out synthetic attribute combinations better than a no-message baseline.

**Metric:** exact-scene accuracy and per-attribute accuracy on held-out compositions, across at least five random seeds.

## H2 — Channel efficiency

Some continuous message dimensions provide similar task accuracy to a larger channel with lower communication payload.

**Metrics:** accuracy versus message bytes (FP32 and FP16), measured encoder/decoder runtime, and variance across seeds. Equal-information equivalence is not assumed.

## H3 — Protocol transfer to a newly trained receiver

A new receiver trained with a frozen sender can decode messages about unseen compositions.

**Control:** new receiver must not receive the sender's input; compare to a freshly jointly trained pair.

## H4 — Independent protocol alignment

Two independently trained pairs can be aligned with a small calibration dataset, with performance compared to random alignment and paired full retraining.

Genesis-004 tested frozen transfer and calibration with orthogonal, linear and
nonlinear adapters. The random-alignment and full-retraining comparisons remain
part of the hypothesis. [Genesis-004 results](genesis-004.md)

## H5 — Shared conventions under partner randomization

At matched training compute and bandwidth, population training with randomized
partners improves exact-scene accuracy on frozen, unseen pairings over fixed
partnerships. Test whether a shared latent representation or a contrastive loss
accounts for additional gains by ablating each. Report per-attribute accuracy and
the gap to seen pairings over multiple seeds.

## H6 — Zero-shot transfer across independent training runs

Independently trained agents can communicate above chance on unseen compositions
without cross-agent adaptation or calibration. Test frozen agents from separate
runs with no shared learned components or alignment objective between runs.
Compare with unaligned Genesis-004 swaps and measure how much calibration is
needed to approach matched-partner accuracy. Transfer after onboarding to a
shared convention tests H5 or H3, depending on how the newcomer was trained.

## H7 — Learned messages support collaboration

On tasks with complementary private observations, learned messages improve
joint success over no-message, shuffled-message and random-message controls.
Measure task-specific gains from additional rounds, bidirectionality and learned
timing or lengths under matched bit budgets. Compare with symbolic communication
and a centralized oracle, and verify that each local view is insufficient for
perfect performance.

## H8 — Intermediate states carry information useful for communication

Messages derived from selected intermediate states improve distributed task
performance at matched bandwidth over messages from control states. Use probes
to nominate states and use patching or ablation to test causal contribution.
Carry forward early-layer and untrained-model controls from Cortex-001.

## Threats to validity

- Dataset generation can leak attributes or rely on shortcuts.
- Reconstruction of three toy attributes is not evidence for language-like semantics.
- Shared initialization or joint training can hide alignment difficulties.
- Continuous payload size is not equal to natural-language token count or information content.
- Small benchmarks can overfit; report holdout splits and seeds.
- Partner identities, shared examples and model selection can leak information
  about test pairings. Record exposure during training, selection and onboarding.
- Each task must establish its own evidence for language emergence, compression
  or interoperability. Scope conclusions to the tested tasks and models.
