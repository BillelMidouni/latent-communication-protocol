# LCP — Latent Communication Protocol

**LCP develops a native communication protocol for multiple AI agents that exchange learned messages directly, without intermediate translation into human language.**

Allocate approximately 70% of research effort to neural communication and 30% to mechanistic interpretability and neural reasoning. Cortex supports LCP by investigating which intermediate neural states are useful for communication and distributed reasoning.

## Research question

Can a sender learn to communicate information about structured observations to a receiver through a bandwidth-limited continuous or discrete channel, and can those messages generalize to unseen combinations of attributes?

**Genesis-001** is the smallest falsifiable experiment: two networks jointly train on synthetic scenes. The sender sees a scene, the receiver receives only a learned latent message, and the receiver predicts the scene attributes.

## Quickstart

Python 3.10+ and PyTorch required.

```bash
python -m pip install -e ".[dev]"
python -m lcp.genesis --epochs 30 --seed 42
pytest -q
```

Training emits per-epoch JSON lines plus a final JSON summary. CPU is supported. Increase epochs or change hyperparameters to explore reliability.

## Baselines and limitations

- **No-message receiver**: the training-set attribute modes, evaluated on the held-out test split.
- **Untrained sender–receiver**: measured before optimization.
- **Learned continuous message**: trained jointly, evaluated on held-out compositions of attributes.
- **Protocol transfer**: Genesis-004 evaluated frozen swaps between independently trained pairs and measured transfer after calibration.
- A low attribute error only establishes success on the synthetic task. It does not imply semantic universality, absence of shortcuts, or transfer across architectures.

## Experiment results

- [Genesis-001 reproduction and Genesis-002 log audit](research/genesis-001-002.md)
- [Genesis-003 — Neural Language Discovery](research/genesis-003.md)
- [Genesis-003 supplementary controls](research/genesis-003-controls.md)
- [Genesis-004 — Protocol Transfer](research/genesis-004.md)
- [Genesis-005 — Shared Neural Communication](research/genesis-005.md)
- [Genesis-006 — Collaborative Intelligence](research/genesis-006.md)
- [Genesis-007 — Real Neural Communication](research/genesis-007.md)
- [Cortex-001 — Neural Reasoning](research/cortex-001.md)
- [Research journal](research/journal.md)

Run the complete Genesis-003 CPU sweep with `python -m lcp.genesis003`.
It saves metrics, PCA plots and checkpoints under `outputs/genesis-003/`.
For a smaller run, pass `--dimensions 8 --seeds 42`. Run the supplementary
controls with `python -m lcp.genesis003_controls` and the transfer sweep with
`python -m lcp.genesis004`. Run the Genesis-005 population sweep with
`python -m lcp.genesis005`. Run the collaborative experiments with
`python -m lcp.genesis006`.

Run the separate Cortex experiment with `python -m lcp.cortex.experiment`.
It saves model checkpoints, activation snapshots and diagnostic metrics under
`outputs/cortex-001/`.

## Repository layout

```text
lcp/
  genesis.py       # data, sender, receiver, training, evaluation
  genesis003.py    # checkpoint selection and latent-channel diagnostics
  genesis005.py    # population training and frozen compatibility
tests/
  test_genesis.py
research/
  hypotheses.md
  roadmap.md
  literature_review.md
.github/workflows/
  ci.yml
```

## Run the pretrained model demo

The demonstration spawns two local processes. A frozen Qwen sender
encodes its private context, and a frozen Qwen or SmolLM2 receiver
answers with a binary latent frame and its own query. The sender performs
zero text generation calls. The Genesis-007 report has pinned setup,
training and demonstration commands for both model pairings.
[Genesis-007 reproduction](research/genesis-007.md#reproduction)

The reusable runtime lives in `lcp/protocol/`, `lcp/network.py`
and `lcp/adapters/`.

The [research roadmap](research/roadmap.md) defines the experiment controls and modular Python framework. The [research hypotheses](research/hypotheses.md) specify what evidence would support each claim.

## Reproducibility

Use fixed random seeds, held-out attribute compositions, and report mean and standard deviation across seeds. Please include failed experiments in reports.

## License

Apache-2.0 (see LICENSE).
