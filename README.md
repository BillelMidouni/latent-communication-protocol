# LCP — Latent Communication Protocol

**Experimental research on learned communication between artificial agents, without an intermediate natural-language message.**

> Research prototype, not an established interoperability standard. A successful sender–receiver experiment does **not** by itself demonstrate a universal conceptual language or communication between independently trained large language models.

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
- **Not yet implemented**: text-based LLM communication, independently trained receivers, other model families, timing/energy benchmarks.
- A low attribute error only establishes success on the synthetic task. It does not imply semantic universality, absence of shortcuts, or transfer across architectures.

## Experiment results

- [Genesis-001 reproduction and Genesis-002 log audit](research/genesis-001-002.md)
- [Genesis-003 — Neural Language Discovery](research/genesis-003.md)
- [Genesis-003 supplementary controls](research/genesis-003-controls.md)
- [Genesis-004 — Protocol Transfer](research/genesis-004.md)
- [Cortex-001 — Neural Reasoning](research/cortex-001.md)
- [Research journal](research/journal.md)

Run the complete Genesis-003 CPU sweep with `python -m lcp.genesis003`.
It saves metrics, PCA plots and checkpoints under `outputs/genesis-003/`.
For a smaller run, pass `--dimensions 8 --seeds 42`. Run the supplementary
controls with `python -m lcp.genesis003_controls` and the transfer sweep with
`python -m lcp.genesis004`.

Run the separate Cortex experiment with `python -m lcp.cortex.experiment`.
It saves model checkpoints, activation snapshots and diagnostic metrics under
`outputs/cortex-001/`.

## Repository layout

```text
lcp/
  genesis.py       # data, sender, receiver, training, evaluation
  genesis003.py    # checkpoint selection and latent-channel diagnostics
tests/
  test_genesis.py
research/
  hypotheses.md
  literature_review.md
.github/workflows/
  ci.yml
```

## Next experiments

1. Measure compositional generalization with multiple seeds and confidence intervals.
2. Run channel-width and noise ablations; compare learned and non-learned baselines at equal bandwidth.
3. Freeze the sender and train a new receiver, then test cross-seed protocol transfer.
4. Introduce relations, causal tasks, and independently trained model adapters.
5. Investigate representation alignment before claiming model-independent communication.

## Reproducibility

Use fixed random seeds, held-out attribute compositions, and report mean and standard deviation across seeds. Please include failed experiments in reports.

## License

Apache-2.0 (see LICENSE).
