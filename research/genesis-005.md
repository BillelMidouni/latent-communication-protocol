# Genesis-005 — Shared Neural Communication

Frozen width-32 senders and receivers reached **72.08% exact scene accuracy**
on pairings withheld from population training when trained with both alignment
losses. Zero-shot swaps between independently trained pairs achieved
**0.52%** at the same width, below the uniform-guess expectation of 1.56%.
Fixed symbolic encoding and a Gaussian projection with a fitted linear readout
both reached 100% at width 32. The population result demonstrates transfer
within the tested training convention. [Numerical summary](../experiments/genesis-005/summary.json)

## Design

Each run used five senders and five receivers, with the architectures and
Adam learning rate from Genesis-004. The sweep crossed widths 4, 8 and 32,
dataset splits 42 and 43, and model seeds 101–103. Each condition ran for
300 epochs with 36 training scenes, 12 validation scenes and 16 held-out
compositions per split.

- Fixed pairs used independent initializations and disjoint optimizers. The
  diagonal of their frozen matrix contains matched partners. Its off-diagonal
  cells are independent zero-shot swaps between models with the same
  architecture, task, and scene partitions.
- A randomized epoch used one perfect matching. Four cyclic matchings were
  shuffled in blocks, with one of the five cyclic matchings excluded for
  the full run. Thus each sender saw four receivers equally often and each
  receiver saw four senders. Fixed and randomized conditions used the same
  model capacity and number of reconstruction updates.
- The ablations add a shared-space loss that pulls each sender's message
  toward the population mean for the same training scene, a contrastive loss
  that scores matching scenes against other training scenes across senders,
  or both. The losses reuse the same sender outputs and add computation.
- Checkpoint selection uses only the diagonal pairing, which sees training
  from epoch one. Each sender and its diagonal receiver are restored at
  their shared best validation epoch. Compatibility matrices include all
  directed pairings and use frozen weights.
- A new receiver was fit with one frozen population sender on the same
  training split. Validation used that sender. Evaluation separates that
  onboarding partner from the other four population senders.

## Frozen compatibility and bandwidth

Exact scene accuracy in percent, averaged over the six split–seed groups per
width. The linked summary also reports per-attribute accuracy and descriptive
standard deviation across groups. Groups reuse scene partitions across model
seeds, so group dispersion is not an independent-sample confidence interval.

| Condition | Width 4 | Width 8 | Width 32 |
|---|---:|---:|---:|
| Untrained matched pairs | 1.04 | 1.67 | 1.88 |
| Fixed matched pairs | 9.79 | 27.92 | 50.21 |
| Independent zero-shot swaps | 0.42 | 0.36 | 0.52 |
| Randomized, seen pairings | 3.44 | 34.58 | 38.12 |
| Randomized, held-out pairings | 2.71 | 34.79 | 34.17 |
| Shared-space loss, held-out pairings | 2.08 | 34.79 | 29.58 |
| Contrastive loss, held-out pairings | 6.67 | 44.17 | 71.88 |
| Both losses, held-out pairings | 6.67 | 45.21 | 72.08 |
| Both losses, new receiver with unseen partners | 7.29 | 51.56 | 87.24 |
| Gaussian projection with ridge readout | 22.92 | 84.38 | 100.00 |
| No-message training-set modes | 0.00 | 0.00 | 0.00 |
| Fixed symbolic encoding | 100.00 | 100.00 | 100.00 |

Continuous messages use 128, 256, or 1,024 payload bits at FP32 and 64, 128,
or 512 bits at FP16. FP16 was evaluated by casting the message before
decoding, using FP32 decoders. Aggregate exact accuracy was unchanged at the
reported widths. The Gaussian projection uses the same payload budgets and
a ridge readout fit on training scenes with validation-only selection.
The symbolic code represents the three four-valued attributes in six bits
and fits in one byte. These payload counts exclude framing and transport.

## Calibration

The calibration sweep used one prespecified directed edge per run for each
transfer regime, from sender 0 to the receiver withheld from it in the
randomized conditions. The same edge was evaluated as an independent swap
in the fixed condition. This is a subset of the full compatibility matrices.

Orthogonal Procrustes, linear ridge and nonlinear residual adapters reused
the Genesis-004 procedures with two seeded nested draws at 1, 2, 4, 8, 16,
and 32 paired training scenes. Every fitted adapter uses 12 additional
labeled validation scenes for selection. Zero examples means a frozen
unadapted swap with no calibration labels. A budget of n paired examples
uses 64 × width × n bits for both FP32 latent streams, excluding identifiers,
framing, and any traffic for validation labels. The adapter runs on the
receiver side and does not increase the inference payload.

At width 32 the selected independent edges averaged 0.00% unadapted and
42.71% with a linear adapter at 32 paired examples. The corresponding
randomized edges averaged 36.46% unadapted and 38.54% with a nonlinear
adapter at 32 examples. [Calibration curves](../experiments/genesis-005/calibration.svg)

## Reproduction

```bash
python -m lcp.genesis005
python experiments/genesis-005/summarize.py outputs/genesis-005 experiments/genesis-005
```

Per-run JSON and checkpoints are generated under `outputs/genesis-005/`.
The numerical summary and plot are derived from those records. The dataset
is a toy reconstruction task with a known compact symbolic solution.
The experiment supports claims about the tested shared training convention
and the measured calibration setup. Claims about language emergence,
compression or interoperability across architectures remain open.
