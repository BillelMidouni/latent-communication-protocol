# Genesis-004 — Protocol Transfer

11 December 2026 · LCP research

## Summary

Frozen sender–receiver swaps achieved at most 1.09% mean exact reconstruction
across widths 4, 8 and 32, despite matched-pair means of 11.25%, 25.63% and
54.38%. At width 32, orthogonal alignment using 32 paired training scenes
reached 45.39% exact reconstruction. With four paired scenes it reached 5.00%.
The results show partial recovery with calibration and weak zero-shot
compatibility on this synthetic task. [Run records](../experiments/genesis-004)

## Design

We trained five independent sender–receiver pairs (initialization seeds
101–105) at each width for each dataset split seed (42 and 43), for 30 pairs
total. Models within a width and split use identical training, validation
and test compositions. They share architecture and objective. Each pair
has independently initialized weights and its own Adam optimizer. The
selected checkpoint minimizes cross-entropy on the 12 validation scenes
over 300 epochs. For each width and split, the frozen compatibility matrix
evaluates all 25 directed sender–receiver combinations on the same 16 held-out
scenes. Its diagonal contains the original matched pairs.

For each off-diagonal combination, an adapter receives the new sender's
latent and predicts the latent expected by the target receiver. At each
budget, adapter fitting sees both sender encodings of the same training
scenes. Two independently drawn permutations of the 36 training scenes
supply nested budgets of 1, 2, 4, 8, 16, and 32. Each permutation is shared
across pairs and methods within the split. Source and target networks are
frozen. Adapter selection uses the 12 labeled validation scenes to score
receiver cross-entropy and uses no paired target latents from validation.
These 12 additional labeled scenes are part of the selection protocol
and are separate from the paired calibration budget. The 16 test scenes
are excluded from all fitting and selection.

- **Orthogonal Procrustes** fits a centered rotation or reflection with a
  translation. SVD solves the orthogonal fit with an optional identity
  prior to handle rank-deficient calibration sets. Validation chooses the
  prior from .001, .1, 1, 10 and zero (zero excluded for a one-point fit).
- **Linear** fits an affine map by ridge regression toward the identity,
  with the same four positive penalties.
- **Nonlinear** fits a residual two-layer GELU MLP with a hidden width of
  twice the message width. AdamW minimizes latent squared error. Validation
  chooses a checkpoint at step 1, 5, 15 or 40.

## Frozen compatibility and payload

| Width | Matched attribute | Matched exact | Zero-shot attribute | Zero-shot exact | Sender / receiver parameters | Float32 bits per scene |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 55.00% | 11.25% (18/160) | 20.94% | 0.16% (1/640) | 1,092 / 1,100 | 128 |
| 8 | 67.08% | 25.63% (41/160) | 21.77% | 0.00% (0/640) | 1,352 / 1,356 | 256 |
| 32 | 81.67% | 54.38% (87/160) | 24.01% | 1.09% (7/640) | 2,912 / 2,892 | 1,024 |

The six full matrices are recorded as `frozen_matrix[source][destination]`
with both metrics for each cell. The width-32, split-43 matrix below shows
exact accuracy in percent. Rows are senders and columns are receivers.
Each entry represents 16 test scenes.

| Sender | 101 | 102 | 103 | 104 | 105 |
|---:|---:|---:|---:|---:|---:|
| 101 | 62.50 | 0 | 0 | 0 | 0 |
| 102 | 6.25 | 81.25 | 0 | 0 | 6.25 |
| 103 | 0 | 0 | 56.25 | 6.25 | 6.25 |
| 104 | 0 | 0 | 0 | 31.25 | 0 |
| 105 | 0 | 0 | 0 | 0 | 50.00 |

[Width 32, split 43 raw record](../experiments/genesis-004/width_32_split_43.json)

## Calibration curves

Each cell shows mean exact scene accuracy in percent, pooled over two split
seeds, 20 directed pairs per split and two calibration draws per pair. This
gives 1,280 decisions per cell. Models, test scenes and nested calibration
subsets are reused, so the decisions are dependent.

| Width | Adapter | 1 | 2 | 4 | 8 | 16 | 32 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 4 | Orthogonal | 0.31 | 0.70 | 1.33 | 2.42 | 4.14 | 4.06 |
| 4 | Linear | 0.31 | 0.23 | 0.86 | 2.11 | 2.73 | 2.42 |
| 4 | Nonlinear | 0.39 | 0.16 | 0.47 | 1.09 | 2.19 | 1.64 |
| 8 | Orthogonal | 0.16 | 0.39 | 1.48 | 5.62 | 8.75 | 9.69 |
| 8 | Linear | 0.16 | 0.23 | 1.02 | 4.06 | 7.89 | 10.86 |
| 8 | Nonlinear | 0.00 | 0.23 | 0.31 | 1.56 | 3.98 | 5.23 |
| 32 | Orthogonal | 0.00 | 0.62 | 5.00 | 20.86 | 39.38 | 45.39 |
| 32 | Linear | 0.00 | 0.62 | 3.98 | 19.38 | 40.16 | 44.84 |
| 32 | Nonlinear | 1.02 | 0.94 | 1.33 | 6.09 | 25.70 | 36.48 |

At 32 paired examples, width-32 attribute accuracy reached 77.45% with
orthogonal, 76.98% with linear and 72.63% with nonlinear alignment. For
width-32 orthogonal alignment the matched-to-adapted exact gap remained
8.98 percentage points. At width 4, several trajectories peaked at 16
examples and then declined. These results compare the specified adapter
families and training budgets.

Orthogonal and linear adapters store 20, 72 and 1,056 coefficients at
widths 4, 8 and 32, including the bias. The orthogonal map has
(d(d-1)/2+d) continuous degrees of freedom including translation. Nonlinear
adapters store 76, 280 and 4,192 trainable parameters. All adapters run on
the receiving side and leave the transmitted float32 payload unchanged.
The table reports nominal payload, excluding framing and adapter weights.
If two calibration messages are exchanged in float32 for each paired
example, their combined raw payload is (64dn) bits at width (d) and
budget (n), excluding scene identifiers and label exchange.

## Reproduction and limits

Run `python -m lcp.genesis004`. The CLI produces six JSON records and
30 matched-pair checkpoints under `outputs/genesis-004/`. The records
include partition membership, calibration order, selection values, both
accuracy metrics and all directed pairs. Adapter states are reproducible
from the seeds, calibration orders and pair checkpoints.

This study assumes access to paired sender outputs and labeled validation
scenes, fixed dimensionality, a shared synthetic scene schema and identical
training partitions within a group. Calibration success under these
conditions does not establish a common learned protocol across
architectures or datasets. The source schema itself supports a six-bit
lossless code, so these payloads do not demonstrate compression.
