# Genesis-003 — Neural Language Discovery

11 December 2026 · LCP research

## Executive Summary

A jointly trained channel reconstructed 10.00%, 40.00%, and 46.25% of held-out
scenes at widths 4, 8, and 32. Training-set attribute offsets improved exact
counterfactual reconstruction over equal-norm random edits in all five seeds
at widths 8 and 32, with mean gains of 32.13 and 42.24 percentage points.

A linear probe on the untrained width-32 sender decoded 97.50% of scenes,
compared with 92.50% on the trained sender. The arithmetic results support
reusable directions for single-attribute changes within some jointly trained
channels. Independent receiver interoperability and language emergence remain
open. [Per-run metrics and PCA plots](../experiments/genesis-003)

## Experimental design

The sender observes the three one-hot attributes of a synthetic scene. The
receiver sees only the sender output. We tested whether increasing channel
width improves held-out reconstruction and whether learned representations
support linear readout, single-attribute interventions and a relationship
between latent and attribute distances.

All 64 compositions were partitioned into 36 train, 12 validation and 16
test scenes. For each of seeds 42–46, the first split retains the same test
scenes as Genesis-002. The second split reserves validation from its 48
development scenes using seed + 1000. Widths 4, 8 and 32 share these partitions.
Adam (0.005) jointly trains the width-64 hidden-layer sender and receiver with
full-batch cross-entropy for 300 epochs. Minimum validation cross-entropy
selects a checkpoint. Test outcomes were excluded from model and probe
selection. Three checkpoints were selected at the 300-epoch boundary.

All aggregate rates below are means of five seed-level rates. The ± values
are sample standard deviations across seeds (percentage points for accuracy).
Each clean seed yields 16 exact-scene decisions and 48 attribute decisions.
Seeds reuse the 64-scene universe, and comparisons are descriptive.

## Reconstruction and linear readout

Each table cell reports attribute accuracy / exact scene accuracy, in percent.

| Width | Trained receiver | Untrained pair | Train-mode guesses | Trained sender + probe | Untrained sender + probe |
|---:|---:|---:|---:|---:|---:|
| 4 | 56.67 ± 9.59 / 10.00 ± 9.48 | 25.83 / 1.25 | 16.25 / 0.00 | 58.33 / 15.00 | 52.08 / 11.25 |
| 8 | 77.08 ± 6.42 / 40.00 ± 12.18 | 25.42 / 3.75 | 16.25 / 0.00 | 82.92 / 52.50 | 73.75 / 42.50 |
| 32 | 80.00 ± 9.03 / 46.25 ± 18.54 | 24.17 / 1.25 | 16.25 / 0.00 | 97.50 / 92.50 | 99.17 / 97.50 |

Linear probes use ridge regression on the frozen messages to recover
one-hot attributes, with an unpenalized intercept. The penalty is selected by
validation attribute accuracy from 0.0001, 0.01, 1, and 100. The matched
untrained control uses the sender's initial parameters. A high-dimensional
random projection of the explicit one-hot source can preserve substantial
decodable information. Genesis-002 used more training scenes and a different
checkpoint rule, so differences between experiments combine protocol changes.
[Genesis-002 audit](genesis-001-002.md)

## Representation geometry

Centered PCA is fitted on training messages and projects held-out messages
without refitting. The first two axes explain 67.94%, 43.85%, and 43.05% of
training variance at widths 4, 8, and 32. Each plot shows the same 16 scenes
colored separately by each attribute. Axis signs and orientations can vary
across runs.

![Width 8, seed 42. Held-out PCA projections colored by ground-truth attribute.](../experiments/genesis-003/dim_8_seed_42/pca.svg)

Pearson correlations between Euclidean latent distance and Hamming attribute
distance were 0.36 ± 0.15, 0.50 ± 0.08 and 0.53 ± 0.09 across widths. Each run
uses 120 unordered test-scene pairs. A two-sided permutation test shuffles
whole scene labels to preserve pair dependence (999 permutations with
plus-one correction). Nominal per-run p-values ranged from 0.001 to 0.009.
These are exploratory, unadjusted values. The test measures association
within a representation, including structure that can come from the input.

## Single-attribute counterfactuals

For each directed value change, average sender-message differences over
training scene pairs that differ only in that attribute. Add the offset to
held-out source messages whose matching target is also held out. The
controls use the unchanged source or 64 isotropic random directions at each
learned offset's norm. There are 32, 30, 32, 30 and 34 eligible directed edits
across the five seeds. Exact accuracy requires both the desired change and
preservation of the other attributes.

| Width | Learned edited attribute | Learned unchanged attributes | Learned exact | Random exact | No edit exact | Paired learned − random exact |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 49.45% | 47.90% | 8.88% | 1.07% | 0.00% | 7.81 ± 11.26 pp |
| 8 | 75.69% | 70.03% | 33.75% | 1.62% | 0.67% | 32.13 ± 12.42 pp |
| 32 | 81.90% | 76.16% | 43.91% | 1.67% | 1.25% | 42.24 ± 15.52 pp |

Width 4 had zero exact counterfactual successes in two seeds, each below its
random control. At width 32, a majority of edits still failed exact
reconstruction. The edits cover one factor at a time, and edited vectors can
leave the sender's output range. The random-direction comparison measures
within-channel directional specificity.

## Channel interventions

Ablated coordinates are replaced with their training means. In addition to
testing every coordinate separately, we remove the top quarter, half and all
coordinates ranked by training variance. The minimum over single-coordinate
ablations is a descriptive worst case on the test data.

| Width | Clean exact | Worst single | Top quarter | Top half | All |
|---:|---:|---:|---:|---:|---:|
| 4 | 10.00% | 1.25% | 8.75% | 7.50% | 1.25% |
| 8 | 40.00% | 20.00% | 20.00% | 11.25% | 0.00% |
| 32 | 46.25% | 35.00% | 32.50% | 23.75% | 0.00% |

For independent Gaussian coordinate noise, each level is a multiplier of
the training messages' pooled centered RMS. We reuse the same 64 draws per
scene across levels. Exact-scene rates are averaged over draws within seed.

| Width | 0 | 0.25× | 0.5× | 1× | 2× |
|---:|---:|---:|---:|---:|---:|
| 4 | 10.00% | 9.04% | 6.48% | 3.32% | 1.60% |
| 8 | 40.00% | 33.42% | 25.51% | 12.13% | 4.28% |
| 32 | 46.25% | 44.63% | 40.14% | 27.68% | 12.11% |

Post-training uniform quantization uses the known tanh range [−1, 1] and
the frozen receiver. Entries show mean exact accuracy at each fixed-length
payload budget (bits per scene = width × bits per coordinate). Payload
length excludes framing and shared model parameters. Symbol collisions and
both accuracy metrics are recorded in the per-run JSON.

| Width | 1 bit/coord | 2 bits/coord | 3 bits/coord | 4 bits/coord | 8 bits/coord |
|---:|---:|---:|---:|---:|---:|
| 4 | 5.00% / 4 bits | 7.50% / 8 bits | 10.00% / 12 bits | 8.75% / 16 bits | 10.00% / 32 bits |
| 8 | 17.50% / 8 bits | 36.25% / 16 bits | 38.75% / 24 bits | 40.00% / 32 bits | 40.00% / 64 bits |
| 32 | 27.50% / 32 bits | 41.25% / 64 bits | 45.00% / 96 bits | 43.75% / 128 bits | 45.00% / 256 bits |

A task-specific fixed code sends all three source values in six bits and
reconstructs every scene exactly given a shared attribute schema. The learned
quantizer therefore provides a channel sensitivity measurement for this task.
Accuracy is not empirically monotonic in nominal bit budget with a frozen
receiver.

## Reproduction and limits

Run `python -m lcp.genesis003` with Python and PyTorch installed. The recorded
run used Python 3.15.2, PyTorch 2.15.0 and one CPU thread on macOS arm64.
The command writes metrics, train-fitted PCA plots and selected inference
checkpoints to `outputs/genesis-003/`. Each checkpoint contains both state
dicts, architecture dimensions, selection epoch, seed and split tensors.
Raw reproducibility records, including validation curves and test coordinates,
are versioned under [experiments/genesis-003](../experiments/genesis-003).
Checkpoint binaries are generated locally.

The task exposes the complete symbolic input to the sender, varies three
independent factors, and jointly optimizes both networks. The results are
specific to this scene universe and these architectures. A cross-seed
sender/receiver swap with frozen weights and the same held-out compositions
would directly test whether independently learned channels are compatible.
