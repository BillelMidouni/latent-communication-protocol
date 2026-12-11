# Genesis-003 supplementary controls

11 December 2026 · LCP research

## Summary

Exact single-attribute arithmetic reached 100% on raw one-hot inputs and on
32-dimensional Gaussian projections. At width 32, the untrained sender with
a fitted probe reached 97.46% exact edit accuracy, compared with 89.17% after
joint training. These controls demonstrate that additive edit structure and
distance alignment can arise from the source representation before training.
Under the matched readout, this training recipe did not consistently improve
either property. [Per-run results](../experiments/genesis-003-controls/metrics.json)

## Design

We crossed dataset partition seeds 42 and 43 with model initialization seeds
101–105 and channel widths 4, 8 and 32. Each partition contains 36 training,
12 validation and 16 test compositions. Initial and trained sender conditions
use the same initialization per run. Training uses the Genesis-003 Adam
recipe for up to 300 epochs and selects minimum validation cross-entropy.
The sampled untrained Gaussian projection is scaled by the square root of
its output width and is fixed by model seed, independent of partition seed.

The raw and identity conditions coincide. The identity map sends all 12
one-hot coordinates, and the receiver takes an argmax within each block of
four. Every other condition uses the same fitted affine ridge probe, trained
on the training scenes with its penalty selected by validation attribute
accuracy. The width-matched Gaussian projection supplies a linear encoder
baseline with zero learned encoder parameters. The learned and untrained
nonlinear encoders share the Genesis architecture.

We estimate each directed offset on matched training pairs that differ only
in the intervened attribute. We apply the offsets to held-out sources with
held-out target counterparts. There are 32 directed edits on split 42 and 30
on split 43. Controls use no change and 64 isotropic directions of matching
norm per edit. Geometry uses the same Euclidean–Hamming Pearson correlation
as Genesis-003 on 120 pairs per split. All rows average 10 split/initialization
runs, except the deterministic identity row, which averages two splits.
The JSON records accuracy by edited and unchanged attributes and
permutation p-values.

## Results

All accuracy columns are percentages of exactly reconstructed scenes.
The clean column uses 16 scenes per run. Edited columns use the eligible
directed pairs.

| Width | Encoder | Clean | Estimated edit | Equal-norm random edit | No edit | Pearson r |
|---:|---|---:|---:|---:|---:|---:|
| 12 | One-hot identity | 100.00 | 100.00 | 3.00 | 0.00 | .996 |
| 4 | Gaussian linear | 21.25 | 17.21 | 2.64 | 2.23 | .433 |
| 4 | Untrained sender | 15.00 | 11.27 | 2.93 | 2.90 | .317 |
| 4 | Trained sender | 13.75 | 7.19 | 0.75 | 0.33 | .295 |
| 8 | Gaussian linear | 83.75 | 83.71 | 3.25 | 0.31 | .579 |
| 8 | Untrained sender | 42.50 | 41.46 | 4.15 | 2.27 | .462 |
| 8 | Trained sender | 44.38 | 40.23 | 2.13 | 0.33 | .411 |
| 32 | Gaussian linear | 100.00 | 100.00 | 0.65 | 0.00 | .760 |
| 32 | Untrained sender | 97.50 | 97.46 | 3.28 | 0.31 | .606 |
| 32 | Trained sender | 90.00 | 89.17 | 3.37 | 0.31 | .559 |

The identity result follows from the one-hot construction. Replacing a
category changes exactly two coordinates by ±1, independently of the other
attributes. Euclidean distance is the square root of twice Hamming distance.
Linear projection preserves vector addition, though the fitted decoder may
fail to recover categories after projection to a narrow channel.

Joint training changed representations and sometimes improved linear
readout per run. Mean matched-probe clean accuracy moved by −1.25, +1.88,
and −7.50 percentage points at widths 4, 8, and 32. Mean exact-edit changes
were −4.08, −1.23 and −8.29 points, with across-run SDs of 10.88, 10.07
and 12.36 points. Mean geometry correlations fell by .021, .051 and .047,
respectively. The directions varied across runs. These results concern linear
recoverability. The separately trained joint receiver in Genesis-003
answers a different question about interventions on the learned channel.
[Original Genesis-003 report](genesis-003.md)

## Reproduction

Run `python -m lcp.genesis003_controls`. The output contains both seed
axes, exact compositions and per-condition metrics. Seeds within a
partition share test scenes, and both partitions come from the same
64-composition universe. The two partitions limit generalization about
training effects across datasets.
