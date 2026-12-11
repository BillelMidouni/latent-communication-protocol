# Genesis-001 and Genesis-002 results

## Genesis-001

Two jointly trained PyTorch networks communicate through a continuous message.
The sender observes three categorical attributes. The receiver predicts all
three from the message alone. The dataset contains all 64 possible scenes,
with 48 training compositions and 16 held-out compositions.

A local CPU rerun with Python 3.15.2 and PyTorch 2.15.0 used
`python -m lcp.genesis --epochs 30 --seed 42` (8 coordinates, hidden width 64,
Adam at 0.005). Attribute accuracy was 56.25% (27/48) and exact scene accuracy
was 25.00% (4/16). The untrained networks scored 18.75% and 0%, respectively.
Predicting the training-set attribute modes scored 12.50% and 0%.
See the [full run log](../experiments/genesis-001-seed-42.log).

## Genesis-002

The width sweep used 100 epochs and seeds 42–46 at each width. Using the final
epoch in each [raw log](../experiments/genesis-002), the verification script
checks the 30-run inventory, metadata, summary agreement, and integer
denominators. The table shows pooled correct counts and rates. Sample SD
across five seeds is in percentage points. The held-out split for each seed
is shared across widths.

| Width | Correct attributes | Accuracy ± SD | Exact scenes | Accuracy ± SD |
|---:|---:|---:|---:|---:|
| 1 | 85/240 | 35.42% ± 3.90 | 1/80 | 1.25% ± 2.80 |
| 2 | 90/240 | 37.50% ± 5.31 | 3/80 | 3.75% ± 5.59 |
| 4 | 126/240 | 52.50% ± 10.87 | 16/80 | 20.00% ± 16.77 |
| 8 | 209/240 | 87.08% ± 6.32 | 53/80 | 66.25% ± 13.69 |
| 16 | 216/240 | 90.00% ± 4.75 | 61/80 | 76.25% ± 13.55 |
| 32 | 226/240 | 94.17% ± 6.14 | 70/80 | 87.50% ± 11.69 |

The training-mode baseline scored 15.42% attribute and 0% exact at every
width. Untrained networks scored 22.92–26.67% attribute and 0–3.75% exact.
At widths 1 and 2, the trained and untrained exact-scene counts were equal
within each width. Wider messages increased observed mean reconstruction
accuracy. The sweep measured continuous coordinate count. Both experiments
logged evaluation on the same held-out split during training and had no
dedicated validation partition. The supplied Genesis-002 logs use the legacy
`Genesis-001` label and omit environment metadata and some hyperparameters.

Audit the source logs with `python experiments/genesis-002/verify.py`.
