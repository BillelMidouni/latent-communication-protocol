# Research journal

## 2026-12-11

- Aligned the Genesis-003 branch with the Genesis-001 merge on main. The five
  inherited tests passed in the existing local PyTorch environment.
- Reproduced the Genesis-001 CPU quickstart and audited all 30 Genesis-002 raw
  logs. Every preliminary mean matched the corresponding count-based rate.
  [Historical results](genesis-001-002.md)
- Reserved validation scenes from the original development set and retained
  the original per-seed test holdout. Defined the training-offset, random
  direction, no-edit and random-sender controls before the Genesis-003 sweep.
- Completed all 15 width/seed runs. At width 4, two seeds had zero exact
  counterfactual matches. At width 32 the untrained sender supported higher
  linear-probe accuracy than the trained sender. Three validation-selected
  epochs landed at the epoch cap. [Genesis-003 report](genesis-003.md)

### Supplementary controls and protocol transfer

- Crossed dataset split seeds 42–43 with model initialization seeds 101–105.
  The one-hot identity and 32-dimensional Gaussian projection both achieved
  perfect exact attribute edits. The trained width-32 sender lost 8.29
  percentage points of exact edit accuracy relative to the same untrained
  initialization with a matched linear readout.
  [Supplementary controls](genesis-003-controls.md)
- Evaluated 150 frozen compatibility cells and 4,320 adapter fits. Width-32
  zero-shot transfer reached 1.09% exact accuracy. Orthogonal alignment
  recovered 45.39% with 32 paired fitting examples and 12 labeled validation
  examples. Reloaded all 30 pair checkpoints and reproduced every matrix cell.
  [Genesis-004 report](genesis-004.md)

### Cortex-001

- Built balanced counterfactual graph families with randomized entity IDs,
  distractors and longer-chain holdouts. Breadth-first search verified
  every label and positive path length before training.
- Trained three instrumented Transformers. Mean accuracy was 50.78%
  on unseen two- to four-hop graphs and 49.74% on five- to six-hop graphs.
  Layer-0 and untrained controls explained the apparent hop-4 readout on
  four-hop graphs. Patching and head ablation produced no consistent
  evidence of a learned traversal mechanism.
- Repeated the three training runs with identical validation histories
  and probe metrics. Reloaded the checkpoints and reproduced every saved
  attention, residual and logit snapshot.
  [Cortex-001 report](cortex-001.md)
