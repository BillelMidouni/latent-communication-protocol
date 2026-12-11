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
