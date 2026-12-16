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

### Research priority clarification

- Set native, non-linguistic communication between AI agents as LCP's primary
  objective. Allocate approximately 70% of research effort to neural
  communication and 30% to mechanistic interpretability and reasoning. Cortex
  will investigate which intermediate neural states support communication
  and distributed reasoning.
- Prioritize Genesis-005 population training with randomized partners.
  Evaluate frozen held-out pairings, newcomers, independent zero-shot swaps,
  calibration and bandwidth. Treat shared training conventions and spontaneous
  interoperability as separate experimental questions.
- Follow with Genesis-006 tasks that require agents to pool complementary
  private observations through learned messages. The planned Python framework
  will support multiple message types, model adapters and reasoning-state
  exchange. These entries record planned research.
  [Roadmap](roadmap.md) · [Hypotheses](hypotheses.md)

### Genesis-005 population sweep

- Completed all 18 width, split and seed groups across five training conditions.
  At width 32, the combined alignment losses reached 72.08% exact accuracy on
  frozen held-out population pairings. Independent zero-shot swaps reached
  0.52%. Both the fixed symbolic code and the Gaussian projection with a
  fitted linear readout reached 100% at that width.
- Evaluated receivers introduced after population training, ran the Genesis-004
  calibration methods on prespecified edges, and compared FP32 and FP16
  payloads. [Genesis-005 report](genesis-005.md)

### Genesis-006 collaborative experiments

- Learned channels fit the parity truth tables for two, three and five
  agents. Held-out permutation compositions stayed near the exact
  single-agent population ceiling. The symbolic baseline solved all cases.
- An explicit distributed frontier solved held-out five-hop graphs with
  enough communication. Cutting the channel brought accuracy back to
  chance. Longer chains remained near chance under the tested ring budgets.
  The fixed symbolic frontier matched the learned gates.
  [Genesis-006 report](genesis-006.md)

### Genesis-007 pretrained model experiment

- Qwen-to-Qwen and Qwen-to-SmolLM2 each recovered all 32 private bits
  on held-out retrieval examples and flipped all answers under paired
  message swaps. The generated-text and full-context controls also
  solved retrieval. All five additional task families stayed at chance
  in their small exploratory runs.
- Verified native binary exchange between separately spawned model
  processes and recorded zero sender generation calls. The pinned
  Llama checkpoint required credentials, so the cross-family run used
  the public SmolLM2 checkpoint. [Genesis-007 report](genesis-007.md)
