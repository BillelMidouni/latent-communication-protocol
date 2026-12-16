# LCP research roadmap

The primary objective is a native communication protocol through which multiple
AI agents exchange learned messages without intermediate translation into human
language. Allocate approximately 70% of research effort to neural communication
and 30% to mechanistic interpretability and reasoning. Cortex uses the latter
allocation to identify intermediate neural states that support communication
and distributed reasoning.

## Genesis-005 — Shared Neural Communication

The initial population sweep and controls are recorded in the
[Genesis-005 report](genesis-005.md).

Train populations of senders and receivers on the compositional reconstruction
task. Sample partners from the allowed training pairs, balancing partner
exposure and excluding designated sender–receiver edges from training and
model selection. Compare fixed and randomized pairings under matched compute
and model capacity. Evaluate a shared latent representation and contrastive
alignment with ablations that remove each intervention. Use training scenes
only to construct alignment examples.

Evaluate frozen agents on held-out compositions and report directed
sender–receiver compatibility matrices for these conditions:

| Condition | Exposure and inference |
|---|---|
| Seen partners | Pair trained together. Both agents are frozen for evaluation. |
| Held-out partners | Both agents trained in the population, but the pair was withheld from training and selection. |
| Newly introduced agents | Add a sender or receiver after population training. Freeze the incumbents, report the newcomer's onboarding data and evaluate with partners withheld from onboarding. |
| Independent zero-shot | Freeze agents from independent training runs and swap with no calibration, shared learned parameters or cross-run alignment. Document any common architecture, data, objective or fixed encoding. |
| Calibrated transfer | Keep agents frozen and vary the paired calibration budget for receiver-side adapters. Report any additional labeled examples used for selection. |

Compatibility within a jointly trained population measures generalization of a
shared training convention. Assess spontaneous interoperability using the
independent zero-shot condition and scope the result to the tested settings.

Compare against independently trained pairs, fixed symbolic encodings, random
projections, and Genesis-004 orthogonal, linear and nonlinear alignment.
Keep matched-partner, no-message and untrained sender–receiver references.
Report exact-scene and per-attribute accuracy across dataset and model seeds.
Compare accuracy at matched bit budgets and report payload bits per message by
width and precision, with framing overhead identified separately. Plot
calibration curves from zero paired examples and account separately for any
validation labels and calibration traffic. Preserve the existing experiment
reports, raw results and controls.

## Genesis-006 — Collaborative Intelligence

Start with distributed observations and complementary private information.
Build paired examples with the same local view and different correct joint
answers to verify that no single agent can solve the complete task alone.
Train agents to exchange learned non-linguistic messages and score the shared
answer. Develop the task progressively:

1. Split observations across agents and require complementary information
   for a correct joint answer. Start with one fixed-length message.
2. Enable bidirectional communication, then allow multiple rounds.
3. Learn when to send and when to stop. Add variable message lengths.
4. Impose communication budgets and measure joint success against total bits,
   rounds and exchanges per episode.

Evaluate no-message, shuffled-message, random-message, centralized oracle
and symbolic communication baselines. Match bit budgets for the channel
comparisons, and match the learned length and timing distributions for shuffled
and random controls where applicable. Include the cost of length or timing
signals that can convey information. Give the centralized oracle access to all
observations and report it separately from budgeted agents.

## Modular Python framework

- Latent encoders and decoders with model-specific adapters that expose
  intermediate reasoning states for exchange.
- Continuous and discrete messages with serialization, protocol versioning
  and explicit payload accounting.
- Multi-agent communication networks with routing, multiple rounds and
  communication budgets.
- Heterogeneous model interoperability evaluated across explicit adapter,
  calibration and zero-shot conditions.

Latent representations can be learned directly from task objectives and need
no correspondence to human words or predefined linguistic concepts. Use
Cortex probes, patching and ablation to decide which intermediate states
merit encoder and decoder experiments. Keep claims about language emergence,
compression and universal interoperability contingent on experimental evidence.
