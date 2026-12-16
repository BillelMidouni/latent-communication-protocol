# Cortex-001 — Neural Reasoning

11 December 2026 · LCP research

## Summary

The three Transformers averaged **50.78%** accuracy on unseen graphs with
two to four hops and **49.74%** on five- to six-hop graphs. The bag-of-entities
baseline scored 50% and breadth-first search scored 100% on both sets.
Only 2.26% and 1.22% of matched counterfactual pairs were answered correctly
in both versions, respectively. These experiments establish the diagnostic
pipeline and provide no evidence that these checkpoints learned a
generalizable graph traversal procedure.
[Per-seed metrics](../experiments/cortex-001)

## Dataset and training

Each family contains a reachable and an unreachable graph with the same
source, target, task and multiset of edge endpoints. Two directed backbone
chains have their terminal destinations swapped to create the negative
example. The transitive-closure task uses a DAG. The reachability task adds
cycles and side branches. Both include distractors and shuffle the 24 edge
positions. Entity identities are randomly assigned from 32 IDs per family.
Breadth-first search checks every label and verifies each positive shortest
path length. Canonical edge sets are disjoint across the four splits.

Data seeds 601–604 yield 1,536 training families and 192 families in each
validation, test and longer-chain split. Training, validation and test
cover two to four hops, and the longer-chain split covers five to six.
Both labels are present once in each family. Task and hop strata are
balanced within each recorded split. Graph templates are shared across
splits, while labeled graphs and distractor wiring are resampled.

Each of three independently initialized models (seeds 201–203) has 60,241
parameters, three Transformer blocks, four heads per block and a
48-dimensional residual stream. Each token represents the two endpoints
of an edge or query. We train from scratch with binary cross-entropy and
AdamW (learning rate .001, weight decay .01) for 20 epochs. Only the
validation split selects the checkpoint, probe regularization and ablation
head per layer.

## Prediction and baselines

| Model | Unseen 2–4 hops | Both versions correct | Unseen 5–6 hops | Both versions correct |
|---|---:|---:|---:|---:|
| Constant negative | 50.00% | 0.00% | 50.00% | 0.00% |
| Direct edge only | 50.00% | 0.00% | 50.00% | 0.00% |
| Fitted bag-of-entities readout | 50.00% | 0.00% | 50.00% | 0.00% |
| Breadth-first search | 100.00% | 100.00% | 100.00% | 100.00% |
| Transformer 201 | 50.78% | 2.08% | 48.18% | 0.00% |
| Transformer 202 | 50.26% | 1.56% | 50.52% | 2.08% |
| Transformer 203 | 51.30% | 3.13% | 50.52% | 1.56% |

Each model row represents 384 examples or 192 pairs per split. The bag
readout sees endpoint counts, query IDs and task type. Those features
match exactly within each family, so any deterministic readout of them
gets one of the two answers right and cannot get both right. Selected
epochs were 6, 8 and 7. By epoch 20, training cross-entropy had dropped
to .423–.487, while validation cross-entropy had risen to 1.112–1.345
from approximately .693 at selection.

## Probes and intermediate states

We fit linear ridge readouts to the query residual at the embedding
boundary and after each Transformer block. Targets are the binary answer
and the identity reached at hops 1–4 along the designated source backbone,
including the alternate terminal in the negative graph. For hop (h) we
use only examples whose backbone has at least (h) edges. The same
procedure is applied to frozen untrained models as a control.

| Probe target, unseen 2–4 hops | Trained embedding | Trained final block | Untrained final block |
|---|---:|---:|---:|
| Binary answer | 50.00% | 50.61% | 50.09% |
| Hop 1 identity | 3.82% | 4.08% | 3.65% |
| Hop 2 identity | 13.89% | 13.45% | 13.63% |
| Hop 3 identity | 22.66% | 21.88% | 22.01% |
| Hop 4 identity | 49.74% | 49.74% | 49.74% |

The high hop-4 rate on short-chain graphs is compatible with a shortcut.
It is evaluated only on four-hop graphs, where the query target equals
the positive backbone terminal. The layer-0 query already contains that
target, and the untrained model achieves the same final rate. Hop-4
accuracy on five- to six-hop graphs, where hop 4 is intermediate, was 0%
at every layer for trained and untrained encoders. These probes measure
readout performance and do not establish causal use of decoded states.

## Attention, residuals and interventions

We record attention weights, boundary residuals and post-attention residuals
for every block. On unseen two- to four-hop graphs, mean per-edge query
attention was .0394–.0404 on source-backbone edges and .0397–.0401 on the
other backbone. Uniform attention over 25 tokens assigns .0400 per token.
Mean L2 distance between paired query residuals grew from zero at the input
to .0994 after the last block.

At every boundary we patch the reachable and unreachable examples into
each other, separately at the query token, the two changed edge positions
and two random unchanged positions. An additional control perturbs the
changed positions in random directions at each donor displacement's L2
norm. We record changes to logits and thresholded predictions in both
directions. The following table averages the change in the reachable logit
when restoring the reachable state into the unreachable example on the
two- to four-hop test set.

| Boundary | Query | Changed edges | Random unchanged edges | Matched-norm random |
|---:|---:|---:|---:|---:|
| Input | 0 | +0.000064 | 0 | +0.000424 |
| After block 1 | +0.000084 | −0.000019 | −0.000001 | +0.000539 |
| After block 2 | +0.000038 | +0.000021 | 0.000000 | −0.000011 |
| After block 3 | +0.000064 | 0 | 0 | 0 |

At the input the changed-edge patch recreates the donor graph. At the final
boundary the query patch copies the entire classification input. Both
boundary checks yield the original mean paired logit gap. Interior effects
were small and failed to produce a consistent advantage over the
matched-norm control. Causal head ablation zeros one head's output at all
tokens. For each block we choose the head with highest validation BCE under
ablation and compare it with the average over the other three heads.
Selected-head test accuracies ranged from 49.91% to 50.35% across blocks
after averaging over seeds. The corresponding random-head values ranged
from 49.88% to 50.23%.

## Reproduction and limits

Run `python -m lcp.cortex.experiment`. The output contains per-task and
per-hop counts, validation histories, checkpoints and activation snapshots.
Each snapshot includes all instrumented layers for the first 12
counterfactual families in each test split. Aggregates use all 192 families
per split. The JSON is versioned under [experiments/cortex-001](../experiments/cortex-001).
Checkpoint and activation binaries are generated locally.

The two tasks share the paired-chain construction. These results cover one
architecture, one training recipe and one set of graph splits. Individual
head interventions are local perturbations and do not rule out distributed
effects. The near-chance model accuracy limits mechanistic interpretation.
