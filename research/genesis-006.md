# Genesis-006 — Collaborative Intelligence

## Distributed observations

Two, three, or five senders receive one private symbol each. The receiver
gets only eight FP32 coordinates from each sender. The benchmark uses
binary parity and ordered composition of affine permutations of three
entities. The permutations act on a common start entity. Exact enumeration
gives every single sender a Bayes-optimal ceiling of 50% on parity and
33⅓% on composition. A uniform, unseen permutation removes all information
about the outcome given any one sender's input.

| Agents | Parity truth table | Held-out composition | Fixed random projection on composition | Symbolic composition |
|---:|---:|---:|---:|---:|
| 2 | 100% | 33.33% | 0.00% | 100% |
| 3 | 100% | 27.78% | 20.83% | 100% |
| 5 | 100% | 33.02% | 46.68% | 100% |

Parity tests the same exhaustive domain used for fitting. Composition
holds out one third of all ordered inputs. Results for that small and
non-stratified holdout can vary considerably, especially for two agents
with 12 test tuples. The learned communication and decoder solve the
parity truth table, while held-out composition remains weak. The symbolic
control sends one or three bits per sender. The learned channel sends
256 bits per sender, with a total of 512, 768 or 1,280 bits.

## Distributed graphs and interaction

Five owners partition the edges of a directed two-lane chain with randomly
permuted entity IDs. Each stage either swaps the lanes or preserves
them. The parity of the switches determines which terminal is entailed.
Every owner lacks at least one independently randomized switch. This
gives a 50% Bayes ceiling for any single partition under the balanced
generator. BFS verifies reachability and the complementary relation for
the two possible terminals. The test families add diamond-shaped
distractors and longer chains with cyclic distractors. The signal path
still uses the same switch construction throughout.

Cortex-001's Transformer stayed near chance on unseen graphs. Here the
architecture explicitly propagates frontier activations along local
edges, then exchanges and merges the resulting vectors. The gains and
readout threshold are trainable. Node identities, the propagation rule
and the bandwidth are built in. Agent zero answers both terminal queries.
B uses all-to-all routing. C samples a different bidirectional ring each
round, withholding the 0–1 connection throughout training. Evaluation
uses sampled rings that either omit or require the held-out connection.
The heterogeneous condition mixes linear and MLP gates and gives each
agent its own parameters.

| Condition | Rounds | Unseen 5-hop | Longer 8-hop |
|---|---:|---:|---:|
| B, all-to-all | 5 | 100% | 53.13% |
| B, all-to-all | 8 | 100% | 100% |
| C, ring with seen connections | 1, 2 or 4 | 50% | 50% |
| C, ring with held-out connection | 1, 2 or 4 | 50% | 50% |
| C, ring with seen connections | 8 | 90.63% | 53.13% |
| C, ring with held-out connection | 8 | 96.88% | 50% |
| Centralized BFS | — | 100% | 100% |

The shared and heterogeneous C gates give the same accuracy in this
run. The fixed symbolic frontier also matches their scores. At eight
rounds, the learned C channel sends 102,400 payload bits per example
across 80 directed transmissions. The symbolic channel sends 3,200 bits.
No-message and dropout interventions return five-hop accuracy to 50% for
both C architectures. Shuffling messages yields 51.56% on seen
connections and 50% on the held-out connection. Random-message and
compressed fixed random projection results are in the raw record.
The longer-chain failures and the symbolic result show how much of
the behavior is determined by the propagation and routing budgets.

The JSON includes primary and joint terminal accuracy, trainable
parameter counts, intervention results, payload counts and amortized CPU
timing. The benchmark simulates communication in one tensor program.
Timing excludes transport and framing. For A the timing for intervened
messages measures the decoder after constructing the intervention.

## Reproduction

```bash
python -m lcp.genesis006 --epochs 1 --out outputs/genesis-006-smoke.json
python -m lcp.genesis006 --seed 601 --epochs 100
pytest -q tests/test_genesis006.py
```

This is a single-seed study on an Apple Silicon CPU. The graph data and
routing seeds appear in the raw record. [Metrics](../experiments/genesis-006/metrics.json)
