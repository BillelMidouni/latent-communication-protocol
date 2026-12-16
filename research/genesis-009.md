# Genesis-009 — When can agents negotiate meaning?

**A shared environment let independently trained agents negotiate a useful
map. Consistent errors in that environment fooled the validation gate.**
All five agent pairs accepted a systematically reversed grounding and
then got every entity wrong. They still answered every relational test
correctly. This is a constructive limit on what validation can establish.

[Genesis-008](genesis-008.md) found identical spectra under destructive
permutations, strong recovery with paired anchors, and an apparent
four-bit SVD advantage on one frozen checkpoint. We first tested finite
identification, active probes and independent quantization fits. The
first two motivated a grounded handshake. The replication gave no reason
to require tensor factors. The harder language-model tests provide no
evidence that these models learned the synthetic protocol.

All means use five independent fits or five independently seeded worlds,
with sample standard deviations across runs. Probes and codecs within a
run share endpoints for paired comparisons. Exhaustive results have no
sampling error. [Derivations](genesis-009-appendix.md) and
[raw artifacts](../experiments/genesis-009/) accompany the report.

## A. What has to be identified?

Given a symmetry group G, observed correspondences reduce the possible
conventions to a coset of the pointwise stabilizer. Exact identification
requires a trivial stabilizer. A task may tolerate every remaining
symmetry. We enumerated all 720 permutations of six objects and all 64
anchor subsets. Five correspondences identify an arbitrary permutation.
If both sides know an undirected cycle, its 12 automorphisms reduce to
one with two adjacent anchors, but two opposite anchors leave reflection.
A uniform six-object permutation needs at least ten fixed transcript bits
for exact identification. The cardinality bound does not guarantee that
the available probes can attain it.

For ten visibly permuted binary attributes four designed stimuli suffice.
Unknown linear maps on a d-dimensional space require a spanning set,
even with orthogonality. These are noiseless models. Our neural agents
learn nonlinear encodings of privately permuted inputs. We fit bridges
without access to the permutations and evaluate behavior separately.

## B. Active calibration

Each world partitions all ten-bit entities into 512 training, 256 candidate,
64 validation and 192 test stimuli. A local random attribute permutation
precedes each agent's autoencoder. The first encoder has width 14, the
other a 28-unit hidden layer and width 18. Both train on their local
reconstruction loss for 100 Adam updates. No paired targets or common
initial weights enter training. We score all ten signs jointly and a
previously unseen composition on 64 triples, defined in the appendix.

| Eight interactions | Exact entity % ± SD | Composition % |
|---|---:|---:|
| Random | 52.81 ± 15.09 | 22.19 |
| Farthest first | 59.48 ± 18.17 | 27.81 |
| Greedy volume | 73.85 ± 2.74 | 41.25 |
| D-optimal | 73.85 ± 2.74 | 41.25 |
| Bootstrap disagreement | 10.52 ± 5.65 | 1.56 |
| Gaussian expected information gain | 68.75 ± 11.29 | 37.50 |
| Farthest pair-product features | 70.73 ± 4.81 | 38.13 |

![Eight-anchor comparison](../experiments/genesis-009/selection.svg)

We used nested budgets 0, 1, 2, 4, 8, 16, 32, 64 and 128. Zero uses
zero-padding and reached 0.10%. At 16 random reached 99.90% and
D-optimal reached 100%. All reached 100% entity accuracy at 32.
Bootstrap disagreement was particularly poor with few anchors. Selection
is local on the requester's candidate cloud, using only previous replies.
A two-byte event request and 72-byte FP32 reply cost 74 bytes per anchor,
592 at eight. The fitted sender transmits 72 bytes per entity. There is
no remote feature scan. The shared catalogue and ordered channel are
external resources as specified below.

## F. Does the quantization result replicate?

We refit Genesis-007 Qwen2.5-0.5B → SmolLM2-135M attention and decoder
weights five times, with 304,192 trainable parameters, 128 training
examples, six epochs and first-best validation checkpoint selection.
Retrieval training repeats two prompts per split as in 007. Treat
the 40 counterbalanced Genesis-008 test contexts as one fixed benchmark.
Only seeds 901 and 904 exceeded chance on dense FP32. We retained all five.

| Representation | FP32 | FP16 | INT8 | Four bits | Four-bit MSE | Codec µs/message at four bits |
|---|---:|---:|---:|---:|---:|---:|
| Dense vector, fixed ±1 | 70% | 70% | 50% | 50% | 1010.74 | 21.8 |
| Dense reshape | 70% | 70% | 50% | 50% | 1010.74 | 21.9 |
| Block SVD, fixed ±1 | 70% | 70% | 60% | 60% | 1006.79 | 60.6 |
| Tucker, fixed ±1 | 70% | 70% | 53.5% | 53.5% | 1040.05 | 103.9 |
| Dense dynamic | — | — | 70% | 70% | 9.31 | 26.3 |
| Dense per-coordinate | — | — | 70% | 70% | 2.64 | 23.6 |
| Dense calibrated maximum | — | — | 70% | 70% | 11.53 | 23.7 |
| Dense fitted clipping | — | — | 70% | 70% | 8.29 | 23.1 |
| Dynamic SVD | — | — | 70% | 70% | 142.39 | 64.3 |
| Dynamic Tucker | — | — | 50% | 50% | 1066.33 | 109.5 |

![Five-fit comparison](../experiments/genesis-009/replication.svg)

Dynamic SVD tied dynamic dense on every fit. Both averaged 70 ± 27.39%,
48% shuffled and 30% swapped. The fixed SVD result was 60 ± 22.36%.
The 008 advantage over fixed clipping did not survive strong dense
controls. At four bits dynamic dense also had lower reconstruction error
and codec time. This small, unstable retrieval experiment cannot establish
a general ranking. Receiver time for dynamic dense averaged 7.67 ms per
example in batches of eight. These are CPU wall times, excluding sender
inference and transport, with fixed evaluation order and no isolation.

All representations use 256 scalars. Each 4 × 4 SVD block stores two
rank-two factors. Tucker uses a 4 × 8 × 8 reshape with ranks (4,6,6),
144 core and 112 factor entries. Its single scale mixes core and factor
ranges. Precision and kind are fixed per session. A two-byte FP16 scale
field, zero-filled when unused, gives equal serialized packets of
130, 258, 514 or 1,026 bytes from four bits through FP32. Static and
fitted scales cost two additional setup bytes, coordinate scales 512.
Fitted clipping minimizes reconstruction MSE over 81 thresholds on eight
separate training-template examples. It has no task supervision. We use
the 007 model runtime with a fixed packet layout in place of its JSON
envelope. All queries are identical so permuting predictions exactly
implements permuting messages for the deterministic receiver.

## C. Grounded handshake

Two simulated peers advertise version, width and availability of a common
catalogue. The initiator selects D-optimal events. Both exchange FP32
responses and fit directional ridge maps. At 8, 16, 32 and 64 anchors
each peer tests relative Frobenius error on 16 fresh events, votes to
accept at ≤0.35 and requests more evidence otherwise. The last rejection
terminates without a map. The threshold is an engineering choice for
these worlds. Only accepted links carry operational vectors.

| Environment | Accepted | Entity accuracy | Composition |
|---|---:|---:|---:|
| Shared | 5/5 | 100% | 100% |
| Absent | 0/5 | — | — |
| Scrambled correspondence | 0/5 | — | — |
| Consistently inverted during setup | 5/5 | 0% | 100% |

Normal links used 16 fit and 32 validation probes, 151 packets and
6,251 bytes. Operations took 72 or 56 bytes by direction. Reversing
message order scored zero. Missing grounding stopped at seven bytes,
scrambling exhausted 16,655. Inversion negated one peer's stimuli
throughout setup only. Validation tested consistency with the same
source of error. Independent trusted observations would be needed to
detect this failure in general.

**External grounding budget.** A public event service maps 320 handles
to simultaneous observations. The handle is the provided correspondence.
The simulator implements it with indexed tables. Each request pays two
bytes. Both sides know the candidate/validation partition, link order,
numeric format, action convention and protocol state machine. Catalogue
provisioning is outside the link totals. Explicitly distributing the
ordered ten-bit stimuli as uint16 would cost another 640 bytes per peer
once, plus any physical synchronization. No entity identifiers, local
permutation, answers or row indices accompany operational features.
The harness matches predictions to labels only for scoring. The protocol
cannot create a shared environment from ungrounded streams.

## D. Joining an existing population

For 2, 3, 5 and 10 calibrated agents we added a new SiLU encoder after
initial edge calibration. Existing encoders used tanh networks of widths
14, 18 and 22. The newcomer uses a previously unseen architecture. We
reused identical link fits across strategies. Distributed links preserve
the old ring and connect the newcomer to both ends of the chain. Transitive
links extend the chain by one. Routing uses shortest available paths with
no refitting after removing agent zero. Unreachable deliveries score zero.

| Ten incumbents | Join bytes | Mean operational link bits | Accuracy % | After removal % | Round-trip relative error |
|---|---:|---:|---:|---:|---:|
| Direct pairs | 61,742 | 506 | 99.98 | 99.98 | 0.089 |
| Reference star | 5,483 | 909 | 100 | 0 | 0.135 |
| Distributed | 10,966 | 1,594 | 99.83 | 99.36 | 0.173 |
| Transitive | 5,483 | 3,059 | 98.88 | 99.36 | 0.235 |

Accuracy averages both directions with every incumbent. Transitive
accuracy was 98.88 ± 0.60%. Removal changes the evaluated endpoint set.
Reference failure reflects disconnection. The cycle metric retraces
each path in reverse and cannot certify agreement around all graph cycles.

## E. Can pretrained agents transfer more than one bit?

We trained Qwen and Pythia-70M-deduped senders separately with SmolLM2
as receiver, freezing all base models and blocking sender generation.
Each family had five independent attention fits and five fixed Gaussian
projection controls with independently trained decoders. Each fit used
120 training rows, three epochs, batches of ten and 80 held-out rows.
The two-slot FP16 channel uses 512 bytes per query. Training is colocated
and supervised. Deploying a decoder separately requires 74,304 FP32
parameters (297,216 bytes) once if the base model is already installed.

Private evidence contains two bits. Receiver questions request one of two
attributes, one entity's value, a composed binary function, modular addition
with a local bit, or a flip–lookup–flip traversal. Each private context
faces both queries. Held-out file and entity names and the enclosing
template change. The primitive operations and internal grammar are shared.
These are small two-party tasks. No unseen vocabulary of operations was
tested. Each query is balanced by exhaustive private bits. During causal
swaps we change both bits except in addition, where changing one reverses
parity. Shuffles operate independently of labels.

| Mean across tasks | Per query % ± SD | Both queries correct % |
|---|---:|---:|
| Attention, either family | 50 ± 0 | 20 |
| Qwen random features | 50 ± 0.88 | 20.5 |
| Pythia random features | 50 ± 0 | 20 |
| Query only | 50 ± 0 | 20 |
| Full private text to SmolLM2 | 54 ± 2.24 | 25.5 |
| Packed symbols or zlib with explicit solver | 100 ± 0 | 100 |

Attention scored 50% on every task on average and remained at 50%
after counterfactual swaps. The text control reached 68.75% on attributes.
The explicit solver receives raw operands in one byte or nine zlib bytes
and knows the task grammar. It has different inductive bias and compute.
The pilot sampled only one query per record and inverted both bits even
for addition. Its raw output is preserved separately and excluded.

## Reproduction and data guide

Run at repository root on CPU with the pinned 007 environment. Model
revisions are pinned in the modules. Weights download on first use.

```sh
python3.12 -m venv outputs/env008
source outputs/env008/bin/activate
pip install -r experiments/genesis-007/requirements.txt
python -m lcp.genesis009
sh experiments/genesis-009/fit.sh
python -m lcp.genesis009_quant
python -m lcp.genesis009_network
python -m lcp.genesis009_tasks
python -m lcp.genesis009_tasks --pythia
python -m lcp.genesis009_summary
python -m pytest -q
```

Synthetic seeds 0–4 use separate streams for splits (1000+seed), private
permutations (2000+agent key), initialization (4000+key), selection
(6000+seed) and handshakes (90000+link offset). E uses separate streams
for data, swaps/shuffle, model initialization and minibatches. F uses
007 seeds 901–905, separate scale calibration identifiers and a common
test panel. The fixed training prompt duplicates limit effective diversity.

[Summary](../experiments/genesis-009/summary.json) pairs are mean and
sample SD in native units. Active arrays give entity and composition
scores, setup bytes and operational bytes, with selection order alongside.
Network rows contain four controls then populations. Each strategy stores
initial and incremental costs and rows of removed node, source, destination,
hops, accuracy, link bits and round-trip error. Quantization records give
40-item times in ns, per-item MSE, predictions against alternating 0/1
labels and intact/shuffle/swap scores. Task files include all test cases,
predictions, payload lengths, interventions and losses. Summary task pairs
report individual then joint accuracy. Timings vary with machine load.
