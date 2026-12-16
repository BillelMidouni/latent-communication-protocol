# Genesis-008 — Tensor invariance and native communication

**Spectral agreement cannot identify meaning.** Reversing the left entity
order preserved all three unfolding spectra and destroyed every exact
answer. A small paired fit worked on this compositional task. Tensor
structure helped one frozen language model pairing under integer
quantization and hurt independently trained synthetic agents.

## Evidence and scope

[003](genesis-003.md) found useful edits, yet its [controls](genesis-003-controls.md)
matched or beat them without training. [004](genesis-004.md) found weak
swaps and substantial recovery with anchors. [005](genesis-005.md) trained
a population convention and still trailed symbolic and random-feature
controls. [006](genesis-006.md) solved fitted parity but failed to reliably
generalize permutation composition. [007](genesis-007.md) transferred one
bit, tied pooling, random projection and text, and stayed at chance on
five harder exploratory tasks. Those linked results and matched baselines
remain in place. The experiments below change tasks and do not pool scores.

**Established mathematics.** [Strassen's spectrum](https://mathworld.wolfram.com/TensorAsymptoticSpectrum.html)
uses normalized monotones additive on direct sums and multiplicative on
tensor products. Under the asymptotic restriction framework the family
characterizes conversion under local linear maps on many copies.
[Universal points](https://researchprofiles.ku.dk/en/publications/universal-points-in-the-asymptotic-spectrum-of-tensors/)
constructs quantum functionals across complex tensors using moment
polytopes. [The Tensor as an Informational Resource](https://arxiv.org/abs/2311.02190)
organizes resource comparisons around allowed transformations.
[Communication complexity](https://www.wisdom.weizmann.ac.il/~robi/teaching/2024a-SublinearAlgorithms/lecture12.pdf)
instead specifies who knows each input and what crosses the channel.

**Recent preprint claims.** OpenAI's [Euclidean geometry](https://github.com/openai/math/blob/main/preprints/Euclidean-geometry-in-the-asymptotic-spectrum-of-tensors-November-24-2026/README.md)
reports spectral costs for shared indices given by normalized mean width
of a convex hull, recovering segment length for two sites.
[Arithmetic tensor geometry, December 11](https://github.com/openai/math/blob/main/preprints/Arithmetic-tensor-geometry-December-11-2026/README.md)
reports geometric lower bounds under simultaneous small Euclidean and
highly divisible arithmetic errors. Neither model supplies a bit bound
for an arbitrary nonlinear encoder. Singular spectra below are diagnostics,
distinct from Strassen spectral points.

## A. Can geometry predict a working swap?

For seeds 1–5 split the 64 six-bit entities into 32 training, 16
calibration and 16 test entities per run. Use ordered Cartesian squares.
A concept is an entity, with shared binary attributes across splits.
Agents reconstruct the two signed attribute vectors by full-batch Adam
for 120 steps at 0.02. The downstream answer is the six coordinatewise
equalities, scored jointly. The encoder sees both operands and receives
no equality labels. This probes preservation of inputs sufficient for
relations, with no claim of learning relational reasoning.

The reference uses a tanh layer of width 16 and linear readout. A deeper
agent uses 32 then 24 tanh units. Each network has its own seed.
Unaligned evaluation truncates or zero-pads into the frozen reference head.
The 16 × 16 × width test tensor gives three unfoldings. We record machine
rank, count above 1% of the leading singular value, full spectra and
base-two entropy of normalized squared values. Distance concatenates
unit-normalized zero-padded spectra and takes Euclidean norm.

| Change | Mean distance | Exact %, mean ± sample SD |
|---|---:|---:|
| Identity | 0 | 100 ± 0 |
| Orthogonal | <1e−14 | 1.25 ± 0.70 |
| Orthogonal then scaling 0.1–10 | 0.644 | 1.41 ± 1.78 |
| Reverse left labels | <1e−14 | 0 ± 0 |
| Independent deep | 0.095 | 2.03 ± 0.33 |
| Untrained | 0.246 | 1.48 ± 0.93 |
| Gaussian | 0.319 | 1.48 ± 0.97 |
| Signed symbols | 0.145 | 1.88 ± 1.22 |

Within-seed Pearson correlations across the seven changes were −0.13,
−0.28, 0.94, −0.38 and 0.37. These heterogeneous controls are dependent
and close to floor. The permutation counterexample is stronger than
this unstable descriptive association. See the [proof](genesis-008-appendix.md).

## B. How many correspondences?

Fresh deep-to-shallow pairs per seed, separate from A. No pair trains
a global adapter. Fit locally on nested random calibration prefixes,
then freeze for the 256 disjoint test pairs. The same two endpoints must
participate in local calibration and evaluation. This measures transfer
to new entities within a fresh pair, not reuse of a fitted map on new agents.

![Accuracy by budget](../experiments/genesis-008/alignment.svg)

Centered ridge rose from 3.83 ± 1.69% at four to 92.97 ± 8.51% at
16 and 100% at 32. Rectangular Procrustes reached 98.44 ± 2.71% at
16. At 128 regularized CCA with whitening and recoloring, Gaussian
kernel ridge and regression on anchor inner products also reached 100%.
A Tucker projection retaining three directions along each 4 × 4 output
axis reached only 31.09 ± 3.11%. The reshape has no privileged semantics.

At zero pairs supervised methods share the truncation fallback (1.41%).
Nearest sorted cosine profiles on independently ordered training clouds
gave 2.50 ± 1.43%. Adding true anchors weighted 64 times each in ridge
gave 98.83 ± 1.87% at 128. This baseline has extra unpaired data.

## C. What must travel?

[Model and derivations](genesis-008-appendix.md). Exhausting three-bit
inputs or three-element permutations gives the following exact results.

| Task | Real rank | Minimum fixed one-way bits |
|---|---:|---:|
| Parity | 2 | 1 |
| Equality | 8 | 3 |
| Index | 3 | 3 |
| Composition evaluated at zero | 3 | 2 |
| Layered reachability | 7 | 3 |

Every row code decoded perfectly. With six nodes, opposite ring endpoints,
two star leaves or directly connected peers, shortest-path forwarding
takes 3, 2 or 1 synchronous rounds and 24, 16 or 8 link bits respectively
for the serialized one-byte code. Costs are calculated for fixed routes,
without packet headers or congestion. Exhausting 64 public two-mask
fingerprints gives equality error 1/4 on every unequal pair and zero on
equal pairs, still one byte. Rank misses a bit on indexing after rounding
up its logarithm. No additional spectral lower bound emerged here.

## D. Codec comparisons

Use the B pair with an uncentered 128-anchor ridge bridge. All codecs
share the same weights and compute budget for training. A vector and its
dense reshape carry identical values. Each 4 × 4 block alternatively
sends two 2 × 4 factors from truncated SVD with square-root singular
weights split evenly. Reconstruction is fixed and adds computation.
FP32, FP16, signed INT8 and packed symmetric four-bit values use
512, 256, 128 and 64 payload bits respectively for 16 scalars.
Integer ranges are ±1 unless stated. Genesis-007 framing is round-tripped
per message and recorded separately.

Dense variants always reached 100%. Factors reached 95.00 ± 2.11% at
32, 16 and 8 bits and 94.61 ± 2.89% at four. Dense four-bit shuffling
gave 2.19 ± 0.94%, swapping adjacent right entities gave zero.
Lossless packed symbols (16 bits), hexadecimal text (24), spaced binary
text (184) and zlib on packed bytes (80) all reached 100% with explicit
parsers. These reference codecs have direct operand access and different
receiver costs. The native path generates no text.

### Frozen Qwen to SmolLM2 stress test

Reuse the 007 attention checkpoint and decoder, 256 scalars, no retraining.
Five batches of four paired file identifiers each vary only the archive
prefix and shuffle. The initial duplicate-prompt pilot is retained separately.
These are **one checkpoint and one retrieval template**, with no independent
training replication. Sender generation is trapped during evaluation.

| Accuracy on 40 examples | FP32 | FP16 | INT8 | Four bits |
|---|---:|---:|---:|---:|
| Vector and dense tensor | 100% | 100% | 50% | 50% |
| Factors | 100% | 100% | 100% | 100% |

Widening the dense range to ±16 post hoc left both integer scores at 50%.
Factor four-bit swaps scored zero and random shuffles 65 ± 13.69%.
Even that payload takes 1,024 bits versus the prior query-aware one-byte
text control. The hypothesis that factorization can stabilize quantized
prefixes needs independent adapter fits and stronger scale calibration.
These observations do not establish a universal latent language.

## Reproduction

From the repository root with NumPy 2.5.5 and PyTorch 2.15.0 for synthetic
runs, then Python 3.12 and the pinned 007 environment for language models.
Skip adapter training if the role exports already exist.

```sh
python -m lcp.genesis008
python3.12 -m venv outputs/env008
source outputs/env008/bin/activate
pip install -r experiments/genesis-007/requirements.txt
python -m lcp.genesis007 --receiver smollm --kind attention --slots 2 --width 128 --dtype float16 --epochs 6 --out outputs/genesis-007-smollm-revised
python -m lcp.genesis008_llm
python -m lcp.genesis008_summary
python -m pytest -q
```

[Raw outputs](../experiments/genesis-008/) list synthetic seeds in order.
Study records contain budget scores and codec triples of accuracy array,
payload bits and frame bits. Intervention indices 0/1/2 denote intact,
shuffled and swapped. Summary pairs give percent mean and sample SD.
LLM records include predictions, labels and permutation. Finite tables
include all outputs and fingerprint predictions.
