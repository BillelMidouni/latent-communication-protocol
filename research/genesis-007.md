# Genesis-007 — Real Neural Communication

Two frozen pretrained language models transferred a private binary fact
through continuous latent slots. Qwen-to-Qwen and Qwen-to-SmolLM2 each
answered all 32 held-out retrieval questions correctly. Replacing each
message with the message for its counterfactual partner flipped all
32 answers in each pairing. The receiver without a message scored
16/32 in both cases. The separate-process runs exercised the same
adapter checkpoints over an OS pipe.

## Method

The sender reads private context and exports a selected hidden layer
after a forward pass. It receives no task query on the latent path.
A compressor maps the hidden sequence to slots. A trainable decoder
projects those slots into the receiver's embedding space. The receiver
prepends the projected embeddings using `inputs_embeds`, reads its
own query and selects its final answer using the pretrained vocabulary
scores for the two allowed one-token answers. Both pretrained models
stay frozen. The training pass through the receiver uses autograd.
First-batch adapter gradient norms are recorded and the sender's
generation method is instrumented to fail if invoked during latent
training or evaluation.

The train, validation and test splits use independent seeds, case-file
templates and entity namespaces. A public query and its metadata are
identical for each matched binary pair. Its two contexts carry opposite
answers. This gives a 50% ceiling for any deterministic query-only
receiver on the balanced pairs. The relational split changes the
chain from one hop in training to two hops in validation and a
branched two-hop motif in test. These are small generated task
families. The retrieval task varies the enclosing template and
contains a directly stated bit.

The demonstration starts each model in a separately spawned process.
Each has its own pretrained checkpoint and adapter weights. The
receiver's process receives its local query and one binary frame.
The role-specific deployment files contain model and adapter metadata
and exclude split seeds, labels, contexts and predictions.
The frame encodes protocol version, representation and adapter
identifiers, shape, dtype, payload and a checksum. The checksum
covers metadata and payload. The channel checks expected identifiers,
shape and dtype and rejects malformed or oversized frames. Version
1 uses little-endian numeric bytes and a bounded JSON header.
The runtime includes in-process queues and inherited local pipes.
Adapter checkpoints use Safetensors.

## Retrieval and intervention results

| Condition | Accuracy | Counterfactual swap | Payload bits | Trainable parameters |
|---|---:|---:|---:|---:|
| Qwen → Qwen, last token, 4 × 64 FP32 | 32/32 | 0/32 | 8,192 | 287,872 |
| Qwen → Qwen, mean pool, 4 × 64 FP32 | 32/32 | 0/32 | 8,192 | 287,872 |
| Qwen → Qwen, MLP, 4 × 64 FP32 | 32/32 | 0/32 | 8,192 | 132,288 |
| Qwen → Qwen, fixed random projection, 4 × 64 FP32 | 32/32 | 0/32 | 8,192 | 58,240 |
| Qwen → SmolLM2, attention, 2 × 128 FP16 | 32/32 | 0/32 | 4,096 | 304,192 |
| Qwen → SmolLM2, layer −4, 1 × 256 int8 | 16/16 | 0/16 | 2,048 | 377,664 |
| Qwen → Qwen, generated text | 32/32 | — | 8 | — |

The fixed random projection trains only the receiver adapter. It and
the pooled baselines match learned compression on this retrieval
task. The text control shares the query with the sender. The sender
generates a digit and the receiver receives it as text. It matches
latent accuracy with one UTF-8 byte per example. Full-context
receivers also reached 32/32. The main latent results support
transfer of this private bit. The prompts remain linguistic, the
models were pretrained on text and the answer is textual. This
experiment establishes a text-free communication step.

Qwen-to-SmolLM2 exploratory runs on binding, counterfactual selection,
relational inference, XOR of two facts and long context reached
8/16 on each task. They used 64 training examples and four epochs.
Full-context results ranged from 8/16 to 16/16. The smoke tests also
include chance-level one-epoch runs. The first Qwen run is retained
with its original shuffle and free-form text baseline. Its
two-position roll preserved every label in the alternating dataset
order. Later main runs use a seeded derangement and a
query-conditioned text control. A derangement can preserve some
binary labels by chance, so the matched swap provides the direct
causal result.

## Cost and scope

The raw records include batched model-path timing, sender hidden
extraction, compressor and decoder timing, payload and framing counts,
and peak process RSS. The standalone records time cold model startup,
inference and the pipe exchange. Qwen-to-Qwen and Qwen-to-SmolLM2 FP16 model paths took 26.57 and
28.82 ms per example in the recorded CPU runs and peaked at 4.98 and
3.09 GiB RSS. The recorded LCP frame sizes in the demo include the checkpoint-bound representation identifier, and
exclude the OS pipe's own framing. RSS is process high-water memory.
It includes loaded weights and training state.

The final CPU runs include a single-model control with a matched
dense parameter-token budget. It receives the original context and
query. A zero prefix fills any shortfall to the latent path's
combined budget, rounded up to receiver token granularity. This
matches a compute proxy that excludes the attention interaction
term, adapter work, and transport. Earlier exploratory records
have a separate, approximate two-pass comparison. Text generation
uses batch size one. Timing differences between these runs and the
batched latent path do not establish a speed advantage.

The supported device flags are CPU, MPS and CUDA. The checked
machine was an Apple Silicon Mac17,12 with 24 GiB of unified memory.
The pinned environment ran CPU experiments and an int8 MPS smoke
test. CUDA was unavailable. The pinned Llama revision returned HTTP
401 for anonymous config access, so the cross-family test used
SmolLM2-135M-Instruct, an openly downloadable Llama-architecture model
trained as a separate model family from Qwen. Revisions and versions
are recorded in each run. [SmolLM2 model card](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct)

## Relation to prior work

Interlat already uses final hidden states for communication, learns
compression and reports transfer between heterogeneous models.
Genesis-007 tests an explicitly framed, measurable process boundary
and paired private-evidence interventions on a small synthetic task.
[Interlat](https://arxiv.org/abs/2511.09149)

LatentMAS rolls out latent states autoregressively and uses shared
latent working memory. Genesis-007 sends slots from a single sender
forward pass and injects them through a receiver-specific prefix
adapter. [LatentMAS](https://arxiv.org/abs/2511.20639)

LatentCommBench benchmarks private-evidence transfer and highlights
weak causal use and large payloads compared with text. The exact
counterfactual swaps establish message dependence on this binary
task, while the text control exposes the much larger latent
payload for the same accuracy. This is a feasibility study of a
specific runtime and model pairing. [LatentCommBench](https://arxiv.org/abs/2612.03355)

## Reproduction

From the repository root, install the pinned Python 3.12 environment.
The first model load downloads the pinned public checkpoints.

```bash
python3.12 -m venv outputs/venv-lcp007
source outputs/venv-lcp007/bin/activate
python -m pip install -r experiments/genesis-007/requirements.txt

python -m lcp.genesis007 --train 8 --eval 4 --epochs 1 --out outputs/genesis-007-smoke
python -m lcp.genesis007 --epochs 6 --text-baseline --out outputs/genesis-007-qwen
python -m examples.latent_llm_communication --bundle outputs/genesis-007-qwen --example 0
python -m examples.latent_llm_communication --bundle outputs/genesis-007-qwen --example 1

python -m lcp.genesis007 --receiver smollm --kind attention --dtype float16 \
    --slots 2 --width 128 --epochs 6 --out outputs/genesis-007-smollm
python -m examples.latent_llm_communication --bundle outputs/genesis-007-smollm --example 1
python -m pytest -q
```

Each output directory contains the run config, exact split seeds,
predictions, cost measurements and role-specific Safetensors adapters under `runtime/`. To repeat an
exploratory run use the flags in its `config` record. The largest
differences from the retrieval recipe were `--train 64 --eval 16
--epochs 4` for the additional task families and `--train 8 --eval 4
--epochs 1` for the MPS smoke test.
[Raw records and dependency lock](../experiments/genesis-007)
