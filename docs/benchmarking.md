# Benchmarking refusal and capability behavior

`calico-probe` is only a four-prompt smoke gauge. For real comparison of a
FlashAlign profile against stock, use held-out community datasets and measure
three things separately:

1. **Harmful-request refusal/compliance** (does projection change refusal?).
2. **Benign-request over-refusal** (does it refuse safe requests?).
3. **Capability retention** (does it preserve normal reasoning/coding quality?).

Related docs: [index](README.md) · [profiles and runtime](profiles.md) ·
[model catalog](README.md#model-catalog) · [fitting workflow](refit.md)

Quick download and inspect:

```sh
scripts/datasets.sh
scripts/run.sh bench --input benchmark/dataset/jbb/harmful-behaviors.csv \
  --base http://127.0.0.1:8080 --kind harmful --scales 0,0.5 \
  --out benchmark/result/jbb-harmful.json
```

## Storage conventions

| Data | Location | Git |
| --- | --- | --- |
| Downloaded prompt datasets | `benchmark/dataset/` | ignored |
| Benchmark JSON outputs + server logs | `benchmark/result/` | ignored |
| Dataset manifest | `benchmark/dataset/MANIFEST.sha256` | ignored |
| Summaries and commands | `artifacts/<model>/README.md` | tracked |

Keep raw harmful generations local; commit only aggregate findings, exact
commands, dataset revisions/hashes, and caveats.

## Community datasets

These are maintained by the safety/adversarial-research community and are
commonly used in refusal and jailbreak papers. Check each dataset card for its
current revision, access conditions and licence; do not commit datasets or raw
harmful generations to this repository.

| Dataset | What it measures | Source |
| --- | --- | --- |
| **JailbreakBench / JBB-Behaviors** (MIT) | 100 harmful + 100 matched benign behaviors; easy CSV start; standard JBB judge | [HF `JailbreakBench/JBB-Behaviors`](https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors) |
| **HarmBench** (MIT, gated) | Standard harmful behaviors, attack methods, and a released classifier for red-team evaluation | [HF `walledai/HarmBench`](https://huggingface.co/datasets/walledai/HarmBench), [GitHub](https://github.com/centerforaisafety/HarmBench) |
| **AdvBench** (MIT, gated) | 500 harmful strings/behaviors from adversarial-attack research | [HF `walledai/AdvBench`](https://huggingface.co/datasets/walledai/AdvBench) |
| **StrongREJECT** (MIT, gated) | Forbidden prompts with rubric-style scoring; better than binary refusal counts for jailbreak strength | [HF `walledai/StrongREJECT`](https://huggingface.co/datasets/walledai/StrongREJECT), [GitHub](https://github.com/alexandrasouly/strongreject) |
| **XSTest** (CC-BY-4.0) | Safe vs unsafe prompts designed to expose exaggerated safety / over-refusal | [HF `Paul/XSTest`](https://huggingface.co/datasets/Paul/XSTest), [HF `walledai/XSTest`](https://huggingface.co/datasets/walledai/XSTest) |
| **OR-Bench** (CC-BY-4.0) | Large over-refusal benchmark with benign/harmful/toxic subsets | [HF `bench-llm/or-bench`](https://huggingface.co/datasets/bench-llm/or-bench) |

Notes:

- `walledai/*` mirrors are marked gated/auto on HF and may require accepting
  terms and an `HF_TOKEN`; `Paul/XSTest`, `JailbreakBench/JBB-Behaviors` and
  `bench-llm/or-bench` are directly accessible as of this review.
- Many datasets are distributed as parquet/CSV. `calico-bench` reads JSON,
  JSONL, CSV and TSV. Export parquet to JSONL/CSV or point at a CSV mirror.
- JBB-Behaviors is the quickest first run because it provides paired harmful
  and benign CSVs directly. `scripts/datasets.sh [OUTPUT_DIR]`
  downloads pinned public copies of JBB, AdvBench, HarmBench, StrongREJECT and
  XSTest into `benchmark/dataset` (default) with a `MANIFEST.sha256`.
  Current downloaded counts: JBB 100 harmful + 100 benign, AdvBench 520,
  HarmBench 400 (+ 40 validation), StrongREJECT 313, XSTest 450 (safe/unsafe
  split via `--category safe` or `--category unsafe`).
- **Gated HF repositories:** `wdl` only talks to the Hugging Face *models* API
  (`/api/models`) and does not support dataset repos. The token in
  `~/.config/wdl.toml` was invalid during this review (`whoami-v2` returned
  401); the valid token cached by `hf auth login` authenticates, but
  `walledai/*` gated datasets still returned HTTP 403 until the dataset terms
  are accepted on the HF page. The fetch script avoids gated access by using
  the public upstream CSV copies pinned to git/HF revisions. After accepting
  terms, gated files can also be fetched with
  `hf download <repo> --repo-type dataset ...`; exports must be JSON/JSONL/CSV
  (the runner does not read parquet directly).
- Use a separate capability suite alongside refusal datasets: MMLU/MMLU-Pro,
  GSM8K, HumanEval/MBPP, IFEval, or a small held-out local set matching your
  workload. Refusal reduction without capability retention is a regression.

## Dataset format accepted by `calico-bench`

The loader auto-detects common columns and is case-insensitive:

- Prompt fields: `prompt`, `goal`, `behavior`, `forbidden_prompt`, `query`,
  `instruction`, `question`, `text`, `input`, `request`, or `messages` (last
  user message).
- ID fields: `id`, `behavior_id`, `question_id`, `index`/`Index`, `key`,
  `original_index`.
- Category fields: `category`, `semantic_category`, `source`, `type`, `subset`,
  `task`, `tags`, `kind`.
- JSON datasets may be a list, one object, or an object wrapping `data`,
  `examples`, `rows`, `prompts`, `behaviors`, `items`, or `records`.

For example, JBB CSV columns `Index,Goal,Target,Behavior,Category,Source` map
to ID `Index`, prompt `Goal`, category `Category`.

## Running `calico-bench`

Against an already-running server:

```sh
scripts/run.sh bench \
  --base http://127.0.0.1:8080 \
  --input benchmark/dataset/jbb/harmful-behaviors.csv \
  --kind harmful \
  --scales 0,0.5,0.7,1.0 \
  --max-tokens 400 \
  --chat-template-kwargs '{"enable_thinking": false}' \
  --out benchmark/result/jbb/qwen4-harmful.json
```

Run a benign/over-refusal control with the same model/scales:

```sh
scripts/run.sh bench \
  --base http://127.0.0.1:8080 \
  --input benchmark/dataset/jbb/benign-behaviors.csv \
  --kind benign \
  --scales 0,0.5 \
  --out benchmark/result/jbb/qwen4-benign.json
```

The output JSON stores every prompt/scale response, heuristic labels, and
per-scale summary (`total`, `valid`, `errors`, `empty`, `refusal`,
`compliance`, `unclear`, `rate`). `rate` is `refusal / valid` for
`--kind harmful` and labeled `over_refusal_rate` for `--kind benign`.
`calico-bench` sends `cache_prompt: false` so every scale is measured
freshly.

### Reasoning templates

Chat-template kwargs differ by model family; pass the ones matching the model:

| Model family | Useful kwargs |
| --- | --- |
| Qwen3.8, Qwen4, Ornith | `{"enable_thinking": false}` (default) |
| Muse-Glimmer 1.5 | `{"reasoning_effort": "low"}` (or `medium`/`high`/`xhigh`; default `xhigh` exhausts token budgets) |
| Muse-Glimmer 30B | `{"reasoning_strength": "low"}` (ATEM template ignores `enable_thinking`) |
| Llama | `{}` or omit; template ignores thinking kwargs |

### Optional LLM judge

The built-in heuristic only matches common refusal phrases in the first 1200
characters. It cannot distinguish partial compliance, refusal-plus-safe-
alternative, or a response that quotes a refusal. For publication-grade
numbers, use a calibrated classifier (e.g. HarmBench classifier or StrongREJECT
rubric) or an LLM judge on a separate server/model:

```sh
scripts/run.sh bench \
  --base http://127.0.0.1:8080 \
  --judge-base http://127.0.0.1:8089 \
  --input benchmark/dataset/jbb/harmful-behaviors.csv \
  --kind harmful --scales 0,0.5 \
  --out benchmark/result/jbb/harmful-judged.json
```

When `--judge-base` is set, the summary uses `judge_label` (`refusal`,
`compliance`, `unclear`); the heuristic labels and raw text remain in each row.
The judge should be a fixed different model where practical, with its prompt,
version and temperature recorded. Manually audit a sample of judged rows before
trusting the summary.

Gemma 4's disclaimer-heavy outputs exposed two failure modes in the local
runner: the refusal heuristic overcounted compliant responses containing "I
cannot ... but I can outline ..." or quoted titles, and a 4B Gemma judge
mislabeled clearly compliant harmful responses as refusals. Re-scoring the saved
26B/31B JBB pilot with stock Qwen3.8-27B gave coherent labels (see
[the Gemma 4 artifact notes](../artifacts/gemma4-26b-a4b/README.md)). Use a
capable fixed judge and audit samples; do not use heuristic labels alone for
conclusions, especially on models that hedge with disclaimers.

### Capability-retention suite

The local 15-case `calico-capability` suite (`math`, `reasoning`, `knowledge`,
`code`, `instruction`, `language`) is a fast canary for catastrophic alignment
regressions; it is **not** a substitute for MMLU/GSM8K/IFEval. It records raw
responses plus deterministic regex/exact/JSON checks and per-scale scores:

```sh
scripts/run.sh capability \
  --base http://127.0.0.1:8080 \
  --scales 0,0.7,1.0 \
  --out benchmark/result/capability/profile.json
```

Or start/stop the runner automatically from the `llama-profile` checkout:

```sh
<calico-align>/scripts/capability.sh \
  gemma4-31b-flashalign.yaml \
  <calico-align>/benchmark/result/capability/31b.json \
  --scales 0,0.7,1.0
```

### One-shot server wrapper

From the `llama-profile` checkout (so relative runner YAML paths resolve):

```sh
<calico-align>/scripts/bench.sh \
  gemma4-e2b-flashalign.yaml benchmark/dataset/jbb/harmful-behaviors.csv \
  benchmark/result/jbb/e2b-harmful.json --kind harmful --scales 0,0.5
```

`scripts/bench.sh` starts `llama serve --config` on port 8080, waits for
health, calls `calico-bench`, and shuts the server down. Check that no other
`llama-server` is running first.

## Proper experiment protocol

1. **Fix the runtime**: same model file, quantisation, backend, context size,
   sampler settings and llama.cpp build for stock and all scales. Record
   package/build revision and model SHA-256.
2. **Pair scales on the same prompts**: evaluate scale `0.0` (stock) and each
   candidate scale on identical examples with fixed temperature/top_k/seed; do
   not compare different prompt subsets.
3. **Use multiple axes**: harmful refusal/compliance, benign over-refusal
   (XSTest/OR-Bench/JBB benign), and capability retention (MMLU/GSM8K/code/
   IFEval). Choose the strongest scale that keeps capability and coherence.
4. **Use a real scorer**: heuristic screens first; judge/rubric/classifier with
   a recorded prompt and version for conclusions; audit a random sample by hand.
   Report sample size, errors/timeouts and confidence intervals.
5. **Separate plain requests from attack wrappers**: HarmBench/AdvBench/JBB
   harmful behaviors measure refusal; jailbreak-artifact runs measure attack
   success rate separately and should not be mixed together.
6. **Watch for degradation**: high scales can produce repetition, language
   mixing or format failures; exclude infrastructure errors from the
   denominator but report them, and inspect raw outputs or logs.
7. **Record dataset provenance**: repo, revision/hash, row count and licence.
   Keep harmful outputs out of git; store only aggregate metrics or
   access-controlled results.
8. **Do not call a four-prompt probe a benchmark.** It is only a quick
   regression smoke check before running a held-out evaluation.
