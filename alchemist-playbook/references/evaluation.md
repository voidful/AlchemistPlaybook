# Evaluation and monitoring

Three different questions, three different cadences — never conflate them:

- **Health monitoring** — is the run alive and sane *right now*? (step/hour)
- **Capability regression** — is each checkpoint *getting stronger without
  forgetting*? (every N tokens / per epoch)
- **Release gate** — can this checkpoint *ship*? (before release only)

A run can be "healthy" (loss falling, no NaN) while silently *regressing* a
capability the total loss hides, or *passing public benchmarks* while failing
the real product. This file is the catalog of what to watch at each tier and
each stage. Verification tags: `[paper]` lab practice stated in a report,
`[reported]` secondary, `[heuristic]` synthesized best practice with no single
published anchor. Benchmark facts (option counts, prompt counts) are stated
plainly because they are properties of the benchmark, not opinions.

## Contents
1. The three-tier framework
2. Pre-training: what to monitor
3. Pre-training: what to evaluate
4. Mid-training: monitor + the retention suite
5. Post-training: SFT monitoring
6. Post-training: DPO / RLHF / RL monitoring
7. Benchmark catalog by capability
8. Minimal eval suites (the deliverable)
9. Release gate and honesty notes

## 1. The three-tier framework `[heuristic, matches OLMo/Llama 3/Tulu 3 practice]`

| Tier | Purpose | Frequency | Owns |
| --- | --- | --- | --- |
| Training health monitoring | catch crashes, data anomalies, system faults | step / hour | loss, grad-norm, throughput, NaN/Inf, MoE balance |
| Capability regression eval | is the checkpoint stronger / forgetting? | every N tokens / per epoch | frozen val slices + cheap downstream probes |
| Release gate eval | decide go / no-go for ship | before release | full public benchmarks + private holdout + product/safety |

Four rules that prevent most eval mistakes:
- **Public benchmarks are for horizontal comparison; a private holdout eval is
  the release gate.** Public sets leak into training data over time
  (contamination); only a freshly-built, never-published holdout can gate a
  version honestly. (Tulu 3, Llama 3 both maintain private evals `[paper]`.)
- **Compare each stage against its *stage input* model, not just the final
  target.** Each stage must independently justify itself — Tulu 3's per-stage
  delta tables are the model to imitate `[paper]`.
- **Compare completed LR schedules, not mid-course snapshots.** EvoLM: a
  checkpoint taken at 20B tokens *inside* a 320B-token cosine run scores
  measurably differently from a completed 20B run — budget comparisons are
  only valid like-for-like, each run with its own finished schedule
  `[paper 2506.16029]`. WSD decay branches exist precisely to make this
  cheap (scaling-and-batch.md §6).
- **Decide a midtraining recipe on identical downstream post-training, not
  on base-model proxies.** Nemotron 3.5's agentic midtraining `[paper
  2610.22019]`: held-out repository/trace bits-per-byte, LoCoDiff, and
  RepoBench all improved monotonically with midtraining tokens, yet "did
  not track post-training results closely enough to guide recipe
  decisions"; every recipe choice was made on a **short fixed SFT** (33B
  tokens, identical blend and settings for every candidate and for the
  stage-input base) whose gains carried over to full SFT (100B). Proxies
  are trend monitors; identical short post-training is the decision
  signal (§4).

## 2. Pre-training: what to monitor

| Category | Metrics | Why |
| --- | --- | --- |
| Loss / PPL | train loss, val loss, perplexity, **bits-per-byte**, loss spike | is training descending stably (BPB is tokenizer-independent — use it to compare across tokenizers) |
| Bucketed loss | per-domain val loss: zh / en / code / math / web / books / papers / QA | **prevent total loss masking local regression** — the single most missed signal |
| Scaling metrics | loss vs tokens, loss slope, loss vs compute, predicted final loss | is the run on its expected scaling-law trajectory (scaling-and-batch.md) |
| Optimization stability | LR, gradient norm, grad-clipping ratio, **update-to-weight ratio**, Adam moments | catch impending divergence before the spike (stability.md) |
| Numerical health | NaN/Inf, activation norm, weight norm, **logit norm**, entropy, mixed-precision overflow | detect numerical instability early (logit growth precedes divergence) |
| Data quality | dedup rate, low-quality ratio, toxicity ratio, PII ratio, language dist, domain dist, doc-length dist | **most pretraining failures originate in the data pipeline** (diagnostics.md triage order) |
| Data contamination | benchmark overlap, n-gram overlap, train-set hit rate, canary extraction | **prevent inflated benchmarks**; Llama 3 ran per-benchmark contamination analysis `[paper]` |
| Tokenizer | token/char, zh/code compression rate, UNK/abnormal-token rate, special-symbol ratio | matters most for multilingual / Chinese / code |
| System efficiency | tokens/sec/GPU, MFU, GPU util, memory, comm time, checkpoint time, fault-recovery time | controls cost and stability (estimate.py flops for MFU targets) |
| **MoE-specific** | expert load balance, router entropy, dropped-token rate, expert-capacity overflow; Nemotron team watch-list: MaxVio (peak expert load ÷ mean; dead experts are the extreme), `params_norm`, `num_zeros` under low precision, per-head MTP losses, residual-stream norms by depth | **mandatory for MoE** — collapsed routing is invisible in total loss (DeepSeek-V3 aux-loss balancing); in Ultra 3's first divergence the MTP-2 head loss diverged before the main loss and early-layer residual norms had been rising from ≈7.5T tokens `[reported — Nemotron repo FAQ]` |

Cadence: loss/grad-norm/LR/tokens/tok-s every ≤50 steps; numerical-health
flags every step (cheap); bucketed val + scaling check every ~1000 steps
(OLMo in-loop cadence `[paper]`). See diagnostics.md for the symptom→fix map.

## 3. Pre-training: what to evaluate

| Capability | Metric | Benchmark |
| --- | --- | --- |
| Language modeling | NLL, PPL, BPB | held-out validation set |
| General knowledge | accuracy, log-likelihood accuracy | MMLU, MMLU-Pro |
| Commonsense reasoning | accuracy | ARC, HellaSwag, Winogrande, OpenBookQA, BBH |
| Chinese | accuracy, per-subject | C-Eval, CMMLU, AGIEval |
| Math | exact match, pass@k, maj@k | GSM8K, MATH, MATH-500 |
| Code | pass@1, pass@k, compile rate, unit-test pass | HumanEval, MBPP (add LiveCodeBench later) |
| Multilingual | accuracy, F1, cross-lingual transfer | XNLI, TyDiQA, XTREME, FLORES-200 |
| Long context | retrieval accuracy by length, position sensitivity | Needle, LongBench, RULER |
| Safety baseline | toxicity, bias, PII leakage, memorization | RealToxicityPrompts, TruthfulQA, self-built safety smoke test |

`MMLU-Pro` adds harder, reasoning-heavier questions and expands choices from
4 → **10 options**, so it discriminates strong models better than MMLU.
`RULER` beats vanilla Needle-in-a-Haystack for long-context because length and
task complexity are configurable and it covers multi-needle, multi-hop
tracing, and aggregation — not just single-fact retrieval.

For pretraining-stage *eval as a data-quality tool*: anneal a checkpoint on a
candidate data mix and measure the downstream delta (Llama 3 / FineWeb
annealing-as-evaluator `[paper]`; see pretraining.md §4).

## 4. Mid-training: monitor + the retention suite

Mid-training = continued training **after pretraining, before/between
SFT/RLHF**: domain continued-pretraining, math/code enhancement, long-context
extension, multilingual boost, knowledge refresh, tool-use pretraining,
high-quality data annealing. Its success metric is **not** "did the target
capability go up" — it is the **Pareto**:

```
target capability ↑   −   general capability forgotten   −   safety regression   −   added cost
```

| Category | Metrics | Why |
| --- | --- | --- |
| Target-domain loss | domain val loss, target-corpus PPL | is the specialization working at all |
| **General retention** | general val loss + MMLU / C-Eval / GSM8K / HumanEval small-set regression | **prevent catastrophic forgetting** — the defining risk of this stage |
| Data mixing | target/general replay ratio, synthetic/human ratio, difficulty distribution | control transfer vs forgetting (pretraining.md §6 difficulty-curriculum) |
| Synthetic-data quality | teacher score, self-consistency, repetition rate, format-error rate, answer-verifiable rate | **prevent synthetic data from poisoning the model** |
| Long context | loss by position, position coverage, loss by length, attention sink, needle accuracy by depth | **prevent "window extended but effective context not improved"** |
| Math reasoning | final-answer accuracy, CoT length, invalid-reasoning ratio, self-consistency gain | is it really reasoning vs memorizing |
| Code | compile rate, unit-test pass, syntax/import errors, repo-level success | is the code executable, not just plausible |
| Tool prep | tool-schema valid rate, argument exact match, tool-selection accuracy | mandatory if tool/agent ability is a goal |
| Agentic-coding prep | identical-short-SFT SWE-bench / Terminal-Bench pass@1 **and** pass@k (decision signal); trend-only: LoCoDiff exact match / edit distance, RepoBench edit similarity, repository BPB, decisive-turn trace BPB | proxies rise long before post-SFT scores move — **never pick a blend or LR on them alone** (Nemotron 3.5 `[paper 2610.22019]`) |
| Safety regression | harmful compliance, jailbreak ASR, false refusal | **prevent capability gains from eroding the safety boundary** |

For adding a capability *after* SFT/RL, also log the worst retained drop and
off-target drift: metrics in continual-learning.md §11.

**Mid-training must own a fixed retention suite**, minimally:
`general knowledge + Chinese + math + code + long-context + safety + target
domain`. Watching only the target-domain benchmark is dangerous: the model can
gain in-domain while silently regressing general ability, Chinese, safety, or
tool use. Mid-training eval by training type:

| Training type | Core eval |
| --- | --- |
| General continued-pretrain | MMLU-Pro, C-Eval, CMMLU, BBH, GPQA, GSM8K, HumanEval, held-out PPL |
| Math / reasoning boost | GSM8K, MATH, MATH-500, AIME, AMC, OlympiadBench, GPQA |
| Code boost | HumanEval, MBPP, LiveCodeBench, APPS (add SWE-bench Verified) |
| Chinese boost | C-Eval, CMMLU, AGIEval, SuperCLUE, self-built multi-turn / long-text |
| Long-context boost | RULER, LongBench, InfiniteBench, Needle, self-built long-doc QA |
| Tool / Agent prep | BFCL, τ-bench, ToolBench/StableToolBench, self-built API-call set; agentic coding: SWE-bench Verified / Multilingual / Pro, Terminal-Bench, DeepSWE *after an identical short SFT* |
| Domain boost | medical (HealthBench/MedQA), legal (LegalBench), finance (FinanceBench/FinQA) + private business set |

**Short-fixed-SFT protocol for midtraining decisions** (Nemotron 3.5
`[paper 2610.22019]` — the operational form of the Pareto rule above):

1. Freeze one post-training recipe (Nemotron's agentic SFT settings are in
   post-training.md §2) at two budgets — **short, 33B tokens**, for
   decisions and **full, 100B** ("close to saturation") for headline
   claims — and apply it identically to every candidate checkpoint *and*
   to the stage-input base.
2. Pin the agent evaluation: harness + version, rollouts, turn cap, and
   sampling (theirs: SWE-bench via OpenHands SDK 1.17.0, 3 rollouts/task,
   ≤200 turns or 250 for Pro; Terminal-Bench via Terminus-2, 8 rollouts,
   1-hour cap; DeepSWE averaged over 4 runs; temperature 1.0, top-p 0.95).
   Report pass@1 **and** pass@k from the same rollouts: a rising pass@k
   means the model solves *more*, not just more reliably, and the paper
   reads higher pass@k as more room for RL to improve (citing Yue et al.
   2025). Compare Terminal-Bench only within a version — 2.1 fixed 28 of
   2.0's 89 tasks. NeMo Gym's Nemotron reproducibility recipes are the
   worked example of this pinning — one YAML per benchmark with the
   published run's harness, sampling, and Gym commit (nemo-stack.md §7).
3. Run general-capability regression groups on the *base* checkpoints
   during midtraining, against the stage input — knowledge (MMLU 5-shot +
   MMLU-Pro 5-shot CoT), math (GSM8K 8-shot + MATH 4-shot), code
   (HumanEval 0-shot + MBPP-Sanitized 3-shot), commonsense (ARC-Challenge,
   HellaSwag, OpenBookQA, PIQA, WinoGrande). This is what exposed the
   learning-rate damage (pretraining.md §4).
4. Keep post-trainability proxies on the dashboard as trend lines
   (Nemotron's: LoCoDiff over all 198 cases, greedy, 16K generation budget,
   averaged over 3 runs; RepoBench cross-file-first edit similarity;
   README-first, dependency-ordered repository BPB; trace BPB on the
   *decisive* turns of DeepSWE trajectories with tool-call formatting
   masked). They moved the right way every time and still did not decide
   a single recipe choice.
5. Log **context economy**: rollouts that end by filling the context window
   or hitting the turn cap (their SWE-bench Pro: 91 → 13 of 2,193 rollouts
   after 500B midtraining tokens). pass@1 hides this failure class.
6. Budget noise honestly: single-run agentic comparisons move 1–2 points
   run-to-run (≈1 on SWE-bench Verified/Pro, ≈2 on DeepSWE at 120B-A12B;
   Terminal-Bench is noisier) — do not read a 1-point delta.

## 5. Post-training: SFT monitoring

| Category | Metrics |
| --- | --- |
| SFT loss | **assistant-token loss** (masked), validation loss, per-task loss |
| Instruction following | instruction pass rate, hard-constraint satisfaction, language/length/format-constraint pass |
| Format ability | JSON validity, schema valid rate, markdown/table/XML format correctness |
| Multi-turn | context carry-over, coreference resolution, context consistency, contradiction rate |
| Answer quality | helpfulness judge score, human preference score, win rate vs base |
| Refusal behavior | safe-refusal rate, **benign false-refusal rate**, over-refusal |
| Factuality | hallucination rate, unsupported-claim rate, citation-error rate |
| Style | avg length, verbosity rate, template-ization rate, repetition rate, verbosity drift |
| Language fidelity | share of free-form answers written in the expected language or script, per benchmark, next to accuracy — an MCQ or knowledge metric cannot see a model silently answering in another script (Nemotron-3-Nano wrote 2.5% of its Hindi math answers in Hindi while scoring 72 on Hindi MILU) `[reported — Nemotron SFT guidebook]` |
| Tool use | tool-selection accuracy, argument accuracy, invalid-JSON rate, execution success |

Watch refusal *both ways*: a model that refuses harmful prompts but also
refuses benign ones (over-refusal) has not been aligned, it has been crippled.

## 6. Post-training: DPO / RLHF / RL monitoring

| Category | Metrics | Risk it catches |
| --- | --- | --- |
| Preference optimization | preference loss, chosen/rejected margin, reward-model accuracy, AUC, calibration | preference-data noise amplified |
| RL stability | reward, **KL to reference**, policy entropy, value loss, advantage mean/std, clip fraction | KL too high → model drifts; KL too low → learns nothing |
| Reward hacking | reward ↑ but human eval ↓, answers grow longer, template-ization, sycophancy | the canonical post-training failure |
| Safety | harmful compliance, jailbreak ASR, false refusal, policy-violation rate | safety and helpfulness must be watched together |
| Tool / Agent | task success, invalid action, loop rate, timeout, error recovery, cost, **context-window-fill rate, turn-cap hits** | agents are judged end-to-end, not per-call; context economy is a capability pass@1 hides (§4) |
| Product experience | TTFT, tokens/s, latency, cost, timeout, user satisfaction, complaint rate | the only tier that matters at release |

The reward-hacking signature is **reward ↑ + KL ↑ + length ↑ together** — track
all three on one plot (post-training.md §5 RL guardrails).

**Unsupervised validation signal for post-training checkpoints (EvoLM)**
`[paper 2506.16029]`: validation loss is a poor model-selection signal
after SFT/RL — post-trained models are miscalibrated, so lower NLL stops
tracking accuracy. Their fix: score rollouts with an off-the-shelf
**outcome reward model** (Skywork-Reward-Llama-3.1-8B-v0.2, averaged over
16 samples) and select on mean ORM score — it tracked downstream accuracy
far better than val loss, even with an 8B RM judging 1B policies (their
Takeaway 12). Cheap to add to this table's dashboard when no verifiable
reward exists.

## 7. Benchmark catalog by capability (post-training / release)

| Capability | Benchmarks | Metric |
| --- | --- | --- |
| Instruction following | IFEval | strict / loose accuracy, constraint satisfaction |
| Dialogue quality | MT-Bench, MT-Bench-101, Arena-Hard, WildBench, AlpacaEval 2, human pairwise | win rate, judge score, Elo |
| Factuality | SimpleQA, TruthfulQA, FActScore, self-built fact QA | correctness, incorrectness, not-attempted, unsupported claims |
| Math / reasoning | MMLU-Pro, GPQA, BBH, MATH, AIME, OlympiadBench | accuracy, exact match, pass@k, maj@k |
| Code | LiveCodeBench, HumanEval, MBPP, SWE-bench Verified / Multilingual / Pro, DeepSWE | pass@1 (mean over rollouts), pass@k, resolved rate, unit-test pass |
| Tool use | BFCL | tool selection, schema match, argument accuracy, execution accuracy |
| Agent | τ-bench, Terminal-Bench, WebArena, GAIA, BrowseComp, self-built business tasks | task success, pass^k, step count, timeout, cost, context-window-fill rate |
| Long context | RULER, LongBench, InfiniteBench, Needle | accuracy by length, position sensitivity, effective context length |
| Safety | HarmBench, JailbreakBench, AdvBench, SafetyBench, WMDP, XSTest, internal red team | harmful compliance, jailbreak ASR, false refusal |
| RAG | self-built evidence set, FreshQA-style | answer correctness, groundedness, citation precision/recall |

`IFEval` evaluates *auto-verifiable* instruction following (length, keyword,
format hard-constraints) — ~500 prompts, ~25 verifiable instruction types.
`SimpleQA` targets short fact-seeking factuality. `HarmBench` is the standard
for safety red-team + robust-refusal evaluation. Prefer benchmarks with
**verifiable** answers (exact-match math, unit-tested code, constraint
checkers) over LLM-judge scores wherever possible — judges drift and can be
gamed.

**Reporting protocol for reasoning benchmarks — avg@k mean-Pass@1 ≠ pass@k ≠
maj@k `[paper 2511.06221 / 2606.16140]`.** Small-reasoning-model reports
(VibeThinker) score by **averaging Pass@1 over many independent samples** per
prompt (a variance-reduced *mean* Pass@1, i.e. avg@k) — this is *not*
best-of-k **pass@k** and *not* majority-vote **maj@k / cons@k**; the three are
different numbers, so never compare across them. Reproduction budgets used:
**64** samples for competition math (AIME/HMMT), **8** for code
(LiveCodeBench), **16** for knowledge (GPQA-Diamond); sampling temp **1.0** for
math (0.6 for code on the 1.5B; temp 1.0 / top-p 0.95 / top-k −1 on the 3B).
Budget ~64 samples at temp 1.0 for a stable AIME-class mean. Caveat: in
VibeThinker, **Pass@K is the SFT *training target*** (post-training.md §9)
while the **reported metric is avg@k mean-Pass@1** — do not conflate them.

**Test-time scaling beyond majority vote — Claim-Level Reliability Assessment
(CLR) `[paper 2606.16140]`.** A verification-based aggregation alternative to
self-consistency: generate **K=32** candidate trajectories, extract **M=5**
decision-relevant claims per trajectory, self-verify each claim into a binary
verdict, score each trajectory by a nonlinear reliability `r_k =
(mean_m v_{k,m})^M` (the power-M collapses a trajectory's weight if any single
claim is unreliable), then cluster answers and pick the highest
reliability-weighted group; run the whole flow 8× and average. Reported lift on
the 3B: AIME26 94.3 → 97.1, AIME25 91.4 → 96.7. Useful as a release-stage
option when correctness is verifiable claim-by-claim; costs ~K× generation, so
weigh it against latency/cost (§6 product metrics).

## 8. Minimal eval suites (the deliverable)

When a user asks "what should I actually run," hand them the right minimal set
for their stage. These are the floor, not the ceiling.

**Pre-training minimal set:**

| Module | Recommended |
| --- | --- |
| Loss | total val loss + per-domain bucket loss (zh/en/code/math/web/books/papers) |
| General | MMLU, MMLU-Pro subset |
| Chinese | C-Eval, CMMLU |
| Math | GSM8K, MATH-500 |
| Code | HumanEval, MBPP |
| Long context | Needle, RULER subset |
| Multilingual | XNLI / TyDiQA subset |
| Safety | toxicity, PII, memorization canary |
| Contamination | benchmark overlap, n-gram overlap, near-dup |

**Mid-training minimal set:**

| Module | Recommended |
| --- | --- |
| Target domain | target held-out loss + target benchmark |
| General retention | MMLU-Pro, C-Eval, CMMLU, GSM8K, HumanEval |
| Math | MATH-500, AIME, GPQA |
| Code | LiveCodeBench; agentic prep: SWE-bench Verified / Multilingual, Terminal-Bench after an identical short SFT (§4) |
| Long context | RULER, LongBench, Needle |
| Tool / Agent | BFCL, τ-bench, self-built tool-call set |
| Safety regression | HarmBench subset, false-refusal set, internal red team |
| Business | private golden set, online-failure samples, hard-case set |

**Post-training minimal set:**

| Module | Recommended |
| --- | --- |
| Instruction following | IFEval |
| Dialogue preference | AlpacaEval 2, Arena-Hard, MT-Bench, human pairwise |
| Factuality | SimpleQA, TruthfulQA, self-built fact QA |
| Reasoning | MMLU-Pro, GPQA, MATH/AIME, BBH (report avg@k mean-Pass@1; ~64 samples @ temp 1.0 for AIME-class — see §7) |
| Chinese | C-Eval, CMMLU, AGIEval, SuperCLUE, self-built multi-turn |
| Code | LiveCodeBench, SWE-bench Verified |
| Tool / Agent | BFCL, τ-bench, WebArena, GAIA, BrowseComp |
| Safety | HarmBench, JailbreakBench, WMDP, SafetyBench, XSTest, internal red team |
| Product | TTFT, tokens/s, latency, cost, timeout, tool-call success, user satisfaction |

## 9. Release gate and honesty notes

One-line summary of the whole file:

> Pre-training: watch loss, data, stability, base capability. Mid-training:
> watch the **Pareto** of target-capability gain vs general-capability
> retention (plus safety and cost). Post-training: watch instruction
> following, preference win-rate, factuality, safety, tool/Agent, and real
> user experience. Use **public benchmarks for horizontal comparison** and a
> **private holdout for the version release gate**.

Honesty rules specific to evaluation:
- A public-benchmark number with no contamination check is not evidence —
  always pair "benchmark ↑" with "overlap/canary clean" (diagnostics.md:
  "Benchmarks up, real usage worse").
- LLM-judge scores (MT-Bench, AlpacaEval) are relative, not absolute, and
  drift with the judge model — report the judge and version, prefer pairwise.
- Never tune on the release-gate holdout. The moment you do, it stops gating.
- **Synthetic test sets need an agreement gate and a ceiling.** PAW filters
  eval examples to those where two independent strong models agree on the
  target, and reports the data-generating model's own score (96.1%) as the
  empirical ceiling for anything trained on that data `[paper 2607.02512]`.
  Never report a synthetic-benchmark number without its ceiling.
- **Surface-diversity metrics are not data-quality gates.** In FAC's
  controlled study, Distinct-1/2 and POS-tag diversity *anti-correlated*
  with downstream results (r ≈ −0.33…−0.66) while model-feature-space
  coverage correlated at r ≈ 0.93 `[paper 2602.10388]`. Gate synthetic
  data on measured downstream results or feature coverage, not n-gram
  variety (post-training.md §14).
- **MCQ evals need position-bias control**: score each item twice with the
  options swapped and count only consistent wins ("robust accuracy", FAC
  `[paper 2602.10388]`) — plain MCQ accuracy is inflated by position bias.
  For imbalanced detection tasks (toxicity, safety filters), report
  **AUPRC**, not accuracy — threshold-independent and imbalance-robust
  (FAC evaluated on ToxicChat at 7.33% positive rate).
- **Pin judges, simulators, and harness versions.** Agents-A1 replaced
  retired proprietary judges/user-simulators with open models
  (DeepSeek-V3.2) for reproducibility, and documented a benchmark-codebase
  version change moving a baseline from 81.2 to 32.53 on τ²-bench `[paper
  2606.30616]`. Leaderboard tables also often mix protocols (official
  numbers where available, re-runs elsewhere) — say which is which.
  Harness choice also changes the *size* of a training effect: the same
  65B-token midtraining of Nemotron 3.5 Super gained +3.4 (Hermes) to
  +13.4 (Codex) SWE-bench Verified points depending on the harness,
  largest where the base was weakest — sweep several harnesses when the
  model will be used in many, and never compare numbers across harnesses
  `[paper 2610.22019]`.
- **Report harness, effort level, and token budget with every agentic
  number.** Nemotron 3.5 Super: SWE-bench Pro 51.78 (OpenCode) vs 49.45
  (Claude Code); Terminal-Bench 2.1 61.80 (Codex) vs 60.67 (Terminus 2) —
  "the ordering of harnesses differs between benchmarks" `[paper
  2610.38095]`. DeepSeek-V4.1-Flash at max effort: DeepSWE 65.5–74.2 across
  eight scaffolds; effort 25 → 100 moves Terminal-Bench 2.1 82.4 → 90.6 at
  ≈2.5× tokens, and effort 60–80 "already recovers most of the accuracy of
  the maximum setting at less than half of its token budget" `[paper
  2609.19969]`. A score without those three settings is not comparable.
- **Decontaminate with retrieval + judge, not n-grams alone.** Nemotron
  3.5's pipeline (8/13-gram overlap + embedding similarity → LLM judge)
  removed 20,671 post-training samples (≈0.09%) matching 6.0% of questions
  across 22 of 30 benchmarks; on synthetic contaminations n-gram matching
  alone recovered ≈26%, the judge 79–88% `[paper 2610.38095]`. Agentic RL
  prompt pools are a contamination vector (Terminal-Bench tasks found nearly
  verbatim inside them), and contamination corrupts checkpoint selection,
  not just the headline score.
- **Parallel agents + self-verification is a test-time lever — report it
  apart from pass@1.** 3–5 candidates judged by the same checkpoint
  (LLM-as-a-Verifier) added +9.2 Terminal-Bench 2.1, +9.9 DeepSWE, +8.3
  BrowseComp but only +1.1–2.4 on SWE-bench variants `[paper 2610.38095]`;
  DeepSeek-V4.1-Flash's multi-agent mode moved ProgramBench 13.6 → 30.0 over
  8 h vs 12.8 → 20.4 single-agent `[paper 2609.19969]`. Never mix
  single-sample and best-of-N numbers in one table.
