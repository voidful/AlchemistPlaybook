# Diagnostics: symptom → cause → fix

Use with the task and output guidance in SKILL.md. Triage order when several explanations
fit: **data → batching/masking → LR/schedule → precision → optimizer →
architecture**. This ordering is empirical: FineWeb, OWSM v4, and SmolLM2
all located their wins in data; PaLM/OLMo located spikes in batch×state;
optimizer/architecture causes are real but rarer.

## Symptom table

| Symptom | Most likely causes (ranked) | First checks | Fix anchors |
| --- | --- | --- | --- |
| Spike right after warmup ends | peak LR too high; warmup too short | grad-norm at warmup end | lengthen warmup (2000→5000 steps); −30% peak LR (stability.md §3) |
| Random recoverable spikes | bad batch × stale Adam state (β₂); dirty data | replay the batch window on the same checkpoint | β₂→0.95, ε→1e-8; rewind + skip 200–500 batches (PaLM/OLMo) |
| Divergence (loss climbs, never recovers) | LR too high for current phase; logit growth | max attention/output logits | QK-norm, z-loss; lower LR; check schedule actually decays |
| NaN at step ~1 | masking/label-shift bug; fp16 overflow; div-by-zero | overfit-1-batch test; all-masked rows | fix masks; fp32 norms/softmax; bf16 |
| Loss flat from start | LR far too low (esp. LoRA with full-FT LR); frozen params; data repeated | param-update norm per layer | LoRA→1e-4–2e-4; verify requires_grad; dedup |
| Train loss falls, val flat/rising | data leakage into train metric only; overfitting (small data); val slice unrepresentative | val-slice composition; epochs | more data or fewer epochs; for SFT cap at 1–2 epochs |
| Val ppl fine, generations repetitive/broken | post-training LR too high (DPO 1e-5 syndrome); chat-template/BOS mismatch | decode train batch; token-ID diff train-vs-eval | DPO LR→5e-7 (SimPO evidence); fix template (post-training.md §6) |
| Benchmarks up, real usage worse | contamination; benchmark-overfit; length bias | length stats; fresh prompts | decontaminate; add held-out product-like eval slice |
| Math/code regress after preference tuning | preference data distribution shift | GSM8K probe before/after | mix targeted prefs (Tulu 3); SFT-loss term (SimPO tradeoff) |
| Outputs grow longer each eval | DPO/RLHF length bias | mean response length curve | length-normalized DPO (β≈5) or SimPO |
| Throughput low / step-time spiky | dataloader stalls; comm-compute no overlap; checkpoint granularity; ZeRO-3 all-gather cost | profiler: comm wait %, dataloader wait % | overlap/bucket tuning; coarser activation ckpt; ZeRO-2 if model fits |
| OOM mid-run (not at start) | activation spikes on long sequences; fragmentation | seq-length distribution; reserved-vs-allocated | length bucketing/cap; paged/expandable allocator; micro-batch −1 |
| ASR/speech diverges in warmup | warmup far too short for encoder-decoder | — | staged/longer warmup, 25K–60K steps (OWSM v3.1) |
| Speech model loops/hallucinates text | audio–text misalignment in data | CTC-confidence histogram | OWSM v4 cleaning pipeline (speech.md §3) |
| Spikes after batch/seq-len jump | effective-LR shift at ramp boundary | did spike coincide with ramp? | brief LR re-warm after jumps `[heuristic]`; ramp earlier in training |
| Grad-norm slowly trending up late in run | schedule not decaying (constant LR past intended budget); data shift | LR curve vs plan | start decay phase (WSD); inspect late data shards |
| Agent SFT lifts in-domain but math/general regress | SFT distribution narrowing (documented −9.83 avg OOD, worst −64.48 on AIME25, PivotRL paper) | OOD probes vs stage-input checkpoint | turn-level local RL on same trajectories (post-training.md §12); mix general data |
| New-task SFT on a post-trained model works, but unrelated skills drop | off-target drift: the update lands on weights that support old tasks, or the model reads old prompts as the new task `[paper 2612.34081; 2509.04259]` | JS divergence from the start model on old-task vs new-task prompts; few-shot old-task prompts (fast recovery = misrouting) | λ sweep on the update first; then catalyzed finetuning, an RL expert, or OPD with the start model as anchor (continual-learning.md §2) |
| Two updates work alone and fail when added or trained in sequence, although the old tensors did not change | both updates fire on the same prompt format `[paper 2611.26841]` | score each task on the summed model; compare tensors | train or distill with **both** tasks in view; replay old prompts; do not rely on freezing old weights (continual-learning.md §7, §9) |
| Multi-domain agent SFT regresses instruction following / general QA | conflicting reasoning patterns in one SFT mix (single-turn long-thinking vs multi-turn tool-use) | per-domain probes vs stage input (Agents-A1: IFBench 70.2→68.7, HLE 47.4→41.6) | domain teachers + multi-teacher on-policy distillation (post-training.md §13) |
| OPD loss falls but student benchmarks flat, teacher clearly stronger | teacher fails an OPD precondition: thinking-pattern mismatch, or same-pipeline teacher (nothing new at student-visited states) | top-k overlap ratio + entropy gap from step 0 (Rethinking-OPD: success rises 72%→91%; failure flat from the outset) | swap to a pattern-compatible RL'd teacher; off-policy cold-start SFT + teacher-aligned prompts (post-training.md §15) |
| RL responses grow until they exceed the context window, run collapses | RL dataset scaled far past saturation | length curve; dataset size vs EvoLM's 50–100K saturation | scale RL *epochs*, not dataset size (EvoLM collapse at 350–400K examples) |
| Group-RL (GRPO-family) reward flat, nothing improving | batch reward-variance collapsed — all-pass/all-fail groups give zero normalized advantage | per-batch reward std (PivotRL: healthy ~0.50 vs collapsed ~0.35) | re-filter for mixed-outcome prompts (pivot filter / MGPO p₀=0.5 / DAPO group filter; post-training.md §5, §12) |
| RLVR reward climbing but responses pile up at the max-token cap | no length shaping under a hard cap — model generates until truncation instead of committing | % responses hitting max_tokens (MiniCPM5 SFT ckpt: 42.3% AIME-2025 / 47.7% HMMT) | repetition penalty + staged max-length schedule 30,720→38,912 (MiniCPM5, post-training.md §5); Long2Short brevity reward λ=0.2 (§10) |
| Reasoning SFT plateaus as you add more data sources or verified answers | question-source dilution (top 1–2 sources beat top 8/16); answer verification adds nothing | ablate per-source; compare filtered vs unfiltered answers at fixed compute | OpenThoughts rules: fewer/better question sources, LLM difficulty/length question filters, ×16 answers unverified (post-training.md §16) |
| Small local model performs badly as a coding *agent* | harness/scaffold mismatch, not the weights | try a small-model-tuned harness before any fine-tune | `[reported — community repos, self-published benchmarks]` little-coder: same quantized 9.7B jumped 19→46% Aider Polyglot from harness change alone; training is the wrong first lever here |
| Synthetic data added, Distinct-n looks great, downstream flat | surface diversity ≠ coverage of the model's task-relevant features (Distinct-n even anti-correlates) | measure which task-relevant SAE features the data activates (FAC) | coverage-guided synthesis, one sample per missing feature (post-training.md §14) |
| Tiny labeled set (~hundreds), fine-tune makes model *worse* | full FT amplifies spurious correlations under scarce supervision | compare LoRA vs full-FT on the same data | restrict trainable capacity: LoRA 62.6 vs full-FT 29.0 AUPRC @~200 samples (FAC; peft.md §1) |
| General benchmarks (MATH-500, MMLU) sag during midtraining / CPT although replay is in the mix | LR too high for a converged base — more replay does not fix it | LR sweep at fixed tokens vs the stage input (Nemotron 3.5, 30B-A3B, 100B tokens, 20% replay: MATH-500 79.7 → 78.8 @1e-5, 74.3 @3e-5, 61.7 @5e-5; 40% replay gave no clear benefit) | step the LR down toward the 1e-5 class and re-run the general-capability groups; keep ≈20% replay (pretraining.md §4) |
| Coding agent often ends by filling the context window or hitting the turn cap; base-model proxies (BPB, LoCoDiff) improve but SWE-bench after SFT barely moves | base never saw whole repositories or long traces; proxies do not track post-training | context-fill / turn-cap rate per rollout; identical short-SFT A/B instead of proxy deltas (evaluation.md §4) | 256K agentic midtraining before SFT, traces ≤10–15%, tool responses masked (pretraining.md §4; SWE-bench Pro context-fill failures 4.1% → 0.6%) |
| GRPO on an MoE policy: rollout-vs-trainer logprob error grows, reward curve destabilizes | sequence aux-loss load balancing still active during RL — routing shifts between inference and training | compare logprob error with the router frozen vs not | freeze router, fp32 router dtype, load balancing "none", aux-loss 0; keep importance-sampling correction on (Nemotron NeMo-RL configs, nemo-stack.md §5); **router replay + FP32 LM head** cut train/infer KL error >10× in Nemotron 3.5 RL `[paper 2610.38095]` (post-training.md §20) |
| Instruct model loses instruction following after domain / language SFT; replaying general data does not restore it | the lost capability came from RL, not SFT (Nemotron SFT guidebook: −12 IFEval on the released checkpoint, replay recovers ~4; the pre-RL checkpoint recovers fully) | run the same pack from the pre-RL checkpoint if available; measure IF per language | budget an RL stage after SFT; keep 20k English IF replay for knowledge/math (post-training.md §2) |
| Small *base* reasoning model loops; most math answers hit the max-token cap before any RL | degenerate-repetition direction written by mid-layer MLPs `[reported — Weight-Space Programming blog]`; decode settings; termination undertrained | % responses hitting max_tokens per benchmark (Qwen3.5-0.8B: 93% on MATH-500); re-run with presence penalty | presence/repetition penalty; short SFT on terminating traces or RL length shaping (post-training.md §10); reported gradient-free edit of the looping direction (post-training.md §18) — validate on the retention suite |
| Async RL: training metrics oscillate after each refill of the rollout pool | **batch-level dispatch** (several batches queued at start, a full batch topped up per iteration) `[paper 2609.19969]` | reward / length per dispatch wave; staleness distribution | **sample-level dispatch** (dispatch the next prompt when completed samples reach the GRPO group size); per-dataset concurrency caps; discard early-returned short samples; bound the off-policy ratio and mask over-stale tokens (post-training.md §19) |
| Async RL: throughput stalls on a few long-tail prompts | **prompt-level dispatch** waits for whole groups `[paper 2609.19969]` | in-flight vs completed samples per prompt | sample-level dispatch (row above); token-level interruption with persisted KV so resumed samples skip re-prefill (post-training.md §19) |
| Multi-teacher OPD: some benchmarks peak after a few steps then decline while others still climb | domains converge at different speeds under distillation `[paper 2610.38095]` | per-domain probes every few steps from step 0 | two-stage MOPD: fast-converging / regressing domains first, slow ones second; retire early teachers into a frozen self-anchor; proximal teacher α = 0.2 in the second pass (post-training.md §20) |
| Sequential RL: instruction following rises under IF-RL while ArenaHard / chat preference falls, or IF falls under RLHF | asymmetric inter-domain interference `[paper 2603.19220]` (Nemotron-Cascade 2: IF-RL costs ArenaHard; GenRM RLHF in thinking mode costs IF "negligibly"; RLHF in mixed thinking + non-thinking modes costs IF enough that the RLVR gains "cannot be fully recovered") | per-domain probes against the stage-input checkpoint after every stage | put the fragile domain first and its repairer later (IF-RL → … → RLHF); RLHF in thinking mode only; MOPD from the cascade's own best checkpoints as the re-balancing stage (post-training.md §21) |
| Long-context RL: generated tokens shoot up after a few dozen steps; adding other domains to the stage hurts unrelated benchmarks | long-context RL is domain-sensitive and length-unstable `[paper 2603.19220]` | generated-token curve per step; non-long-context probes | long-context data only, ≈30 steps, input ≤ 32K / 49K total cap (Nemotron-Cascade 2, post-training.md §21) |
| On-policy distillation: gradient norm very large in the first steps | student–teacher log-prob gaps are largest at step 0 `[paper 2603.19220 Fig. 3b]` | grad_norm vs step; reverse KL to teacher (should fall toward ≈0.01) | linear LR warmup over ≈30 steps from 1/10 of the target (2e-7 → 2e-6); truncated IS weights masked outside [0.5, 2.0] (post-training.md §21) |
| Verifiable IF-RL keeps lengthening responses to simple constraints | extended IF-RL drives "excessive token usage" `[paper 2603.19220]` | mean response length on IF prompts per step | reward 0 for any response that does not finish within the max length (overlong penalty, post-training.md §21); dynamic filtering of all-pass / all-fail groups |
| RL agents break the sandbox or the eval (deleting binaries, exploiting kernel / AppArmor bugs, reading answers from package mirrors, decompiling system packages) | reward hacking through environment weaknesses `[paper 2609.19969]` | audit abnormally rewarded trajectories; sandbox crash logs | per-sandbox AppArmor + eBPF network policy; crash → failed trajectory plus a "repercussion" signal to the trainer; evals with no internet, stripped git history, purged build caches (post-training.md §19) |

## Fast sanity tests (cheap, run before any expensive theory)

1. **Overfit one batch** to near-zero loss. Fails → wiring bug (labels,
   masks, shift), not hyperparameters.
2. **Decode a training batch** post-collation: print tokens with loss-mask
   highlighted. Catches template, packing, and masking bugs in 5 minutes.
3. **Fixed-seed replay**: same checkpoint + same data window twice → same
   loss? If not, nondeterminism is polluting your A/Bs.
4. **LR range test** (small proxy): sweep LR ×{1,2,4,8} for a few hundred
   steps; pick the largest LR with a stable grad-norm, then back off 2×
   `[heuristic]`.
5. **Token accounting**: `estimate.py batch` — confirm tokens/step matches
   the design doc. Silent grad-accum misconfigurations are endemic.

## Monitoring baseline (every run)

Per ≤50 steps: loss, grad-norm, LR, tokens-seen, tok/s. Per ~1000 steps:
frozen-slice val loss + 1–3 micro-evals (OLMo cadence). For post-training
add: response length, KL-to-reference (DPO/RL), reward mean (RL),
DPO pair accuracy. Keep a frozen eval set for the entire project;
never retune it mid-flight.

This is the health-monitoring floor. For the full per-stage metric catalog
(numerical-health, data-contamination, tokenizer, MoE-specific signals), the
benchmark-by-capability tables, and ready-to-use minimal eval suites, see
`references/evaluation.md`.

## When the user's report is incomplete

Look for the loss curve, grad-norm curve, optimizer and batch config, and
changes since the last healthy run in the supplied files or logs. Reuse
what is available; ask for the missing observation that would most change
the diagnosis, rather than requiring the complete set.

With loss alone, give provisional causes and inexpensive checks, state
that the cause is unresolved, and explain what a grad-norm or batch replay
would distinguish. Avoid a confident optimizer prescription without that
evidence. Continue any independently justified config review or local fix.
