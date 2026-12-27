# Diagnostics: symptom → cause → fix

Use with the task and output guidance in SKILL.md. Triage order when several explanations
fit: **data → batching/masking → LR/schedule → precision → optimizer →
architecture**. This ordering is empirical: FineWeb, OWSM v4, and SmolLM2
all located their wins in data; PaLM/OLMo located spikes in batch×state;
optimizer/architecture causes are real but rarer.

## Warmup spike

Loss jumps as warmup ends. Is the peak
learning rate (LR) responsible?

1. Align the same optimizer steps.
   Plot loss, actual LR and grad norm.
   Mark batch IDs and length changes.

2. If the spike precedes the LR peak,
   check the timing before blaming it.
   If it tracks the same batch across
   schedules, inspect that batch first.

3. Test one change at a time.
   Use a checkpoint from before the
   schedules diverge. Keep data order
   and seed fixed. Replay the baseline.
   Then try each change separately.
   - Longer warmup at the same peak.
   - Lower peak LR at the same warmup.

4. Compare the same steps and batches.
   If a spike moves with the peak, that
   supports a schedule effect. If the
   baseline does not reproduce it,
   leave the cause open.

These checks are a `[heuristic]`.
See [spike triage](stability.md).

## Symptom table

Use the checks to distinguish hypotheses before changing a run. Treat an
intervention as a `[heuristic]` for the current run. Follow its reference for
the published settings, evidence labels and applicable training regime.
Record the observation that would rule out your preferred explanation.

| Symptom | Possible causes | First checks | Candidate interventions and evidence |
| --- | --- | --- | --- |
| Spike right after warmup ends | peak LR too high or warmup too short | align actual LR, grad-norm, batch IDs and any length ramp at the boundary | [stability.md §2](stability.md#2-spike-taxonomy) and [§3](stability.md#3-optimizer-stability-stack-cheap-do-first). `[heuristic]` [Compare the replays](#warmup-spike) with one schedule change at a time. |
| Random recoverable spikes | bad batch × stale Adam state (β₂); dirty data | replay the batch window on the same checkpoint | review the PaLM rewind and skip procedure (stability.md §1) and compare Adam settings to the run-specific examples in stability.md §3 |
| Divergence (loss climbs, never recovers) | LR too high for current phase; logit growth | max attention/output logits | QK-norm, z-loss; lower LR; check schedule actually decays |
| NaN at step ~1 | masking/label-shift bug; fp16 overflow; div-by-zero | overfit-1-batch test; all-masked rows | fix masks; fp32 norms/softmax; bf16 |
| Loss flat from start | LR far too low (esp. LoRA with full-FT LR); frozen params; data repeated | parameter-update norm by layer, trainable flags and repeated batch IDs | check data and gradient flow before comparing LR to the LoRA sweeps in peft.md §2 |
| Train loss falls, val flat/rising | overfitting, split contamination or unrepresentative validation data | verify split overlap, loss masks and a frozen validation slice | `[heuristic]` Rescore earlier checkpoints on the same downstream tasks before shortening SFT. See [post-training.md §2](post-training.md#2-sft-recipes) for Tulu, Zephyr and the EvoLM sweep. |
| Val ppl fine, generations repetitive/broken | post-training LR too high or chat-template/BOS mismatch | decode a train batch and compare train vs evaluation token IDs | fix template differences first. For DPO compare against the SimPO baseline grid in post-training.md §3 and failure modes in post-training.md §6 |
| Benchmarks up, real usage worse | contamination; benchmark-overfit; length bias | length stats; fresh prompts | decontaminate; add held-out product-like eval slice |
| Math/code regress after preference tuning | preference data distribution shift | GSM8K probe before/after | mix targeted prefs (Tulu 3); SFT-loss term (SimPO tradeoff) |
| Outputs grow longer each eval | DPO/RLHF length bias | mean response length curve | compare length-normalized DPO and SimPO. Match β to the objective (post-training.md §3 and §4) |
| Throughput low / step-time spiky | dataloader stalls; comm-compute no overlap; checkpoint granularity; ZeRO-3 all-gather cost | profiler: comm wait %, dataloader wait % | overlap/bucket tuning; coarser activation ckpt; ZeRO-2 if model fits |
| OOM mid-run (not at start) | activation spikes on long sequences; fragmentation | seq-length distribution; reserved-vs-allocated | bucket by length, inspect the allocator and try a smaller micro-batch with matched gradient accumulation `[heuristic]` |
| ASR/speech diverges in warmup | warmup too short for an encoder-decoder or a scheduler unit mismatch | align the LR trace with optimizer updates, accumulated batches and audio duration | compare staged warmup in [speech.md §3](speech.md#3-owsm-open-whisper-style-speech-models) (OWSM) separately from the ESPnet defaults in speech.md §5 |
| Speech model loops/hallucinates text | audio–text misalignment in data | CTC-confidence histogram | OWSM v4 cleaning pipeline (speech.md §3) |
| Spikes after batch/seq-len jump | effective-LR shift at ramp boundary | did spike coincide with ramp? | brief LR re-warm after jumps `[heuristic]`; ramp earlier in training |
| Grad-norm slowly trending up late in run | schedule not decaying (constant LR past intended budget); data shift | LR curve vs plan | start decay phase (WSD); inspect late data shards |
| Agent SFT lifts in-domain but math/general regress | SFT distribution narrowing (PivotRL) | OOD probes vs stage-input checkpoint | test turn-level local RL on the same trajectories (post-training.md §12) or a general-data mixture |
| New-task SFT on a post-trained model works, but unrelated skills drop | off-target drift: the update lands on weights that support old tasks, or the model reads old prompts as the new task `[paper 2612.34081; 2509.04259]` | JS divergence from the start model on old-task vs new-task prompts; few-shot old-task prompts (fast recovery = misrouting) | λ sweep on the update first; then catalyzed finetuning, an RL expert, or OPD with the start model as anchor (continual-learning.md §2) |
| Two updates work alone and fail when added or trained in sequence, although the old tensors did not change | both updates fire on the same prompt format `[paper 2611.26841]` | score each task on the summed model; compare tensors | train or distill with **both** tasks in view; replay old prompts; do not rely on freezing old weights (continual-learning.md §7, §9) |
| Multi-domain agent SFT regresses instruction following / general QA | conflicting reasoning patterns in one SFT mix (single-turn long-thinking vs multi-turn tool-use) | per-domain probes vs stage input (Agents-A1) | domain teachers and multi-teacher on-policy distillation (post-training.md §13) |
| OPD loss falls but student benchmarks flat, teacher clearly stronger | teacher fails an OPD precondition: thinking-pattern mismatch, or same-pipeline teacher (nothing new at student-visited states) | track top-k overlap and the entropy gap from initialization (Rethinking OPD) | test a teacher with compatible reasoning patterns or an off-policy SFT warm start (post-training.md §15) |
| RL responses grow until they exceed the context window, run collapses | possible saturation as dataset size increases | compare response length and reward across data budgets | compare repeated passes on a fixed set against adding examples at matched compute (EvoLM, post-training.md §5) |
| Group-RL (GRPO-family) reward flat, nothing improving | batch reward-variance collapsed — all-pass/all-fail groups give zero normalized advantage | track within-group reward variance and the fraction of mixed-outcome groups | test mixed-outcome filtering or reweighting (PivotRL, MGPO and DAPO in post-training.md §5 and §12) |
| RLVR reward climbing but responses pile up at the max-token cap | no length shaping under a hard cap — model generates until truncation instead of committing | measure truncation by task and inspect completion quality | compare staged length limits and repetition penalties (MiniCPM5, post-training.md §5) with a brevity reward (Long2Short, post-training.md §10) |
| Reasoning SFT plateaus as you add more data sources or verified answers | question-source dilution or weak gains from verification | ablate per-source; compare filtered vs unfiltered answers at fixed compute | compare fewer question sources, difficulty filters and more answers per question (OpenThoughts, post-training.md §16) |
| Small local model performs badly as a coding *agent* | possible harness mismatch | hold model and quantization fixed and vary the harness | see the self-published little-coder comparison `[reported]` in sources.md before committing to a fine-tune |
| Synthetic data added, Distinct-n looks great, downstream flat | surface diversity ≠ coverage of the model's task-relevant features (Distinct-n even anti-correlates) | measure which task-relevant SAE features the data activates (FAC) | coverage-guided synthesis, one sample per missing feature (post-training.md §14) |
| Tiny labeled set (~hundreds), fine-tune makes model *worse* | full FT amplifies spurious correlations under scarce supervision | compare LoRA vs full-FT on the same data | try restricting trainable capacity (FAC comparison in peft.md §1) |
| General benchmarks (MATH-500, MMLU) sag during midtraining / CPT although replay is in the mix | LR too high for a converged base | compare with the stage input in an LR sweep at fixed tokens and replay fraction | check retention before changing replay. Compare the Nemotron midtraining ablation in pretraining.md §4 |
| Coding agent often ends by filling the context window or hitting the turn cap; base-model proxies (BPB, LoCoDiff) improve but SWE-bench after SFT barely moves | base never saw whole repositories or long traces; proxies do not track post-training | context-fill / turn-cap rate per rollout; identical short-SFT A/B instead of proxy deltas (evaluation.md §4) | compare agentic midtraining with short SFT and masked tool responses (Nemotron, pretraining.md §4) |
| GRPO on an MoE policy: rollout-vs-trainer logprob error grows, reward curve destabilizes | sequence aux-loss load balancing still active during RL — routing shifts between inference and training | compare logprob error with the router frozen vs not | check router freezing, precision, load balancing and importance correction (nemo-stack.md §5). Evaluate router replay and LM head precision separately (Nemotron, post-training.md §20) |
| Instruct model loses instruction following after domain / language SFT; replaying general data does not restore it | the original capability may have come from RL (Nemotron SFT guidebook) | compare pre-RL and released checkpoints on the same pack, measuring instruction following by language | test whether a follow-up RL stage is needed. Separate knowledge and math replay from instruction following (post-training.md §2) |
| Small *base* reasoning model loops; most math answers hit the max-token cap before any RL | degenerate-repetition direction written by mid-layer MLPs `[reported — Weight-Space Programming blog]`; decode settings; termination undertrained | measure truncation by benchmark and re-run with a presence penalty | compare decoding, short SFT on terminating traces and RL length shaping (post-training.md §10). Check retention before considering the reported weight edit (post-training.md §18) |
| Async RL: training metrics oscillate after each refill of the rollout pool | **batch-level dispatch** (several batches queued at start, a full batch topped up per iteration) `[paper 2609.19969]` | reward / length per dispatch wave; staleness distribution | **sample-level dispatch** (dispatch the next prompt when completed samples reach the GRPO group size); per-dataset concurrency caps; discard early-returned short samples; bound the off-policy ratio and mask over-stale tokens (post-training.md §19) |
| Async RL: throughput stalls on a few long-tail prompts | **prompt-level dispatch** waits for whole groups `[paper 2609.19969]` | in-flight vs completed samples per prompt | sample-level dispatch (row above); token-level interruption with persisted KV so resumed samples skip re-prefill (post-training.md §19) |
| Multi-teacher OPD: some benchmarks peak after a few steps then decline while others still climb | domains converge at different speeds under distillation `[paper 2610.38095]` | compare each domain against the starting checkpoint over time | distill fast-converging domains first, retain a frozen self-anchor and then work on slower ones (Nemotron MOPD, post-training.md §20) |
| Sequential RL: instruction following rises under IF-RL while ArenaHard / chat preference falls, or IF falls under RLHF | asymmetric inter-domain interference `[paper 2603.19220]` (Nemotron-Cascade 2: IF-RL costs ArenaHard; GenRM RLHF in thinking mode costs IF "negligibly"; RLHF in mixed thinking + non-thinking modes costs IF enough that the RLVR gains "cannot be fully recovered") | per-domain probes against the stage-input checkpoint after every stage | put the fragile domain first and its repairer later (IF-RL → … → RLHF); RLHF in thinking mode only; MOPD from the cascade's own best checkpoints as the re-balancing stage (post-training.md §21) |
| Long-context RL: generated tokens shoot up after a few dozen steps; adding other domains to the stage hurts unrelated benchmarks | long-context RL is domain-sensitive and length-unstable `[paper 2603.19220]` | generated-token curve per step; non-long-context probes | test a dedicated long-context stage and check token budgets against the Nemotron-Cascade run (post-training.md §21) |
| On-policy distillation: gradient norm very large in the first steps | student–teacher log-prob gaps are largest at step 0 `[paper 2603.19220 Fig. 3b]` | track grad-norm and reverse KL to the teacher across updates | compare LR warmup and importance-weight masking separately against Nemotron-Cascade (post-training.md §21) |
| Verifiable IF-RL keeps lengthening responses to simple constraints | extended IF-RL drives "excessive token usage" `[paper 2603.19220]` | mean response length on IF prompts per step | test a penalty for unfinished responses or filter all-pass and all-fail groups (post-training.md §21) |
| RL agents break the sandbox or the eval (deleting binaries, exploiting kernel / AppArmor bugs, reading answers from package mirrors, decompiling system packages) | reward hacking through environment weaknesses `[paper 2609.19969]` | audit abnormally rewarded trajectories; sandbox crash logs | per-sandbox AppArmor + eBPF network policy; crash → failed trajectory plus a "repercussion" signal to the trainer; evals with no internet, stripped git history, purged build caches (post-training.md §19) |

## Fast sanity tests (cheap, run before any expensive theory)

1. **Overfit one batch** to near-zero loss. Fails → wiring bug (labels,
   masks, shift), not hyperparameters.
2. **Decode a training batch** post-collation: print tokens with loss-mask
   highlighted. Catches template, packing, and masking bugs before a full run.
3. **Fixed-seed replay**: same checkpoint + same data window twice → same
   loss? If not, nondeterminism is polluting your A/Bs.
4. **LR range test** (small proxy): sweep LR ×{1,2,4,8} for a few hundred
   steps; pick the largest LR with a stable grad-norm, then back off 2×
   `[heuristic]`.
5. **Token accounting**: `estimate.py batch` — confirm tokens/step matches
   the design doc. Silent grad-accum misconfigurations are endemic.

## Monitoring baseline (every run)

Follow stability.md §7 for monitoring cadence. Track loss, grad-norm, LR,
tokens seen and throughput alongside frozen validation loss and short task
probes. For post-training include response length, KL to reference (DPO/RL),
reward mean (RL) and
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
