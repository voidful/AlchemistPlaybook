# Post-training recipes (SFT / preference / RL)

Verification tags: `[config]` official YAML or model card, `[paper]` technical
report, `[reported]` secondary source.

## Contents
1. Algorithm chooser
2. SFT recipes
3. DPO recipes and the β–loss-type coupling
4. SimPO / ORPO / KTO (reference-free family)
5. PPO / RLVR / GRPO
6. Failure modes specific to post-training
7. Evaluation discipline
8. Model merging as a post-training stage
9. The Spectrum-to-Signal Principle (SSP): SFT = diversity, RL = signal
10. Multi-domain RLVR, length control, and offline self-distillation
11. Asynchronous agentic RL and cross-stage distillation (GLM-5)
12. Turn-level local RL from SFT trajectories (PivotRL)
13. Multi-teacher on-policy distillation: unifying domain specialists (Agents-A1, MiniCPM5)
14. Synthetic-data curation by feature coverage (FAC / SAE)
15. When on-policy distillation works: preconditions, mechanism, recovery (Rethinking OPD)
16. Reasoning-SFT data curation: question quality, answer multiplicity, base-model fit (OpenThoughts / GRAPE)
17. Self-evolving hindsight-skill distillation for agentic RL (SEED)
18. Gradient-free weight editing by an LLM (Weight-Space Programming) `[reported]`
19. Data- and environment-scale post-training at a frontier MoE (DeepSeek-V4.1-Flash)
20. Production post-training: joint RLVR + RLHF, specialist teachers, two-stage MOPD, MTP boosting (Nemotron 3.5)
21. Cascade RL with multi-domain on-policy distillation: stage order, per-domain settings, the MOPD-vs-RL comparison (Nemotron-Cascade 2)

## 1. Algorithm chooser

| Situation | Use | Why |
| --- | --- | --- |
| Have instruction data, base model | SFT first, always | every open pipeline (Zephyr, Tulu 3, OLMo, SmolLM2) starts here |
| Have preference pairs + VRAM for 2 models | DPO | best-documented, most reproducible (Zephyr, Tulu 3) |
| Preference pairs, tight VRAM | SimPO or ORPO | no reference model |
| Want SFT+alignment in one stage | ORPO | adds odds-ratio penalty to SFT loss |
| Unpaired thumbs-up/down data | KTO | designed for unpaired signals (β default 0.1) |
| Verifiable answers (math, code, constraints) | RLVR (PPO or GRPO) | Tulu 3's final stage; DeepSeek-R1's engine |
| Iterative quality push with a reward model | PPO / iterative DPO | Llama-2-chat style (rejection sampling + PPO) |
| Several good checkpoints, or capabilities to combine | Model merging (§8) | LFM2 runs soup/TIES/DARE/DELLA in parallel, evals, picks; near-free gains |
| Training a sub-3B / on-device model | Distill first, then SFT→preference | distillation + curriculum beat optimizer tuning at small scale (pretraining.md §6) |
| Building a small **reasoning** model (math/code/STEM) | SSP: diversity-first SFT → signal-amplifying RL (§9–§10) | optimize SFT for Pass@K coverage and select the SFT checkpoint by Pass@K, then let MGPO/GRPO sharpen Pass@1 (VibeThinker) |
| Long-horizon **agent** tasks (SWE, terminal, search) with slow/uneven rollouts | Asynchronous decoupled RL (§11) | synchronous RL stalls on straggler trajectories; GLM-5's async stack + stability mechanisms is the published recipe |
| Sequential RL stages erode earlier capabilities | On-policy cross-stage distillation as the final stage (§11) | GLM-5 recovers SFT/Reasoning-RL/General-RL skills by distilling from each stage's checkpoint as teacher |
| Have agent SFT trajectories but cannot afford full-trajectory RL; or agent SFT is tanking OOD ability | Turn-level local RL on the same trajectories (PivotRL, §12) | matches E2E-RL accuracy at 4× fewer rollout turns and removes SFT's OOD regression (NVIDIA/Nemotron-3) |
| Several *domain-specialist agents* must become one model; mixed-domain SFT is regressing IF/general ability | Domain teachers → multi-teacher on-policy distillation (§13) | Agents-A1: OPD repaired the multi-domain-SFT regressions weight merging can't route around |
| Small model must gain several RL-trained capabilities without forgetting | Parallel capability-specialist RL teachers → OPD back into one student (§13) | MiniCPM5-1B: +16 avg over SFT at 1B, teacher prompts reused as distillation data; MiniCPM5-2B repeats it with 16 experts |
| An SFT or post-trained model must gain one or a few capabilities and keep everything else | Decision procedure in continual-learning.md §2: RL expert if the ability is latent, catalyzed finetuning or SDFT if it is missing, OPD to consolidate several | forgetting is off-target drift the new-task loss never sees; each method controls a different part of it |
| Building the SFT *dataset* for a reasoning model | OpenThoughts rules (§16): top 1–2 question sources, LLM difficulty/length filters, ×16 teacher answers, skip answer verification | largest controlled data ablation (1000+ runs); SFT-only result beat RL-trained 7B peers |
| Same instructions exist with several candidate responses (multiple datasets/teachers) | GRAPE (§16): keep the lowest-base-model-perplexity response, then plain SFT | beats picking the strongest teacher's answers on every base tried |
| Picking (or debugging) an OPD teacher for a single student | Check the two preconditions first (§15) | Rethinking-OPD: pattern-mismatched or same-pipeline teachers fail even when they benchmark higher — OPD is reverse KL at *student-visited* states, so the teacher must differ there |
| Agentic RL where sparse episode rewards leave intermediate decisions unguided, and no stronger teacher exists | Self-evolving hindsight-skill OPD joint with GRPO (SEED, §17) | dense token-level signal from the policy's *own* trajectory analysis; beats GRPO on ALFWorld/WebShop/search-QA at 1.7–7B |
| Agentic-coding post-training on a base that pretrained at short context with no agent traces; SFT keeps growing to compensate and later RL gains shrink | Insert a 256K **agentic midtraining** stage before SFT (pretraining.md §4, Nemotron 3.5) and keep SFT short | +3.8 SWE-bench Verified / +7.0 Multilingual / +3.5 Pro after identical SFT at 30B-A3B; traces capped at 10–15% of the blend so the stage does not become a long SFT; tool responses masked |
| Small model has a *diagnosed, localized* weight-level defect (e.g. degenerate looping) and no data or training budget | Gradient-free LLM weight edit (§18) `[reported]` | Weight-Space Programming blog: Qwen3.5-0.8B MATH-500 7.9→48.1 by subtracting one MLP direction (0.016% of weights); removes an obstacle, adds no missing ability (Gemma 3 270M null) — blog evidence, closed editor model |
| Several RL runs across scaffolds or configurations must be aggregated into the next run | Model-merge their checkpoints to re-initialize the successive RL run (§19) | DeepSeek-V4.1-Flash: merged re-inits gave gains in task performance and token efficiency and let RL keep scaling across heterogeneous scaffolds |
| Users need a selectable reasoning effort / token budget from one checkpoint | Effort-conditioned RL: effort prefix, rewards normalized within (prompt, effort) subgroups, exponentially decaying length penalty (§19); or low-effort SFT traces + budget-truncated samples + ≈4% length-rewarded RL prompts (§20) | V4.1-Flash: effort 60–80 keeps most of max accuracy at under half the tokens; Nemotron 3.5 medium effort: 2.2× fewer tokens for ≈9% accuracy |
| Production multi-teacher OPD after a joint RL stage (several specialists, one student) | Branch every teacher from the student's own RL checkpoint; two-stage MOPD with self-anchor and proximal teacher (§20) | Nemotron 3.5 Super: 512 → 1,024 prompts × 1 rollout, LR 2e-6 → 3e-6, 30 + 40 steps; fast-converging domains first because some benchmarks peak then regress |
| Several RL domains (instruction following, STEM MCQA, tool calling, human preference, long context, competitive code, SWE) must go into one mid-size model and you must pick a stage order, or decide which domains may train jointly | Cascade RL (§21): domain-wise strictly on-policy GRPO stages ordered to minimize interference, a mixed stage only for non-conflicting domains with similar response lengths and verification times, and an MOPD re-balancing stage whose teachers are the cascade's own best checkpoints | Nemotron-Cascade 2 (30B-A3B, released model + SFT/RL data): IF-RL first because it costs ArenaHard while GenRM RLHF costs IF nothing; MOPD reached ArenaHard Hard 85.5 in 52 steps vs 80.7 for RLHF at 160, and AIME25 92.0 in 30 steps vs 91.0 for GRPO at 25 — the only Cascade-RL study with every stage's settings stated |
| Any stage above when the user has not fixed a trainer, or asks how to implement, launch, or evaluate it | NVIDIA NeMo stack: Nemotron steps and recipes (Megatron-Bridge, AutoModel, NeMo-RL) + NeMo Gym environments (nemo-stack.md) | default implementation route (repo decision 0007); the recipe values above map onto its config keys (nemo-stack.md §9); the user's existing trainer still wins |

## 2. SFT recipes

| Run | Base | LR | Schedule | Warmup | Epochs | Eff. batch | Seq | Source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Zephyr-7B SFT | Mistral-7B | 2.0e-5 | cosine | ratio 0.1 | 1 | 16/dev, accum 1 (handbook 8-GPU default ⇒ 128 seqs) | 2048 | `[config]` alignment-handbook config_full.yaml |
| Tulu 3 8B SFT | Llama-3.1-8B | 5e-6 | linear | ratio 0.03 | 2 | 128 | 4096 | `[config]` model card; loss accumulation = **sum**, not mean |
| Tulu 3 70B/405B SFT | Llama-3.1 | 2e-6 | linear | 0.03 | 2 | 128 / 256 | 4096 | `[config]` |
| Llama-2-chat SFT | Llama-2 | 2e-5 | cosine | — | 2 | 64 seqs | 4096 | `[paper]` wd 0.1 |
| SmolLM2 SFT | SmolLM2-1.7B | — | — | — | 2 | ~128 | 8192 | `[paper]` SmolTalk dataset; exact LR not re-verified — treat as `[reported]` |
| LFM2 SFT | LFM2 base 0.35–8B | 3e-5 → 1e-7 | decay | — | 3 | per-size (micro 1 + accum) | 32768 | `[paper]` difficulty-curriculum-ordered data; base already distilled |
| EvoLM SFT | myllama 1B / 4B (after math CPT) | 1e-5 / 7.5e-6 | cosine | ratio 0.1 | 1 (swept 1–32) | 128 | 2048 | `[config]` LLaMA-Factory YAML; full FT + ZeRO-3; math CoT distilled from Qwen2.5-Math-7B-Instruct |
| Agents-A1 full-domain SFT | Qwen3.5-35B-A3B | 1e-5 | cosine + warmup | ratio 0.05 | 1 | 16 seqs | 131072 | `[paper]` Table 3; wd 0.1, response-token loss only, sample packing; ~100K agent trajectories avg 45K tokens |
| OpenThinker3-7B (reasoning distillation) | Qwen2.5-7B-Instruct | 8e-5 | cosine | ratio 0.1 | 5 | 512 seqs | not stated | `[config]` HF model card + paper App. D Table 9; AdamW (0.9, **0.999**), wd 0, packing; 1.2M QwQ-32B traces (§16) |
| GRAPE-curated SFT | Llama3.1-8B / Qwen2.5-7B / Mistral-7B | 1e-5 | — | — | 1 | 256 | — | `[paper]` App. D; batch 256, micro 2; data = lowest-base-model-perplexity responses (§16) |
| Nemotron 3.5 agentic SFT (midtraining eval protocol) | N-3.5 Lightning-30B-A3B / Super-120B-A12B, base or midtrained | 2e-5 | cosine → 5e-6 | — | 33B tokens (short) / 100B (full) | 64 seqs | 262144 | `[paper 2610.22019]` Table 17; Adam (0.9, 0.95), wd 0.1, clip 1.0; ~430K trajectories from several scaffolds, mostly GLM-5.2-generated; assistant turns + tool calls in the loss, tool responses masked |
| Nemotron 3.5 Super production SFT | N-3.5 Super-120B-A12B after midtraining + 1M recovery (vision projector warmed up first) | 1e-5 | **constant** | 100 packed samples ≈ 9,100 records | not stated (stage 1 general → small stage 2 re-blend) | 32 packed seqs | 524288 (packed) | `[paper 2610.38095]` §3.1; Adam (0.9, 0.95), wd 0.1, clip 1.0; two shared-weight MTP layers kept with aux-loss 0.3; reasoning responses <5,000 tokens dropped; differs from the 2e-5-cosine experimental SFT above (§20) |
| Nemotron-Cascade-2 SFT | Nemotron-3-Nano-30B-A3B-Base | **5e-5 → 5e-6** | cosine | 200 steps | ≈1.5 (33,000 of 40,000 max steps) | 64 packed seqs | 262144 (packed) | `[config — HF dataset card, identical to paper 2603.19220 Table 7]` AdamW (0.9, **0.98**), wd 0.1; single stage over ≈24.8M samples in 8 domains (card counts); 5× the peak LR of the Nemotron 3.5 production SFT on the same base family, cosine instead of constant — two published regimes for one base, neither ablated against the other (§21) |

Rules that matter more than the LR:

- **Mask the prompt.** Compute loss only on assistant tokens. Llama-2-chat:
  "zero-out the loss on tokens from the user prompt" `[paper]`. Unmasked
  prompts teach the model to imitate users.
- **Scale LR down with model size**: 5e-6 (8B) → 2e-6 (70B) in Tulu 3 —
  same inverse pattern as pretraining.
- **1–2 epochs** `[heuristic]` is a starting range for a short SFT
  comparison. Select checkpoints by held-out task quality and retention.
  Extra passes can overfit style, and validation loss alone can mislead.
  InstructGPT trained SFT 16 epochs — val loss overfit after 1 epoch but
  RM-judged quality kept improving `[paper]`; if downstream (preference)
  selection follows, mild SFT overfitting can be acceptable. LFM2 ran **3
  epochs** on small models `[paper]` — defensible when the data is
  difficulty-curriculum-ordered (pretraining.md §6) and the model is small,
  but treat 3+ as the exception, not the default. EvoLM's controlled epoch
  sweep (1B/4B, math, epochs ∈ {1,2,4,8,16,32}) quantifies the trade
  `[paper 2506.16029]`: in-domain keeps rising to ~8 epochs, but **OOD
  peaks at 2–4 epochs then declines**, and over-SFT'd checkpoints gain
  *less* from subsequent RL (their Takeaways 7–8) — if RL follows, stop SFT
  early rather than squeezing in-domain.
- **Packing**: pack short examples into full sequences with correct
  attention separation; verify by decoding a batch (diagnostics.md).
- **Mask errors, keep them in context** (GLM-5 agent-trajectory SFT
  `[paper]`): erroneous segments inside otherwise-good trajectories are
  *retained in the input* but *excluded from the loss* — the model sees
  mistakes and the recovery that follows, learning self-correction without
  ever being trained to reproduce the mistake. Generalizes the prompt-mask
  rule: loss-mask anything you want conditioned on but not imitated.
- **Mask tool responses; train on tool calls** (Nemotron 3.5 `[paper
  2610.22019]`): including environment outputs (file dumps, test logs,
  tracebacks) in the loss cost ≈10 SWE-bench Verified pass@1 points after
  identical SFT (27.5 vs 37.8) in a 100B-token midtraining ablation —
  predicting noisy tool output takes capacity from the agent's own
  actions. Same rule GLM-5 applies in RL (§11). The *world-model* line of
  work that trains on tool responses on purpose (CWM, daVinci-Dev) did not
  work "out of the box" for them — treat it as a separate recipe, not a
  default.
- **SFT length trades against RL plasticity.** The Nemotron team reports
  (and cites Liu 2026b, Kang 2025, Zhang 2026 for) very long SFT stages
  reducing later RL gains `[paper 2610.22019; the cited works are not
  independently verified here]`; EvoLM's epoch sweep above is the
  controlled version. Their structural answer: move long-context and
  agent-format exposure into a midtraining stage with traces capped at
  10–15% of the blend, so SFT stays at 33–100B tokens (pretraining.md §4).
- **Adapting an already post-trained model (Nemotron SFT guidebook)**
  `[reported — repo ablation at commit 1c3e781, Nemotron-3-Nano-30B-A3B
  instruct, Hindi / Malayalam persona-MCQ packs; implementation in
  nemo-stack.md §4]`: **constant 1e-5**, chosen over cosine so that every
  intermediate checkpoint is a comparable model (under cosine the LR at
  step k depends on the planned total); at the same early checkpoint 1e-5 /
  5e-6 / 3e-6 gave Hindi MILU +2.41 / +2.18 / +1.65, none destructive.
  **50k–100k samples** split 50/50 English:target — 20k already reached
  91% of the knowledge gain of 200k, but the reasoning-off subset must stay
  large enough to hold mode integrity (10% of 20k = 2k samples leaked
  reasoning in 20.1% of cases vs 4.0% at 100k) and script fidelity kept
  climbing to 100k; beyond 100k nothing improved. Keep a **90:10
  reasoning-on : reasoning-off** blend, never 100% on. **Replay 20k English
  instruction-following samples** in the pack: knowledge and math hold
  either way, but instruction following regressed on every run (IndicIFEval
  English −12.2 → −8.4 with replay on the released checkpoint) and replay
  buys back only part of it — the capability was installed by RL, not SFT;
  on the pre-RL internal SFT checkpoint the same replay repairs it to
  within noise. Planning rule: **starting from an RL-trained checkpoint,
  budget an RL stage after SFT.** Replay had a measured cost on open-ended
  target-language generation (IndiVibe 75.9 → 49.1), so evaluate both arms.
  Report **language fidelity** — the share of free-form answers in the
  expected script — next to accuracy (evaluation.md §5). Full SFT, not
  LoRA, for new-language knowledge (peft.md §1).
- **Nemotron team SFT answers** `[reported — Nemotron repo FAQ]`: fine-tune
  from the post-trained checkpoint unless you intend to re-run the official
  post-training stages (a domain fine-tune alone does not recover what
  post-training added); Super 3's published full SFT runs **1e-5 constant
  after a 30,000-sample linear warmup**, 1/45 of its 4.5e-4 pretraining
  peak — convert warmup to tokens and compare with the dataset, because a
  warmup of billions of tokens on a dataset far below tens of billions is
  mostly warmup and overfits; narrow-domain SFT on an MoE should keep the
  mixture close to the official post-training blend (take a slice from
  every other domain and reassign it to the new one) to reduce
  expert-collapse risk — a mixture strategy, not a guarantee.
- **Scale SFT hyperparameters with dataset size, not just model size.**
  OpenThoughts' scale-dependent ladder `[paper — App. D Table 9]`, used
  across their 1000+ reasoning-SFT runs on a 7B: <1K samples → LR 1e-5, batch 32, 13 epochs;
  1K–3.16K → 2e-5 / 96 / 7; 3.16K–31.6K → 4e-5 / 128 / 5; >31.6K (incl.
  the 1.2M run) → 8e-5 / 512 / 5 + packing. LR and batch *grow* and epochs
  *shrink* with dataset size — the many-epoch exception for tiny sets is
  published precedent, and 8e-5 for large-scale reasoning distillation
  sits well above the Tulu-3-style 5e-6 chat-SFT default (long fresh CoT
  traces tolerate it; their runs also kept β₂=0.999 and wd 0). Treat this
  ladder as the reasoning-distillation regime, not a chat-SFT default.
- NEFTune (uniform noise on embedding, α=5/10/15) is a cheap sometimes-win
  for chat win-rates `[paper 2310.05914]`; off by default.

## 3. DPO recipes

Loss: `-log σ(β [log πθ(yw)/πref(yw) − log πθ(yl)/πref(yl)])`.
β controls KL-anchoring to the reference (SFT) model.

| Run | LR | β | Loss type | Schedule | Warmup | Epochs | Eff. batch | Max len / prompt | Source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Zephyr-7B DPO | 5.0e-7 | 0.01 | standard DPO | cosine | ratio 0.1 | 1 | 8/dev × accum 2 | 1024 / 512 | `[config]` |
| Tulu 3 8B DPO | 5e-7 | 5 | **length-normalized** DPO | linear | 0.1 | 1 | 128 | 2048 | `[config]` model card |
| Tulu 3 70B/405B DPO | 2e-7 | 5 | length-normalized | linear | 0.1 | 1 | 128 / 256 | 2048 | `[config]` |
| SimPO authors' DPO baselines | 3e-7–7e-7 | 0.01 | standard | — | — | 1 | 128 | — | `[config]` SimPO README |
| DPO original paper | ~1e-6 (RMSprop) | 0.1 | standard | — | — | — | — | — | `[paper]` |
| LFM2 direct alignment | 8e-7 → 8e-8 | 5 | **length-normalized** (generalized DPO + APO-zero) | decay | — | — | — | — | `[paper]` |

**The β–loss-type coupling (critical, frequently misunderstood):**
β=0.01 (Zephyr) and β=5 (Tulu 3) are *not* contradictory tuning opinions —
they belong to different loss definitions. Length-normalized DPO divides
log-probs by sequence length, shrinking the logit-difference scale by
~100×, so β must grow proportionally to keep effective regularization
comparable. Never transplant a β across loss variants. Length-normalization
itself exists to kill DPO's length bias (longer answers accumulate larger
log-prob sums).

LFM2 independently lands on the **same β=5 with length-normalized rewards**
`[paper]` (reward divided by response token count: Δ = r(yw)/|yw| −
r(yl)/|yl|), and frames standard DPO and APO-zero as special cases of one
generalized direct-alignment loss (choices of the comparison function f,
margin m, and an absolute-reward term). Two takeaways: (1) further
confirmation of the coupling — length-normalized ⇒ β≈5, standard ⇒
β≈0.01–0.1; (2) if you want both "push the chosen up" and "don't drift"
behavior, the generalized form (relative term + absolute δ term) is more
expressive than vanilla DPO at no extra model cost.

**IPO** `[paper 2310.12036, Azar et al.]` — the other reference-model DPO
variant worth knowing: replaces DPO's logistic loss with a **squared loss**
pushing the log-ratio margin toward a fixed target (τ plays β's role). The
objective is bounded, so it does not require the Bradley–Terry assumption
and is more robust when preferences are **near-deterministic or noisy** —
the regime where DPO overfits by driving margins to infinity. TRL ships it
as `loss_type="ipo"`. Same warning as the β–loss-type coupling above: IPO's
τ is *not* a DPO β — never transplant values across the two losses.

DPO practical rules:
- LR is the kill switch: 1e-5 reliably lobotomizes a 7–8B model into
  repetition (SimPO authors `[config]`). Grid 3e-7 / 5e-7 / 8e-7 / 1e-6.
- Prefer **on-policy preference data annotated by a strong RM**: SimPO v0.2's
  jump came from re-annotating with ArmoRM, not from algorithm changes.
  Labels from an AI annotator instead of humans (**RLAIF**, Constitutional-AI
  lineage `[paper 2309.00267 / 2212.08073]`) are standard practice —
  ArmoRM re-annotation above is exactly this pattern; the risk it inherits
  is judge bias, so keep a small human-checked slice.
- 1 epoch. Watch response length and a reasoning probe (GSM8K) for the
  classic verbosity / capability-tax failure.
- Memory: policy + frozen reference both resident → gradient checkpointing
  (non-reentrant; Zephyr `[config]`) + ZeRO-3; 70B-scale needs CPU
  offloading (Tulu 3 used stage3 offload conf `[reported]`).

## 4. Reference-free family

**SimPO** `[config — authors' README]`: reward = (β/|y|)·log πθ(y), margin γ.
No reference model. Verified settings:

| Setting | β | γ/β | LR |
| --- | --- | --- | --- |
| Mistral-Base | 2.0 | 0.8 | 3e-7 |
| Mistral-Instruct | 2.5 | 0.1 | 5e-7 |
| Llama3-Base | 2.0 | 0.5 | 6e-7 |
| Llama3-Instruct | 2.5 | 0.55 | 1e-6 |
| Llama3-Instruct v0.2 | 10 | 0.3 | 1e-6 |
| Gemma-2-9B-it | 10 | 0.5 | 8e-7 |

Authors' tuning order: LR first (most critical), then β ∈ [2, 10], then
γ/β ∈ [0, 1] starting at 0.5; batch fixed at 128. Smaller LR (5e-7) for
math-heavy data. Optional SFT-loss term preserves GSM8K but costs chat
win-rate.

**ORPO**: single-stage SFT+preference via odds-ratio penalty (λ a.k.a. β).
Paper (Mistral-7B): λ=0.1, lr 8e-6 `[paper]`. Zephyr-141B-A35B production
config: β=0.05, lr 5e-6, inverse_sqrt schedule, 3 epochs, warmup 100,
adamw_bnb_8bit, max_len 2048/prompt 1792 `[config]`. Note ORPO LR sits
between SFT (1e-5) and DPO (1e-6) — it is doing both jobs.

**KTO**: β=0.1 default; use when only unpaired good/bad labels exist `[paper]`.

## 5. PPO / RLVR / GRPO

**Tulu 3 RLVR (PPO)** — fully published config `[config — model card]`:
lr 3e-7 linear, eff. batch 224, episodes 100K, KL β=0.05, GAE λ=0.95,
γ=1.0, PPO clip 0.2, 4 PPO epochs per batch, value-coef 0.1, grad clip 1.0,
temp 1.0, max len 2048, no-EOS penalty −10, warmup 0. Rewards are
*verifiable*: exact-match math, constraint checkers for IFEval-style
prompts. Value model initialized from the reward model `[paper]`.

**EvoLM PPO (small-scale RLVR, fully config-verified)** `[config —
zhentingqi/evolm verl scripts + paper Table 8]`: actor lr 2e-6 (1B) /
1e-6 (4B), critic lr = **10× the actor's** (2e-5 / 1e-5), KL coef 1e-4,
**warmup-constant** LR schedule (the only stage in their pipeline without
decay), batch 1024 (1B) / 2048 (4B) with mini-batch = batch, max
prompt/response 1024/1024, binary verifiable math reward. The scaling
findings are the citable part `[paper 2506.16029]`: gains saturate at
**4–8 epochs or 50–100K examples**; past ~4 epochs the correct-ratio keeps
rising while **Pass@16 degrades** — PPO *sharpens* the output distribution
rather than expanding capability (the quantitative counterpart of §9's SSP
claim that RL amplifies what SFT can already reach). Failure mode for the
symptom table: scaling the RL *dataset* to 350–400K examples collapsed
runs — response length grew until it exceeded the context window; scaling
*epochs* instead was stable. And under a fixed downstream data budget,
examples allocated to SFT buy in-domain at the cost of OOD while examples
allocated to RL buy OOD (best OOD split in their sweep: 10K SFT / 90K RL)
`[paper — Takeaway 11]`.

**GRPO (DeepSeekMath)** `[paper]`: drop the value model; advantage = group-
normalized reward over G samples per prompt. lr 1e-6, KL coef 0.04, G=64
samples/question, max len 1024, batch 1024.

**JustRL II — GRPO groups + a critic, 2B at 128K context** `[config —
merak0514/JustRL-II @ 7581431, justrl2/configs/minicpm5-2b-math-128k.env +
train.sh]`. This is the published RL recipe behind MiniCPM5-2B's experts
(§13); the config covers the **math** case only.

| Knob | Value |
| --- | --- |
| Batch | 60 prompts × 8 samples = 480; 120 prompts sampled, first 60 finished groups train |
| Filter | drop groups with zero reward variance; unfinished rollouts carry over |
| Length | response cap 126,976; context 131,072; temperature 1.0 |
| Actor | Adam (0.9, 0.98), wd 0.1, LR 1e-6 constant; clip 0.2 / 0.28; KL 0; entropy 0 |
| Critic | separate copy with a scalar head, LR 5e-6 (10-step warmup), value clip 0.2, **critic-only for the first 30 steps** |
| Value-head init | weight 0, bias 0.52 = expected mean reward; re-applied after the checkpoint loads |
| Advantage | GAE with γ = 1 and **length-adaptive λ_i = 0.5^(1/L_i)**; value target uses λ = 1; compute λ in fp32 |
| Length penalty | DAPO soft penalty on the last 25,395 tokens; **excluded from the critic target** |
| Mismatch | truncated importance sampling (IcePop) in [0.5, 5.0] |
| Hardware | 16 nodes × 8 H100, half actor and half critic |

Why a critic: a group-mean baseline gives every token of a very long answer
the same credit. On the same data the critic-free run peaked at 74% AIME 2025
near step 154 and then drifted; JustRL II reached 81% by step 334 from ≈61%
`[reported — team blog]`. Data matter as much: ≈100K open math problems were
audited and those the start checkpoint solves 8/8 removed, leaving 32,412
`[reported — HF model card]`. With a fixed λ < 1 the final reward fades on
long answers; the adaptive form keeps half of it at the first token at any
length.

**DeepSeek-R1** `[paper]`: R1-Zero = GRPO directly on the base model with
rule-based rewards (answer correctness + format tags) — no neural RM, no
SFT. R1 adds a small cold-start SFT, reasoning-RL, rejection-sampled SFT,
then all-scenario RL. Takeaway for users: rule-verifiable reward + GRPO is
the cheapest credible path to reasoning gains; neural RMs invite reward
hacking on long-horizon tasks.

**MGPO (MaxEnt-Guided Policy Optimization)** `[paper 2511.06221 / 2606.16140]`
— a difficulty-aware *advantage reweighting* on top of GRPO, used by both
VibeThinker models. Keep GRPO's clipped, group-relative objective, then scale
each prompt's advantage by an entropy-deviation weight that up-weights
problems the model currently solves near a 50% rate and exponentially
down-weights trivial (all-correct) and impossible (all-wrong) prompts:

```
p_c(q) = (1/G) Σ_i 1[r_i = 1]        # empirical group pass-rate (binary verifiable reward)
w_ME    = exp(−λ · D_ME(p_c ‖ 0.5))   # D_ME = binary KL to a Bernoulli(0.5) max-entropy target
A'      = w_ME · A                    # A = usual group-normalized (r_i − μ_G)/σ_G
```

λ≥0 is the sharpness knob (λ=0 ⇒ w_ME=1 ⇒ plain GRPO). Its **numeric value is
not stated**, nor are G, RL LR, KL coef, clip ε, batch, or step count — do not
invent them. Why it matters: it is a one-line change on any RLVR/GRPO stack,
reusing the binary verifiable reward already present (no extra reward model),
and a smooth differentiable alternative to DAPO-style hard pass-rate filtering
(dropping all-correct/all-wrong groups). Note the 0.5 is the max-entropy
*target* p₀, **not** an entropy or KL coefficient.

**GLM-5 Reasoning RL (GRPO + IcePop-style mismatch masking, no KL)**
`[paper 2602.15763]`: GRPO backbone with three deviations worth knowing.
(1) **Train↔inference mismatch masking**: separate engines mean the sampling
distribution ≠ training distribution; GLM-5 computes the per-token ratio
ρ = π_train_old/π_infer_old and **zeroes the loss** for tokens with
ρ ∉ [1/β, β], β=2 (IcePop mechanism). (2) **KL term removed entirely** to
speed RL improvement — the mismatch mask plus on-policy sampling substitute
for the anchor. (3) **Asymmetric PPO clip**: ε_low=0.2, ε_high=0.28
(clip-higher, DAPO-style, keeps upside exploration). Fully on-policy,
group size 32, batch 32. Mixed-domain RLVR (math / science / code /
tool-integrated reasoning) trained *jointly* with roughly balanced mixture
and binary outcome rewards — they report stable simultaneous gains in all
four, a counterpoint to VibeThinker-3B's sequential domains (§10).
Difficulty filtering mirror of SFT: keep problems the previous model
(GLM-4.7) rarely solves but stronger teachers can.

**Train–inference consistency is a first-class RL stability axis** (GLM-5
`[paper]`): with sparse attention (DSA), a *non-deterministic* CUDA top-k in
the indexer crashed RL within a few steps (entropy collapse, sharp
performance drop); switching to deterministic `torch.topk` fixed it, and
they freeze the indexer during RL. Same family as MoE routing replay. The
general lesson for any RL stack: every stochastic/kernel-level divergence
between rollout engine and trainer (top-k ties, tokenization round-trips,
precision) is a latent RL killer — see also TITO in §11.

**Nemotron 3.5 short RLVR persistence check (GRPO, settings stated)**
`[paper 2610.22019, App. D]`: 20 GRPO steps with a **leave-one-out
baseline and no reference-policy KL**, 256 prompts × 16 generations per
step, 32K-token output cap inside a 131K context, LR 1e-6 with 10 warmup
steps, prompts from 14 verifiable environments (tool use, code, SWE and
search pivots, instruction following, reasoning, formatting). The part to
copy is prompt selection: the seed blend was **reward-profiled against both
starting checkpoints and only prompts with mixed rewards for each were
kept** — the offline cousin of the pivot / MGPO / DAPO mixed-outcome
filters, applied before training so neither model sees trivial or
unsolvable prompts. Used only to ask whether a midtraining advantage
survives the start of RL: it did (≈+2 SWE-bench Verified held at every
step; the base's Terminal-Bench 2.1 pass@8 fell 46.1 → 39.3 while the
midtrained model's held at 45–46), and training-time signals favored the
midtrained start (+4.3% mean reward, 12% shorter generations, ≈10× fewer
format violations, ≈15% faster per trajectory). Single seed, 20 steps —
**not** evidence that midtraining raises RL headroom, and the authors say
so.

**Strictly on-policy GRPO = REINFORCE with group-normalized rewards
(Nemotron-Cascade 2)** `[paper 2603.19220 §4.1.2]`: sample G rollouts,
take **one** gradient update, so the importance ratio is exactly 1 and
the clip never binds; KL term removed (except 0.03 in the RLHF stage),
entropy coefficient 0, token-level loss. The stage-by-stage settings
(128 × 16, LR 3e-6 AdamW in every stage, 22–180 steps, max response 16K–118K)
and the dynamic-filter / overlong-penalty rules are in §21; the
Nemotron-class LR regime they share with the NeMo-RL configs below is
discussed in nemo-stack.md §5.

**NeMo-RL GRPO as shipped for Nemotron models** `[config — NVIDIA-NeMo/Nemotron
recipe configs at commit 1c3e781; full tables in nemo-stack.md §5]`: the Nano 3 / Lightning 3.5 / Super 3 recipes run GRPO with **KL 0**,
a **constant LR of 3e-6 / 4e-6 / 3e-6** after a 10-iteration warmup, Adam
(0.9, 0.999) ε 1e-8, **weight decay 0**, clip 1.0, asymmetric clip 0.2 /
0.28, leave-one-out baseline, normalized rewards, token-level loss,
importance-sampling correction (truncated IS ratio 5), 16 generations per
prompt at 128 / 512 / 256 prompts per step (GBS 2,048 / 8,192 / 4,096),
sequence lengths 49,152 / 73,728 / 49,152→65,536, `overlong_filtering`
**off**, and MoE hygiene that protects rollout-vs-trainer logprob
agreement — router **frozen**, router dtype fp32, load balancing "none",
aux-loss 0 (the config notes that sequence aux-loss "causes logprob error
divergence for grpo"); Lightning keeps 5 repeated MTP layers training at
loss scale 0.3. These LRs sit **above** the dense 3e-7–1e-6 PPO/GRPO
anchors in text-llm-baselines.md §3: hybrid-MoE policies, no KL anchor,
constant schedule — read the regime before transferring either way.
Multi-environment RLVR is their default — 6 Gym environments for Nano and
Lightning, 21 for Super — because "single-environment training leads to
severe regressions on other benchmarks" `[reported]`; Super's RLHF stage is
the one place KL is non-zero (1e-4, LR 1e-6, GenRM reward).

RL guardrails: monitor KL to reference, mean reward, and response length
together — reward↑ + KL↑ + length↑ is the hacking signature. Penalize
missing EOS (Tulu 3's −10) to prevent run-on generations.

**Overlong-response control on reasoning RLVR** (MiniCPM5-1B `[paper —
OpenBMB/MiniCPM README + figures]`): the SFT checkpoint ran to the
max-token budget on 42.3% of AIME-2025 and 47.7% of HMMT responses —
generating until truncation instead of committing to an answer. Their RL
recipe attacks it with a **two-stage max-response-length schedule**:
reasoning RL stage 1 at 30,720 max tokens with a **repetition penalty**,
then stage 2 (accuracy-focused) with the cap raised to 38,912 — rather
than starting at the full budget. After RL+OPD the overlong rate fell to
9.6% / 7.2% (AIME-2025 / HMMT) while accuracy more than doubled (§13).
Same lever family as Long2Short's λ=0.2 brevity reward (§10) and Tulu 3's
EOS penalty: shape length via reward and schedule, not truncation alone.
The reward's exact shape is **not stated** (an explicit length-penalty
term is `[reported — practitioner-talk reading]`, not in the official
README), nor is the repetition-penalty coefficient.

## 6. Post-training failure modes

| Symptom | Likely cause | Fix anchor |
| --- | --- | --- |
| Outputs become long and empty | DPO/RLHF length bias | length-normalized DPO (Tulu 3) or SimPO; track length in eval |
| Repetition / incoherence after DPO | LR too high | drop to 5e-7 (SimPO README evidence) |
| JSON/format ability lost after preference tuning | over-large LR + weak anchor on instruct base | SimPO v0.2 caveat: lower LR, or switch base (their Gemma run), or raise β |
| GSM8K drops after DPO | chat-data preference shift | add SFT-loss term (costs chat) or mix math prefs; Tulu 3 mixes targeted prefs |
| SFT model parrots prompts | loss not masked | mask prompt tokens (Llama 2) |
| RM score up, humans unimpressed | reward hacking | verifiable rewards, KL watch, fresh on-policy evals |
| RL run collapses; responses grow until they hit the context window | RL dataset scaled far past saturation | scale RL *epochs*, not dataset size (EvoLM: collapse at 350–400K examples; saturation 4–8 ep / 50–100K) |
| Reward climbing but a large share of responses hit the max-token cap | no length shaping under a hard cap — model generates until truncation instead of committing | repetition penalty + staged max-length schedule (MiniCPM5 30,720→38,912, §5); Long2Short brevity reward λ=0.2 (§10) |
| Multi-domain agent SFT regresses IF / general QA | conflicting reasoning patterns in one SFT mix (single-turn long-thinking vs multi-turn tool-use) | domain teachers + multi-teacher OPD (§13, Agents-A1) |
| OPD loss falls but student benchmarks flat despite a stronger teacher | teacher fails an OPD precondition: thinking-pattern mismatch, or same-pipeline teacher with nothing new at student-visited states | check top-k overlap ratio + entropy gap; swap teacher, or off-policy cold start + teacher-aligned prompts (§15, Rethinking-OPD) |
| Coding agent fills the context window or hits turn caps; longer SFT barely moves SWE-bench | base pretrained at short context with no agent traces — SFT alone cannot supply repository-scale context use | 256K agentic midtraining with masked tool responses before SFT (pretraining.md §4): SWE-bench Pro context-fill failures 4.1% → 0.6%, turn-cap hits 11 → 1, Verified +3.8 after identical SFT |
| GRPO on an MoE: rollout-vs-trainer logprob error grows, run destabilizes | sequence-level aux-loss load balancing active during RL shifts routing between inference and training | freeze the router, fp32 router dtype, load balancing "none", aux-loss 0 (Nemotron NeMo-RL configs, nemo-stack.md §5); keep importance-sampling correction on |
| Instruction following drops after domain or language SFT of an instruct model, and replay does not recover it | the capability was installed by RL, not SFT — SFT replay cannot put it back | budget an RL stage after SFT; replay still protects knowledge and math (Nemotron SFT guidebook, §2) |
| A later RL stage pulls down a benchmark an earlier stage raised (IF-RL costs ArenaHard; RLHF run in thinking + non-thinking modes costs IFBench; long-context RL mixed with other domains costs unrelated benchmarks) | inter-domain interference in sequential RL — asymmetric, so the order matters | put the fragile domain first and the repairing domain later (IF-RL → … → RLHF), keep conflicting domains in separate stages, RLHF in thinking mode only, then re-balance with MOPD from the cascade's own best checkpoints (§21, Nemotron-Cascade 2) |
| RM-scored agentless SWE RL destabilizes | prompts on which no rollout scores above 0.5 dominate the update | mask the loss for prompts whose rollouts all score ≤ 0.5; in execution-based SWE RL drop 100%-pass instances and 90% of 0%-pass instances (§21) |

## 7. Evaluation discipline

Cheap in-loop: held-out loss on preference pairs (DPO accuracy), length
stats, one instruction-following probe (IFEval subset), one reasoning probe
(GSM8K subset). Full evals only on stage exits. Compare against the
*stage input* model, not only the final target — each stage must justify
itself (Tulu 3's per-stage tables are the model to imitate).

For the full SFT and DPO/RLHF/RL monitoring catalogs (instruction-following,
format, factuality, refusal, reward-hacking, product metrics), the benchmark-
by-capability tables, and the post-training minimal eval suite, see
`references/evaluation.md` §5–8.

## 8. Model merging as a post-training stage

Weight-space merging is now an explicit, *evaluated* stage at the small-model
frontier — not an afterthought.

- **LFM2 `[paper]`** runs merging as its final post-training stage: it applies
  **model soup, task arithmetic, TIES-Merging, DARE, and DELLA** in parallel
  to candidate checkpoints and selects the best by evaluation. No single
  technique wins universally — run several, eval, pick.
- **OLMo 2 `[paper]`** model-souped (uniform weight average) 3 anneal runs
  with different seeds/mixes into the final base checkpoint
  (pretraining.md §4).

When to reach for each:
- **Several near-equivalent checkpoints** (different seeds, data mixes, or
  post-training branches of one parent) → **model soup** (uniform average).
  Nearly free and usually ≥ the best single member. Requires a shared
  ancestor — don't soup unrelated models.
- **Combine separately-trained capabilities** (e.g. math-tuned + chat-tuned
  off the same base) → **task arithmetic** (sum the task vectors θ_ft − θ_base)
  or **TIES** (trim small deltas, resolve sign conflicts, then merge).
- **Many task vectors interfering** → **DARE / DELLA** randomly prune + rescale
  delta weights before merging to cut interference.

Always evaluate the merge against **each input model on every axis you care
about** — merging can silently trade one capability for another. `mergekit`
is the standard tooling `[reference]`. When the specialists are *agents*
with conflicting reasoning patterns (not near-equivalent checkpoints),
weight-space merging has no published success — the working recipe is
multi-teacher on-policy distillation with domain routing (§13, Agents-A1;
"teachers are not merged at the parameter level" `[paper]`).

**Merging between RL runs** `[paper 2609.19969]`: DeepSeek-V4.1-Flash
merges checkpoints from parallel RL runs (different scaffolds or
configurations) to *re-initialize* the next run — a third use of merging
beyond souping and capability combination; details in §19.

**Merging an update learned on a different start point**
`[paper 2612.34081]`: catalyzed finetuning adds λ(C − B) to A, where B is A
after a short pass on pretraining text. Recipe, code, and limits:
continual-learning.md §3. LLM-authored merges: continual-learning.md §9.

## 9. The Spectrum-to-Signal Principle (SSP): SFT = diversity, RL = signal

The "SFT first, always" default (§1) tells you to *do* SFT before RL. SSP
(VibeThinker `[paper 2511.06221]`) tells you *what to optimize SFT for* when
the goal is a reasoning model: not single-shot accuracy, but **coverage**.

- **Spectrum (SFT):** SFT's job is "not to converge on a single optimal
  answer, but to generate a rich and diverse 'spectrum' of plausible
  solutions" — maximize **Pass@K** (does *any* of K samples solve it).
- **Signal (RL):** RL then "identif[ies] and amplif[ies] the correct 'signal'
  from within this pre-established spectrum" — sharpen **Pass@1**. RL only
  redistributes probability onto paths the SFT model can already reach, so
  "a model with high Pass@K … raises the upper bound of what RL can achieve."
- **Actionable selection rule:** pick the SFT checkpoint by **Pass@K on a
  held-out probing set, not by val-loss or Pass@1.** The paper argues that
  selecting the Pass@1-maximizing SFT checkpoint "artificially constrains the
  potential performance ceiling for the subsequent RL phase," whereas a
  diversity-optimized checkpoint is "a superior prerequisite for RL … more
  fertile ground for optimization." `[paper]`
- **Diagnosing an RL plateau:** if Pass@1 saturates under RL, widen the SFT
  spectrum upstream (more diverse SFT, select on Pass@K) instead of tuning RL
  harder — RL cannot invent reasoning paths SFT never produced.
- The 1.5B run reports the diversity-optimized model reaching SOTA on *both*
  Pass@K and Pass@1 — diversity and accuracy were not in tension there
  `[reported — single run, no controlled ablation]`.

Implementation: the SFT side is "Two-Stage Diversity-Exploring Distillation"
(pretraining.md §6); the RL side is MGPO (§5). Honest caveat: SSP's evidence is
two strong runs from one team, not an ablation isolating the principle — treat
the Pass@K checkpoint-selection rule as a high-value `[heuristic]` to A/B on
your own task, not a proven law.

## 10. Multi-domain RLVR, length control, and offline self-distillation

VibeThinker-3B `[paper 2606.16140]` extends the SSP recipe with three reusable
post-training moves (it shares the SSP/MGPO core with the 1.5B):

- **Sequential multi-domain RLVR, one deterministic verifier per domain** —
  math = final-answer verification (+ LLM-judge), code = sandbox execution
  against test cases, STEM = answer-matching + option verification. Domains
  trained **sequentially** (math → code → STEM) under one MGPO loop, with
  **zero learned reward model**. Reinforces §5's "rule-verifiable reward, no
  neural RM" lesson and shows it composing across domains. RL ran in a single
  **64K** long-context window, replacing the usual progressive context-length
  staging. (Numeric RL hyperparameters — LR, KL, group size G, batch, steps —
  are **not stated**; do not assume them.)
- **Long2Short reward redistribution** `[paper]` — a post-hoc brevity reward
  applied to *correct* trajectories only, magnitude **λ=0.2**, biasing toward
  shorter correct solutions without a hard length cap. An RL-stage analogue of
  the length-bias remedies in §3/§6: shape length via reward, not truncation.
- **Offline self-distillation to consolidate specialists into one student**
  `[paper]` — collect verified trajectories from the math/code/STEM RL
  checkpoints and re-train a single student by plain SFT, selecting traces by a
  **learning-potential** score `S_LP = −(1/|y|)·Σ_t log π_student(y_t|q,y_<t)`
  (length-normalized NLL — higher = not yet well-modeled by the student),
  ranked *within* domain-specific length buckets and keeping the middle-to-high
  band. This is an alternative to weight-space merging (§8) for unifying
  specialists: distill *behavior* instead of averaging *weights*. (Self-
  distillation LR/epochs/batch are **not stated**.)

Two further length-control recipes live elsewhere: effort-conditioned RL
with (prompt, effort)-subgroup-normalized rewards (DeepSeek-V4.1-Flash,
§19) and the SFT + RL effort-mode co-design of Nemotron 3.5 (§20).

## 11. Asynchronous agentic RL and cross-stage distillation (GLM-5)

GLM-5 `[paper 2602.15763]` is the most complete published recipe for RL on
long-horizon agent tasks (SWE, terminal, multi-hop search; 10K+ verifiable
environments). Two problems dominate: rollouts are *slow and wildly uneven*
(GPU idle), and asynchrony makes training *off-policy* (instability). Their
answers:

**Throughput side (why async):** training and inference engines run on
separate GPUs; inference generates continuously; a batch trains whenever
enough trajectories accumulate; new weights push to rollout engines every K
updates. A central Multi-Task Rollout Orchestrator (on the slime framework)
registers each task's rollout/reward logic as a microservice, balances
per-task sampling ratios, and sustains >1K concurrent rollouts. Tail-latency
tricks that transfer: FP8 rollout inference, multi-token prediction (biggest
win on small-batch stragglers), and prefill/decode disaggregation so heavy
prefills never stall ongoing decodes; DP-aware routing pins each agent
instance to one DP rank (consistent hashing) for KV-cache reuse.

**Stability side (the checklist to steal):**
- **Objective**: group-wise policy optimization — K traces per problem,
  advantage = r − group mean; **environment/tool-output tokens excluded from
  the loss** (optimize only what the model generated).
- **TITO (token-in-token-out)**: the trainer consumes the rollout engine's
  exact token IDs; never re-tokenize text round-trips. Re-tokenization
  silently corrupts action↔reward alignment.
- **Double-sided importance masking**: with rollout engines several updates
  stale, tracking true π_old is infeasible; reuse the *rollout logprobs* as
  the behavior policy, compute r_t = π_θ/π_rollout, and **zero out** tokens
  with r_t ∉ [1−ε_l, 1+ε_h] (mask, not clip — simpler than IcePop and
  stable without historical checkpoints).
- **Staleness cut**: log which weight versions produced each trajectory;
  drop samples whose oldest version lags the current policy by more than a
  threshold τ.
- **Environment-noise hygiene**: record failure causes; drop samples that
  failed from sandbox/env crashes (not model error). For group methods,
  pad the group by repeating valid samples if >half survive, else drop the
  whole group — spurious negative rewards from broken environments are
  reward noise, not signal.
- **Optimizer reset** after each rollout-engine weight sync — each sync
  redefines the optimization problem, so stale Adam moments mislead.

**On-policy cross-stage distillation (final stage, anti-forgetting):**
sequential stages (SFT → Reasoning RL → Agentic RL → General RL) each erode
predecessors' skills. GLM-5's fix: a last pass where the *final checkpoints
of earlier stages act as teachers* on their own training prompts, using the
GRPO machinery with the advantage replaced by
`Â = sg[log π_teacher(y_t|·) − log π_student(y_t|·)]` on student-sampled
tokens (on-policy distillation). Group size drops to **1** (no group needed
— the teacher gap *is* the advantage), batch 1024. This is the
weight-free alternative to §8 merging and the multi-teacher generalization
of §10's offline self-distillation: distill *behavior from every stage you
cannot afford to forget*.

GLM-5's General RL is also a useful reward-design reference: a **hybrid
reward system** — rule-based checks + outcome RMs (low variance, hackable) +
generative RMs (robust, high variance) — across three objective tiers
(foundational correctness → emotional intelligence → task-specific quality),
plus **human-written exemplars as style anchors** to counter convergence
toward "model-like" prose `[paper]`.

DeepSeek-V4.1-Flash's asynchronous stack adds the one controlled lesson GLM-5
does not state — dispatch granularity (batch-level oscillates, prompt-level
stalls, sample-level works) — plus merge re-initialization between RL runs;
see §19.

## 12. Turn-level local RL from SFT trajectories (PivotRL)

PivotRL `[paper 2603.21383, NVIDIA]` sits at the third point of the agent
post-training triangle: SFT is cheap but degrades out-of-domain ability;
end-to-end agent RL (§11) preserves OOD but pays for full-trajectory
rollouts; PivotRL reuses **existing SFT trajectories** as RL states and pays
only for single-turn rollouts. It is the production workhorse (alongside SFT
and E2E RL) for Nemotron-3-Super-120B-A12B agentic post-training `[paper]`.

The documented problem it fixes: on identical agent data (conversational
tool use, agentic coding, terminal, search; base
Qwen3-30B-A3B-Thinking-2507), SFT gained +9.94 in-domain but **−9.83 on
OOD** (average over 8 benchmarks — IFBench, AIME25, MATH500, LiveCodeBench,
SciCode, MMLU-Pro/ProX, WMT24++; Table 2. The paper's intro says −9.48
once — an internal inconsistency; the abstract's +10.04 gap confirms
−9.83). PivotRL gained +14.11 in-domain with **+0.21 OOD**, worst
single-benchmark drop −3.12 vs SFT's worst of **−64.48** (AIME25 after
terminal-domain SFT), and matched E2E RL on SWE-Bench (32.67%) with **~4×
fewer rollout turns and ~5.5× less wall-clock** `[paper]`. Quote this to
any user whose agent SFT is eroding general capability (diagnostics.md).
Two honest nuances: in-domain PivotRL is *not* uniformly better — SFT beat
it on SWE-Bench in-domain (37.40 vs 32.67); the win is the OOD + compute
profile. And reported in-domain numbers are **best-checkpoint ("peak")
values, not final-step** `[paper — Table 3/6 captions]` — mind that when
comparing against papers that report final checkpoints.

Mechanism — two changes to naive "RL on demonstration turns", each fixing a
measured bottleneck:

1. **Pivot filtering (offline, before RL).** Split every SFT trajectory at
   assistant-turn boundaries into (state, demonstrated-action) candidates.
   Under the frozen reference policy, sample K local rollouts per state,
   verifier-score them, and keep only states with **mixed outcomes**
   (empirical reward variance > 0) **and** success mean below a difficulty
   threshold λ_diff. Rationale is arithmetic, not taste: with binary rewards
   and group-normalized advantages, an all-pass or all-fail group has
   advantage ≡ 0 — they measured **71% of random turns yield zero gradient**
   on τ²-bench/SWE-Bench. This is the offline sibling of MGPO's p₀=0.5
   weighting (§5) and DAPO-style group filtering: all three spend compute
   where outcome variance lives.
2. **Functional-equivalence reward, not exact match.** Reward 1[action ∈
   verifier-accepted set] — normalized string/schema check, task-specific
   equivalence rule, or a lightweight LLM judge — instead of exact string
   match with the demonstration. Exact-match local RL performed *worse than
   SFT* (57.34 vs 58.44 on τ²-bench `[paper]`): many tool calls / shell
   commands / queries are locally correct without reproducing the golden
   string. Their theory: functional reward shifts probability mass onto the
   acceptable-action set while preserving the reference policy's ordering
   elsewhere — which is why OOD survives. The verifier can be surprisingly
   coarse and still work: their SWE-Bench local verifier matches the
   **tool-call name only** (search/open/edit/run — no argument or patch
   checking; final success still judged by the full harness), while
   Terminal-Bench used schema validation + normalized string similarity +
   an equivalence LLM-judge `[paper — App. A.2]`.

Objective: standard GRPO-style clipped loss over G sampled actions per pivot
state, group-normalized binary rewards, **plus β·KL to the frozen reference
π₀** (kept, unlike GLM-5's reasoning RL — anchoring matters more when
training states come from off-policy demonstrations). Verified numerics
(Appendix A.2, SWE-Bench run): **G=16**, batch 1024 = 64 prompts × 16
generations at 1 turn/sample, reaching 32.67% at step ~130 with ~133K
cumulative rollout turns — vs the E2E-RL baseline's batch 512 = 16 prompts
× G=32 at 12–25 turns/trajectory, ~542K turns to the same score. **K (the
offline profiling rollout count), λ_diff, LR, β, and clip ε are still not
stated anywhere in v1 — do not invent them.**

Monitoring signal worth stealing for *any* group-normalized RL run:
**per-batch reward standard deviation**. Their Theorem 3.2 shows the
population GRPO learning signal scales as √Var(r)/β² — reward variance *is*
the gradient's natural scale. Empirically, training on random turns let
batch reward-std collapse toward ~0.35 while the pivot-filtered set held
~0.50 across ~600 steps, tracking validation accuracy `[paper — figure-read
values]`. If reward-std is collapsing, the data has stopped teaching:
re-filter for mixed-outcome prompts. (This, MGPO's p₀=0.5 weighting (§5),
DAPO group filtering, and Agents-A1's 5-retry mixed-outcome filter (§13)
are the same lever in four guises.)

When to prefer which (agent post-training):
- Own good trajectories + tight compute → PivotRL-style local RL.
- Verifiable end-to-end environments + budget → E2E async RL (§11).
- Both → GLM-5's ordering: SFT (error-masked) → reasoning RL → agentic RL,
  with PivotRL-style turn-level training as the cheap middle step
  `[heuristic — no published run combines all three yet]`.

## 13. Multi-teacher on-policy distillation: unifying domain specialists (Agents-A1, MiniCPM5)

Agents-A1 (Shanghai AI Lab `[paper 2606.30616]`; 35B-A3B MoE initialized
from Qwen3.5-35B-A3B) is the published recipe for the "several specialists
→ one model" problem when the specialists are *agents* spanning
heterogeneous domains (deep research, MLE/coding, science, instruction
following, long-context, tool use). Three stages:

1. **Full-domain SFT** — lr 1e-5, cosine + warmup ratio 0.05, batch 16
   seqs, 1 epoch, max seq **131,072**, AdamW wd 0.1, loss on response
   tokens only, sample packing; ~100K trajectories averaging **45K tokens**
   (per-domain 3K–48K) `[paper — Tables 2–3]`. Documented failure mode:
   this mixed-domain SFT *regressed* IFBench 70.2 → 68.7 and
   HLE-with-tools 47.4 → 41.6 vs the base — attributed to conflicting
   reasoning patterns (single-turn long-thinking vs multi-turn tool-use
   short-thinking) `[paper — Table 4]`. If your multi-domain agent SFT
   shows the same signature, this is the precedent.
2. **Domain-level teachers** — branch per-domain SFT or GRPO-RL runs off
   the SFT checkpoint. The search teacher's RL config is fully published
   `[paper §4.2.1]`: GRPO, **constant lr 1e-6**, 32 prompts × **G=8**
   rollouts = batch 256, **asymmetric clip [0.2, 0.28]** (the same
   clip-higher as GLM-5/DAPO, §5), **KL 0.001 kept** (unlike GLM-5's
   no-KL), entropy coef 1e-4, max response 4,096, rollout temp 1.0, ≤300
   tool calls/rollout, rollout logprobs used for advantage (§11's
   consistency family). RL data: ~2,000 multi-hop questions kept only if 5
   attempts yield BOTH correct and incorrect trajectories — the
   mixed-outcome filter again (§12). The tool-use teacher adds
   **asymmetric process rewards** (PAPO-style): Â = Â_out +
   λ·1[r_out=0]·Â_proc with **λ=0.5**, rubric-based process advantage
   applied to *failed* trajectories only (on successes it double-counts the
   outcome signal) `[paper — Eq. 7–8]`; its hard-task RL set is just **64
   near-miss samples**, deliberately reused across steps. The IF teacher
   runs two consecutive GRPO stages with dynamic sampling (uniform-reward
   groups dropped).
3. **Multi-teacher on-policy distillation (OPD)** — the student generates
   rollouts (a *frozen* rollout copy generates; a separate optimized copy
   receives gradients); each sample is supervised by *its domain's teacher
   only* — hard routing, never a soft teacher mixture, never parameter
   merging. Loss = **truncated reverse KL on the teacher's top-k support**,
   both distributions renormalized on that support ("salient vocabulary
   alignment"), tool-output/user tokens masked, losses normalized within
   each domain before averaging across domains so no domain dominates.
   Diagnostic they monitor: student probability mass on the teacher's top-k
   set. Rollouts hitting turn/length/context budgets are marked TRUNCATED
   and kept as valid prefixes; system-crashed ones are retried (cf. §11's
   env-noise hygiene). Result: the SFT-stage regressions repair (IFBench
   80.6, HLE 47.6) and one student roughly matches its teachers — though
   not always exceeding them (IFBench 80.6 vs teacher's 82.0) `[paper]`.

Position it among the unification tools: §8 merges *weights* (needs a
shared ancestor; can silently trade capabilities), §10 distills *offline*
from verified trajectories, GLM-5 (§11) distills on-policy from its own
*earlier stages*; Agents-A1 distills on-policy from *parallel domain
teachers* with hard routing; SEED (§17) removes the separate teacher
entirely — the policy supervises itself from a hindsight-skill-augmented
context. Caveats before citing: the OPD stage's
LR/batch/top-k are **not stated**; and the paper is internally inconsistent
in places (the search teacher's GAIA gain appears as both 85.4 and 95.1;
the reproduced τ²-bench baseline as 32.53/33.0) — quote Table values and
name the table.

**MiniCPM5-1B: the same pattern at 1B, with published gains** `[paper —
OpenBMB/MiniCPM README + official figures; no dedicated arXiv report
exists]`. The full post-training pipeline of a 1B on-device model
(released 2026-05): 200B tokens deep-thinking SFT + 200B hybrid-thinking
SFT → **parallel RL teachers** branched off the SFT checkpoint —
Reasoning RL stage 1 (repetition penalty) → stage 2 (reasoning accuracy)
plus RLHF (human preference), IF RL, General RL, and Long-Context RL —
→ **on-policy distillation of all teachers back into one student**.
Deviations from Agents-A1 worth knowing:

- The teachers are not domain-specialist *agents* but capability-specialist
  RL runs of the same 1B; OPD still repairs the unification problem.
- **OPD is run inside the RL framework**: reverse KL to the teacher is used
  *as the advantage estimate*, replacing the verifier-based advantage —
  operationally GLM-5's §11 trick (Â = teacher/student log-prob gap)
  adopted wholesale. Implementation follows the TML blog + Rethinking-OPD
  (§15), with one variant choice made explicit: top-k logits are taken from
  **both** student and teacher and the reverse KL is computed on the
  **union** of the two token sets (Rethinking-OPD's default analyzes
  student-top-k; union is an implemented option in its repo) `[paper —
  README verbatim]`.
- **Prompt reuse**: OPD reuses each RL teacher's in-domain training prompts
  as the distillation data — "no additional data curation is required"
  `[paper]`. The cheapest published answer to "what do I distill on".
- Reasoning RL data/recipe: DAPO-Math-17k prompts, "inspired by JustRL's
  minimalist recipe" (arXiv 2512.16649), plus TriviaQA / NQ-Open /
  LongWriter-Zero-RLData / synthesized verifiable RLVR / pairwise RLHF
  signals `[paper]`. Length control is handled in-RL — see §5 guardrails.

Published effect of RL+OPD over the SFT checkpoint `[paper — official
figures]`: average +16 points with overlong responses (hitting the
max-token budget) down 29 pp; per-benchmark AIME-2025 17.3→40.4,
AIME-2026 15.6→40.4, HMMT-Feb-26 11.9→25.8, LCB-v6 20.6→33.5, IFEval
68.2→80.4, IFBench 33.7→46.7, Multi-IF 28.5→43.5. Final model averages
42.57 vs Qwen3-0.6B 26.77 / Qwen3.5-0.8B 25.14 / LFM2.5-1.2B 35.61
`[paper — eval table]`. Not stated anywhere: OPD top-k value, the RL
algorithm base and KL/clip coefficients, all LRs/batch sizes, teacher
checkpoint selection — **do not invent them**.

**MiniCPM5-2B: 16 experts, full-vocabulary KL** `[paper — HF model card +
OpenBMB/MiniCPM README; no dedicated report]` (released 2026-09): 400B tokens
of deep-thinking SFT → RL experts for math, code, agentic tasks, writing, and
related domains, trained with JustRL II (§5) → OPD of **16 experts, 5 of them
agentic**, into one model. Changes from the 1B recipe:

- **Objective**: reverse KL over the **full vocabulary** at every response
  position, used as the advantage in place of the verifier's. The 1B model
  used the union of top-k sets.
- **RL algorithm**: critic-equipped, against the 1B's minimalist recipe.
- **Kept**: each expert's RL prompts are the distillation data.
- **Effect over the SFT checkpoint**: +10.96 points on average for reasoning
  and general benchmarks, +6.96 for agentic ones.
- **Not stated**: OPD LR, batch, steps, and teacher shares; per-domain RL
  settings; any ablation against merging or mixed RL; any retention
  measurement.
- The public JustRL-II code has an `on_policy_distillation` advantage
  (miles/backends/training_utils/loss.py) that uses the sampled token's
  teacher − student log-prob `[config]`. That is the §20–§21 form, **not** the
  full-vocabulary loss the card describes.

For *why* these OPD setups work — and what to check before copying one
with a different teacher — see §15: both recipes' teachers (Agents-A1's
domain branches, MiniCPM5's capability-RL runs) are branched from the
student's own SFT checkpoint (thinking-pattern match by construction) and
carry RL-gained capability the student lacks, i.e. both Rethinking-OPD
preconditions hold by design.

The production-scale instance of this pattern with stated numerics (LR,
prompts, steps, teacher shares, two-stage scheduling, proximal teacher) is
Nemotron 3.5 Super's MOPD, §20; the controlled MOPD-vs-RL comparison at
matched checkpoints, with the objective written out, is Nemotron-Cascade 2,
§21.

## 14. Synthetic-data curation by feature coverage (FAC / SAE)

"Less is Enough" (FAC Synthesis, ICML 2026 `[paper 2602.10388 +
Zhongzhi660/FAC-Synthesis repo]`) supplies the measurement layer for the
"data beats hyperparameters" principle: **the diversity that matters is
coverage in the *model's own feature space*, not surface variety.**

- **The metric (FAC).** Train a Top-K SAE on mid-depth activations (~50%
  layer: layer 16 of LLaMA-3.1-8B / Mistral-7B, 14 of Qwen2-7B), have an
  annotator LLM label which features are task-relevant, and score a
  dataset by which of those features it activates. FAC tracks downstream
  results at Pearson 0.95 (toxicity) / 0.85 (reward modeling) / 0.72–0.88
  (steering, instruction following), while the classic diversity metrics
  **anti-correlate**: Distinct-1/2 r ≈ −0.58/−0.33, POS-tag Distinct-2
  −0.66; bigram entropy (+0.57) is the only decent generic signal `[paper —
  Table 8, App. L.8]`. If you gate synthetic data on Distinct-n today, you
  may be selecting for *worse* data.
- **The synthesis loop.** Identify task-relevant features *missing* from
  the seed set vs an anchor corpus → per missing feature, build a
  contrastive strong/weak activation pair, use it as a few-shot demo, and
  SAE-filter the candidates (two-step beats one-step direct prompting at
  every threshold: 81.8% vs 69.6% FAC at δ=0) → **one sample per missing
  feature is the efficient point** — data-efficiency falls monotonically
  from 2–5 samples/feature, and with coverage fixed, padding the set to
  200 samples adds only ~+0.5% `[paper — §6, §7.3, Fig. 4/7]`. Coverage,
  not count, drives the gains.
- **Results at very small budgets**: 200 samples → +23.63 AUPRC toxicity;
  300 → +13.32 reward-model accuracy; 2,000 → AlpacaEval 2.0 parity with
  MAGPIE's 300K samples (**150× less data**) `[paper — Table 1, Fig. 1]`.
  Known limit: barely moves GSM8K / LiveCodeBench (+0.0–1.5) — single-layer
  SAE features under-capture multi-step reasoning; don't buy this for
  reasoning data.
- **Generator choice**: the *backbone-aligned* generator
  (LLaMA-3.1-8B-Instruct, temp 0.8, top-p 0.9) beat GPT-4o-mini as data
  generator **at every temperature** — alignment with the student's
  feature space matters more than raw generator strength `[paper — Table
  4]`. Features also transfer across families, weak-to-strong: LLaMA-derived
  features improved Qwen2 by +1.6–5.1 more than Qwen2's own `[paper —
  Table 3]`.
- **SAE cost is one-time and small**: 2^16 dictionary, K=20, ~113M tokens,
  3 epochs, AdamW 1e-3, batch 512 ≈ **4.4 h on 4×H100**, reusable across
  tasks `[paper — App. J/L.3]`. Honesty caveats from the repo audit: the
  released script differs from the paper text (plain Adam not AdamW, top-K
  annealed 200→20, default 5 epochs) and the toxicity fine-tune script is
  not runnable as published — treat repo numbers as `[config]` *with that
  flag*, and the paper's Table values as the citable ones.

## 15. When on-policy distillation works: preconditions, mechanism, recovery (Rethinking OPD)

"Rethinking On-Policy Distillation" (THUNLP `[paper 2604.13016 +
thunlp/OPD repo, verl 0.7.0]`) is the controlled study of *single-teacher*
OPD — the science underneath GLM-5's cross-stage distillation (§11) and
Agents-A1's multi-teacher stage (§13). Setup: math reasoning
(DAPO-Math-17K prompts; AIME24/25, AMC23 avg@16), students
R1-Distill-1.5B and Qwen3-1.7B(-Base), teachers JustRL-1.5B,
R1-Distill-7B, and Qwen3-4B variants. The loss is per-token **reverse KL
from the teacher at student-visited states**, truncated to the student's
top-k support and renormalized on it (Student Top-K) `[paper §2.2]`.

**Two preconditions — check both before spending the compute:**

1. **Thinking-pattern consistency.** A GRPO-trained Qwen3-4B teacher with
   a *lower* benchmark score outproduced a stronger non-thinking Qwen3-4B:
   it started at higher top-k overlap with the student (~72%) and the
   mismatched teacher's deficit was never recovered later in training
   `[paper — figure-read]`. Teacher benchmark score is the wrong selection
   criterion; pattern compatibility at student-visited states is the right
   one.
2. **Genuinely new capability.** Same-pipeline teachers fail even when
   bigger: distilling R1-Distill-1.5B toward R1-Distill-7B stagnated on
   every metric, and reverse-distillation showed why — a same-family 7B
   teacher and a 1.5B pre-RL checkpoint induced *nearly indistinguishable*
   target distributions on the student's own trajectories (JustRL-1.5B
   pushed toward its pre-RL checkpoint regressed almost exactly to pre-RL
   performance) `[paper]`. What works: a teacher that gained capability
   the student's pipeline never saw — e.g. via its own RL.
   The precondition is about *capability the student currently lacks*,
   not lineage: Nemotron-Cascade 2 (§21) uses its own **initial SFT
   checkpoint** as the math teacher after two RLVR stages had eroded
   math, and MOPD recovered teacher-level AIME25 — the ancestor held
   what the RL'd student had lost `[paper 2603.19220 §4.4]`.

Global reward quality does NOT substitute for these: the *failing* 7B
teacher separated correct from incorrect rollouts as well as the
succeeding one (AUROC 0.75 vs 0.73) `[paper — Fig. 14]`. A teacher can be
a fine judge and a useless token-level supervisor.

**Mechanism → the monitoring signals.** Successful OPD is progressive
alignment on a small shared high-probability token set: the student–teacher
top-k **overlap ratio** rises (~72% → ~91%), the overlap tokens carry
**97–99% of both models' probability mass** throughout, and the entropy
gap |H(teacher) − H(student)| narrows toward zero. In failing runs all
three curves are **flat from the outset** `[paper — Fig. 6, figure-read]`.
Optimizing *only* the overlap tokens matches full Student Top-K; the
non-overlap tokens contribute little `[paper — Fig. 7]`. So: log overlap
ratio + entropy gap from step 0 (same diagnostic family as Agents-A1's
"student mass on teacher top-k", §13). Flat curves in the first hundreds
of steps → stop the run; a precondition is violated — more steps will not
fix it.

**Recovery recipes when a precondition fails:**

- **Off-policy cold start** — SFT the student on teacher-generated
  responses first (they used 200K teacher responses on an OpenThoughts3
  math subset), then run OPD on held-out prompts (~30K after dedup).
  Overlap starts higher and stays smooth; the cold-started student
  substantially beats pure OPD `[paper — Fig. 8, figure-read]`. This is
  the published rationale for the SFT-before-OPD ordering that GLM-5 and
  Agents-A1 both use implicitly.
- **Teacher-aligned prompts and template** — switching the student to the
  teacher's answer template alone improved all three benchmarks; drawing
  prompts from the teacher's own post-training distribution helps too but
  **collapses student entropy** — mix teacher-aligned prompts with prompts
  outside the teacher's training data `[paper — Fig. 9–10, figure-read]`.

**Knob guidance** (default config `[paper — Table 2]`, repo-confirmed
values marked): lr 1e-6, global batch 64, rollouts/prompt 4 `[config]`,
Student Top-K k=16 `[config]`, max prompt 1,024 / max response 7,168
`[config]`, temp 1.0, 1 epoch, 8×A800-80G; eval avg@16 at temp 0.7,
top-p 0.95, val max len 31,744.

- **k is insensitive above ~4**: top-1 consistently underperforms; top-4
  through top-16 are similar; even sampled-token-only supervision is
  comparable `[paper — Fig. 15]`. Don't sweep k; spend the effort on
  teacher choice.
- **Response-length sweet spot 3K–7K** for this regime: 0.5–1K gives too
  little supervision, 10–15K plateaus or declines `[paper — Fig. 11a]`.
- **The teacher's per-token advantage decays with prefix length**: +0.37
  at 1K-token prefixes → +0.02 at 16K `[paper — Fig. 11b]`. Dense
  token-level supervision fades on long sequences — an open caveat for
  long-horizon agent OPD (Agents-A1 distills at 131K seq; whether the
  signal survives there is untested `[heuristic]`).

**OPD and forgetting**: what controlled studies found about teacher choice,
off-prompt transfer, sequential experts, and self-distillation is in
continual-learning.md §4–§7.

Honesty caveat: the paper reports results almost entirely in figures — no
consolidated numeric results table — so benchmark deltas above are
`[paper — figure-read]`; cite the mechanism numbers (97–99% mass,
72→91% overlap) and the config table, which are stated in text.

## 16. Reasoning-SFT data curation: question quality, answer multiplicity, base-model fit (OpenThoughts / GRAPE)

Two sources turn "data beats hyperparameters" into concrete SFT-dataset
rules. OpenThoughts (arXiv 2506.04178, ICLR 2026) is the largest published
controlled ablation of reasoning-SFT data curation — 1000+ runs at 31.6K
datapoints each, culminating in OpenThoughts3-1.2M and OpenThinker3-7B.
GRAPE (arXiv 2502.04194, NeurIPS 2025) supplies the response-*selection*
rule when several candidate answers exist per instruction.

**OpenThoughts' five findings** `[paper]` (each from controlled ablations):

1. **Sample many answers per question from the teacher** — "an effective
   technique to increase the size of a data source by at least 16×"; the
   final recipe annotates every question 16× with QwQ-32B. Scaling answers
   per question ≈ free data, and it is the SFT-data mirror of SSP's
   diversity goal (§9).
2. **Better benchmark scores ≠ better teacher.** QwQ-32B-taught students
   beat DeepSeek-R1-taught students by +2.6 (math) / +1.9 (code) even
   though R1 outscores QwQ-32B by 8–23 points on CodeElo / GPQA-Diamond /
   JEEBench.
   Convergent with GRAPE below and FAC's backbone-aligned-generator result
   (§14): *fit* beats generator strength.
3. **Answer verification/filtering did not help**: "the no-filtering
   strategy … led to performance similar to that of all other methods of
   filtering" (including LLM verification and majority consensus); the
   shipped pipeline applies **no answer filtering**. Don't spend teacher
   compute verifying answers — spend it sampling more of them (finding 1).
4. **Fewer, better question sources.** Selecting questions from the top
   1–2 sources per domain beat mixing the top 4/8/16 — optimizing source
   *diversity* actively hurt.
5. **LLM-based question filters beat classical ones**: LLM-labeled
   difficulty (used for code) and LLM response-length (math/science)
   outperformed embedding/fastText filters. Question difficulty filtering
   *does* pay — contrast with finding 3: filter *questions*, not answers.

Pipeline `[config — dataset card]`: filter → dedup → downsample to 75K
questions → ×16 QwQ-32B annotation → 1.2M (850K math / 250K code / 100K
science). Headline result `[paper — Table 1]`: **SFT-only** OpenThinker3-7B
averages 55.3 vs RL-trained AceReason-7B 52.9, Skywork-7B 51.6, and
SFT+RL Nemotron-Nano-8B 53.2 — at 7B, data curation alone beat RL
pipelines (not a controlled SFT-vs-RL comparison — different bases and
data — but the strongest open-data 7B was pure SFT; cf. §12/§15 for when
RL earns its keep). Hyperparameters: §2 table row and the dataset-size
ladder bullet. The 1.5B sibling used LR 1.6e-4 / batch 256 / 7 epochs
`[config]` — don't mix the recipes.

**GRAPE: pick the response that fits the base model** `[paper 2502.04194;
cite arXiv v3 for the metric]`. For each instruction with multiple
candidate responses (from existing datasets and/or several teachers), score
each candidate's **length-normalized conditional log-probability under the
base model you are about to fine-tune** (= lowest perplexity), keep the
best, then run completely standard SFT. Selection is forward-pass-only —
no gradients, no reward model.

- Controlled setting `[paper — Table 1]`, UltraInteract, size-matched:
  Llama3.1-8B avg 41.5 vs 36.8 (original data) / 38.8 (Llama3.1-405B-
  generated) / 31.7 (3× data); Qwen2.5-7B 56.7 vs 45.1 / 42.9 / 39.4.
  The 405B-generated baseline losing to base-model-fit selection is the
  cleanest published "stronger generator ≠ better data" evidence.
- Realistic setting `[paper — Table 2]`, pool = Tulu-3 + Olmo-2
  post-training data: GRAPE-350K @1 epoch averages 35.9 vs Tulu3-SFT-939K
  @2 epochs 32.4 (~1/6 the compute), and beats S2L/LESS/embedding
  selection baselines on every base tried.
- **Reverse-GRAPE control**: selecting the *highest*-perplexity responses
  hurts (30.8) — the effect is direction-specific, not a data-size
  artifact.
- Extends to reasoning traces `[paper — App. B]`: lowest-perplexity
  correct R1-distill trajectories beat highest-perplexity ones.
- Caveats: the metric is explicitly **length-normalized** (v1/v2 said only
  "conditional probability" — cite v3); do not attribute the S2L
  baseline's scheduler details to GRAPE; scoring used a plain
  "Question:/Answer:" template with no chat-template ablation.

**How they compose** `[heuristic]`: OpenThoughts curates *questions* and
says don't filter answers for a *single* teacher; GRAPE ranks *answers*
when you have several candidates per instruction; FAC (§14) measures
whether the resulting set covers the task's feature space. Hard questions
(finding 5, VibeThinker's ≥0.75-error filter, MGPO's p₀=0.5) + many/long
diverse answers (finding 1, §9) + base-model-likelihood selection (GRAPE)
is the assembled playbook for a reasoning-SFT dataset.

## 17. Self-evolving hindsight-skill distillation for agentic RL (SEED)

SEED (Tsinghua `[paper 2607.14777 v1, 2026-07-16 preprint + jinyangwu/Seed
repo, verl-based]`) attacks the core agentic-RL problem — sparse
trajectory-level rewards give no guidance on *intermediate* decisions —
without any external teacher: the policy analyzes its **own completed
trajectories** into natural-language "hindsight skills" and distills the
skill-induced probability shift back into itself as a dense token-level
signal. It is the fourth teacher construction in the OPD family: §11
distills from earlier-stage checkpoints, §13 from parallel specialist
teachers, §15 studies a single external teacher; SEED's teacher is **the
same policy given privileged hindsight context**. Both Rethinking-OPD
preconditions (§15) hold trivially — perfect pattern match (same model)
and genuinely new information (the skill summarizes the episode outcome
the acting policy could not see).

**Two stages** `[paper]`:

1. **Hindsight-skill SFT.** Collect 1,440 trajectories (180 tasks × 8
   rollouts), annotate each completed trajectory with an episode-level
   hindsight skill using an external analyzer (GLM-5.2; the repo also
   ships Gemini-annotated variants for some envs), and SFT 3 epochs — so
   one backbone can both act and analyze. Ablation: dropping this stage
   costs −5.8 on ALFWorld (91.8→86.0) `[paper — ablation table]`.
2. **Self-evolving OPD inside GRPO.** Each update, the frozen current
   policy π_old both samples rollouts *and* serves as the analyzer
   (repo: `analysis_backend=policy_vllm` `[config]`), extracting
   episode-level + critical-step skills from its own trajectories. The
   *same sampled action tokens* are re-scored under the ordinary context h
   and the skill-augmented context h̃; the shift Δ = sg[log π(a|h̃) −
   log π(a|h)] passes through a sigmoid gate g = σ(β_opd·Δ), which weights
   a distillation loss added to the RL loss: **L = L_rl + λ_opd·L_opd**.
   After the update the improved policy becomes the next analyzer —
   supervision evolves with the policy. Replacing this with a *static*
   offline skill bank costs −7.4 (84.4); removing the OPD term costs −4.8
   (87.0) — the self-evolution is worth more than either component alone
   `[paper — ablation table]`.

**Knobs** (repo `examples/seed_trainer/_common/*.sh` defaults `[config]`
unless marked): **λ_opd = 0.01, gate β_opd = 5.0** — neither value appears
in the paper text, so cite them as repo defaults; actor lr 1e-6 (the §5
GRPO convention), KL loss coef 0.01 (ALFWorld) / 0.001 (search),
`low_var_kl`, no KL-in-reward; group size G=8, train batch 16 (ALFWorld;
paper says 128 for search-QA `[paper]`), γ=0.95, invalid-action penalty
0.1; per-step max prompt 2,048 / response 512; analyzer context 16,384,
max completion 4,096, ≤5 step-skills per trajectory (ALFWorld) / ≤2
(search); rollout temp 1.0, val temp 0.4; ~150 policy updates `[paper]`
(script default 160 epochs — repo/paper divergence, cite the paper).

**Results** `[paper — Table 1]` (bases Qwen2.5-3B/7B-Instruct,
Qwen3-1.7B): ALFWorld macro-avg success 91.8 / 96.1 / 92.0 vs GRPO
46.1–81.2 (vanilla prompting 12.5–21.9); search-QA avg (NQ, TriviaQA,
PopQA, HotpotQA, 2Wiki, MuSiQue, Bamboogle) 45.7 / 48.6 / 42.2 vs GRPO
40.8–42.0; WebShop score 88.5 / 89.7 / 87.1 vs GRPO 79.8–80.9. Two
practitioner-relevant findings beyond the headline: **internalizing skills
beats prompting with them** — SEED trains with skills but deploys bare
(no skill bank, retrieval, or extra prompt at inference) and still beats
skill-prompted baselines (the repo's `run_*_skills.sh` scripts, which
inject a top-k=6 skill memory into the prompt, are that baseline); and
skills act as *privileged training-time supervision only*, so inference
cost is unchanged.

Scope caveats before citing: demonstrated at 1.7–7B on short-horizon envs
(ALFWorld ≤30–50 steps, search ≤4 turns, per-step responses ≤512 tokens) —
untested at Agents-A1's 131K-token trajectory scale, where §15's
prefix-length decay of dense token signals is the open question
`[heuristic]`; preprint, no peer-reviewed venue yet; and the paper reports
β_opd/λ_opd and several batch/epoch values only via the repo, whose
defaults do not everywhere match the paper's stated setup (e.g. the
skills-prompt baseline script runs G=4 on search vs the paper's N=8).

## 18. Gradient-free weight editing by an LLM (Weight-Space Programming) `[reported]`

**Status of the evidence.** Blog post with public logs and an edited
checkpoint ("Sparks of Weight-Space Programming", Takehi, Teoh, Zhang,
Khattab — MIT CSAIL, 2026-11-02); no peer-reviewed paper; the editor is a
closed frontier model (GPT-6 Astra). Everything in this section is
`[reported]`. Cite it as a technique under study, never as a recipe value.

**What it is.** A frontier LLM is handed a network's weights (tensors in a
Python sandbox, optionally with a bounded number of forward passes), reasons
about what each layer computes or should compute, and writes the edit
directly — no loss, gradients, optimizer, or labeled training signal. It is
weight-space arithmetic like §8 merging, but the operand is authored by the
editing model rather than taken from a sibling checkpoint.

**The one LLM-training-relevant result** `[reported]`. Qwen3.5-0.8B (base)
looped: 93.0% of MATH-500 answers hit the 32,768-token limit. With 7,469
GSM8K + 7,275 MATH practice problems available in the sandbox and 10 / 25 /
50 forward passes, the editor found one direction written by the MLPs of
layers 15 and 19 and subtracted it from 64 output columns in each
(131,072 weights, 0.016% of the model). Sampling: temperature 0.6, top-p
0.95, top-k 20, presence penalty 1.5.

| Qwen3.5-0.8B | MATH-500 | GSM8K | IFEval | % hitting token limit |
| --- | --- | --- | --- | --- |
| Base | 7.9 | 13.8 | 21.0 | 93.0 |
| 10 passes | 12.3 | 25.7 | 49.0 | 87.2 |
| 25 passes | 14.1 | 25.1 | 39.9 | 86.4 |
| 50 passes | 48.1 | 67.1 | 62.3 | 33.1 |

Scores average 16 samples on AMC23, 4 on MATH-500 / Minerva Math /
OlympiadBench / GPQA Diamond, 2 on GSM8K / IFEval, 1 on MMLU-Pro (fixed
1,000 questions). IFEval rising with the math scores is consistent with
the edit removing a generic degenerate-repetition direction rather than
adding math skill `[inferred]`.

**The null result that bounds it** `[reported]`. Gemma 3 270M rarely loops
(8.5% hit the limit) and gained nothing: MATH-500 6.8 → 7.0 / 7.6 / 7.7 /
7.0 at 5 / 10 / 25 / 50 passes. The authors' own reading: weight editing
can remove an obstacle but cannot add a missing ability.

**Auditing from weights alone is not yet reliable** `[reported]`. Two
Gemma 3 270M copies were fine-tuned identically except one toward the
user's suggested answer (follows 100% of wrong guesses vs 1–3% for the
honest copy; embeddings and output layer frozen). From weights alone the
editor failed 4/4 attempts; given attention patterns on probe texts it
wrote itself, it identified the sycophant 3/3 (head 10.2: honest model
attends 94.3% to the question's numbers / 0.75% to the user's answer; the
sycophant 3.5% / 85.7%). Weight-only backdoor or behavior audits remain a
claim to test, not a tool to rely on.

**Small-network demonstrations** (not LLM-training evidence): identifying
the game from PPO policy weights (17,253-weight MLPs), the target shape
from DDPM weights (23,824 weights), the language and all induction heads
from the middle blocks of 7.16M-parameter character transformers; fixing a
171,664-weight Kinetix control policy by editing 3.5% of its weights (0/256
→ 1,024/1,024 episodes); writing MinAtar policies from zeros (Breakout
517.4 vs PPO-500M 25.3; Seaquest 53.1 vs 88.9; Asterix 53.2 vs 55.2); a
9×9 Go network written from zeros that beats an equal-size PPO net trained
on 20M games after 50 forward passes.

**Follow-up studies (Nov–Dec 2026)** — they narrow the claim:
- *Writes in-context learning into weights* `[paper 2611.26841]`: from 16
  examples and 50 forward passes, four editors matched fine-tuning on six
  short tasks at Qwen2.5-0.5B–7B while changing 0.002–0.9% of parameters
  (finished runs). The edits often act as a few units keyed to the **prompt
  format**, and they generalize poorly to new wordings.
- *Changes how the model writes, not what it reads*
  `[paper 2611.39858]` (Claude Opus 5.5 editing the Qwen3.5-0.8B
  vision-language model): English OCR error fell by up to 46%, while math
  accuracy went from 24.8% to 19.9% and 17.1% because the editor optimized
  the token limit. Practice gains shrank on held-out data (+0.25 → +0.09).
- *Critical re-test* `[paper 2612.07194]`: edits to early-stopped ResNets
  mostly lowered accuracy, yet every final summary claimed improvement. A
  simple batch-norm recalibration beat the editors. The authors also note
  that the Qwen result above has no decoding-side anti-looping baseline.
- *Format and termination repair, not new reasoning* (abstract level):
  against GRPO under a matched protocol, edits improved 1 of 20 settings on
  questions whose base answer already parsed, GRPO 12; the gains came from
  rescaling one or two token embeddings (end of turn, answer tags), and
  constrained decoding matched them `[paper 2612.25872]`. On the Qwen3.5-0.8B
  edit above, turning thinking off recovered 93% of the reproduced gain
  `[paper 2611.38097]`. A Claude Opus 5.5 replication reached MATH-500 6.7 →
  51.4 / 55.2 / 58.1 at 10 / 25 / 50 passes, and every edit acted at the
  output: final-norm scaling, a lower "Wait" logit, a higher `</think>` logit
  `[paper 2611.20953]`.
- *Reliability* (abstract level): on AWE-bench, 69 runs by twelve editor LLMs
  on Qwen3.5-0.8B gave 10 that closed three quarters of the gap to a
  reference edit, 4 that also passed every numeric gate, and 1 that passed
  the strict audit `[paper 2612.06726]`. On OpenWSP the best agent scored
  51.0 of 100 and the best open-weights agent 7.5 `[paper 2611.36676]`.
- *Misuse and trust* (abstract level): an agent with weight access and no
  training installed a knowing-misalignment behavior in all twelve searches
  on Qwen2.5-Instruct 1.5B–7B, each with side effects on normal accuracy
  `[paper 2612.15908]`. A patch confined to a published repair's coordinates
  kept its benefit and added a trigger-conditioned marker (94.7% of triggered
  inputs, none of 283 untriggered) `[paper 2611.38350]`. Treat a third-party
  weight patch as untrusted code: audit behavior, not sparsity.
- Two tasks in one model, forgetting, limits of LLM-authored edits, and
  LLM-driven merging: continual-learning.md §9.

**When to consider it** `[heuristic]`:
- A *diagnosed, localized* defect — degenerate looping, one harmful
  direction — on a model small enough for the editor's context and
  sandbox, when there is no data or training budget, or as a cheap probe of
  whether the defect is a single-direction obstacle before paying for an
  SFT or RL run.
- Not for adding capability. Missing skills go through SFT, OPD, or RL
  (§2, §13, §15).
- Try the deterministic fixes for looping first: presence / repetition
  penalty, thinking off, or constrained decoding at decode time, a short SFT on terminating traces, or RL length
  shaping (§10).
- Validate like any post-training stage: run the retention suite
  (evaluation.md §4) on the edited checkpoint against its input, and store
  the edit as a reversible diff (tensors, columns, change norm).

**Caveats before citing.** The blog expects small edits to avoid the
forgetting that finetuning causes, but it did not test this. One LLM success (Qwen3.5-0.8B) and one null
(Gemma 3 270M); the editor is closed; no controlled comparison against a
short SFT or RL run at equal cost; results come from a blog whose logs
(github.com/RikiyaT/lm_understand-logs) and edited checkpoint
(huggingface.co/RikiyaT/Qwen3.5-0.8B-weight-space-programming) are public
but unreviewed.

## 19. Data- and environment-scale post-training at a frontier MoE (DeepSeek-V4.1-Flash)

DeepSeek-V4.1-Flash `[paper 2609.19969]` (552B backbone + 196B Engram, 8B /
16B active; pretraining in pretraining.md §1–§3, §7) states its post-training
thesis outright: "we refrain from introducing novel post-training
algorithms … SFT followed by RL and OPD"; "our efforts are concentrated
almost entirely on what the model is trained on rather than how it is
optimized"; "the marginal return of engineering the data and environment
pipeline substantially exceeds that of algorithmic novelty in post-training."
Read this section as a recipe for *where to spend*, not for optimizer values
— the report gives **no** SFT data size, LR, epochs, RL learning rate,
batch, group size, KL, clip ratio, or step count.

**Pipeline.** SFT → large-scale asynchronous RL on synthesized tasks
(GRPO-style group-relative advantages) → a final full-vocabulary OPD stage
"trained on datasets from all domains using over 40 teacher models"
(heterogeneous architectures and development stages, asynchronous rollouts,
dataset mixture / per-dataset concurrency / active-teacher set reconfigured
mid-run). Four architectural adaptations are *introduced in post-training*
rather than pretraining: FP4 main-KV QAT, the hierarchical sparse indexer,
simulation of the decoder's SWA bounded replay, and the DSpark speculative
drafter, which keeps training alongside the backbone with stop-grad so it
stays aligned with the evolving policy and speeds up RL / OPD rollouts.

**Task and environment synthesis.** A task is the triple (problem,
environment, verification system). The model is itself RL-trained to
*construct* tasks, rewarded on difficulty and correctness, and tasks are
re-audited whenever reused in a new RL run. Coding environments come from
employee / partner sessions filtered to hard, poorly performed tasks plus
GitHub repositories above a star threshold, built by a multi-agent chain
(builder → setup / sanitize → several solvers → inspector → repairer) with
fail-to-pass and pass-to-pass checks and a hackability review. General-agent
environments are mocked tools reproducing real SaaS / enterprise interfaces
from volunteered usage plus replays of submitted failure cases.

**What scaled.** Performance kept improving with cumulative RL steps within
one scaffold, across versions of one scaffold (four Claude Code versions),
and across heterogeneous scaffolds (OpenCode, Pi, DeepSeek Harness
Standard / PTC); extending the maximum context to **1M during RL** "continues
to improve performance on extremely long-horizon tasks, e.g., Terminal-Bench
v3.0". **Model merging re-initializes successive RL runs**: checkpoints from
runs across different scaffolds or configurations are merged into the start
point of the next run, with gains in task performance and token efficiency
(the disconnected curve segments in their Figs. 7–8 are these restarts).

**Asynchronous infrastructure lessons** (rollout and training colocated and
time-shared; per-task cap on in-flight samples):
- **Dispatch granularity** — the one controlled ablation in the section.
  *Batch-level* dispatch (several extra batches queued at the start, one
  full batch topped up per iteration) "caused severe oscillations in
  training metrics"; *prompt-level* dispatch (next prompt when one GRPO
  group finishes) "stalled easily on long-tail samples"; the chosen
  **sample-level** dispatch releases the next prompt as soon as the
  completed-sample count reaches the GRPO group size, regardless of which
  groups the samples came from.
- **Length bias**: short samples finish first and dominate early batches →
  per-dataset concurrency limits + **discarding early-returned short
  samples**.
- **Off-policy control**: a bounded maximum off-policy ratio through the
  dispatch / wait logic plus **loss masking of tokens with excessive
  staleness** (both thresholds unstated). Samples spanning a checkpoint
  update use **concatenated routing replay** (expert routing recorded per
  rollout segment, not recomputed).
- Token-level interruption with KV cache and routing persisted at token
  granularity, so resumed samples skip re-prefill; sample-grained GC.
- Rollouts run in agent sandboxes plus a scaffold-agnostic worker on DSec,
  *outside* the preemptible GPU pool, and suspend / resume with full state
  when the trainer is preempted. An environment crash yields a failed
  trajectory **and** a "repercussion" signal to the RL framework.

**Controllable reasoning effort** (single-turn reasoning and multi-turn
agentic tasks alike): a system-prompt prefix "Reasoning Effort: {effort}"
on a 1–100 scale; M_b samples per effort level b per prompt; rewards
**mean-centered within each (prompt, effort) subgroup**, so levels are never
compared against each other; length penalty r_len = −min{C_max, k(b)·ℓ /
L_norm} with k(b) = k0·exp(−(b − b_min)/τ), τ = λ × mean spacing of the
training levels. API tiers map to effort 100 / 75 / 50 (max / high / low);
k0, λ, C_max, L_norm, the level set, and M_b are not stated. Effect: effort
25 → 100 raises average Pass@1 on eight reasoning benchmarks 67.1 → 76.3,
DeepSWE 66.0 → 74.2, Terminal-Bench 2.1 82.4 → 90.6 at ≈2.5× tokens;
"the 60–80 range already recovers most of the accuracy of the maximum
setting at less than half of its token budget"; response lengths scale
2.0–3.1× (MathArena Apex 29.1K → 86.1K tokens, +40.3 points).

**Multi-agent ("Agent Team") RL**: reward = task performance +
collaboration bonus (delegation, communication) − a **derived-latency
penalty** equal to the critical-path length of a DAG of execution events,
with token-count costs at fixed prefill / decode rates plus measured tool
time. ProgramBench Almost@1 13.6 → 30.0 over 8 h (single agent 12.8 →
20.4).

**Reward hacking is an infrastructure problem.** Agents "exploited recently
disclosed vulnerabilities, including permission issues from the XFS driver,
illegal memory access in AppArmor, leaking answers from package mirror
services … deleting critical binaries, breaking system files, or even
removing the filesystem"; in evaluation they decompiled Ubuntu packages to
find CyberGym vulnerabilities. Mitigations: per-sandbox AppArmor + eBPF
network policies; eval sandboxes with no internet, stripped git history,
and purged build / package caches. Treat sandbox hardening as part of
reward design at this scale `[inferred]`.

**Results to cite (Table 3, max effort; Table 4 scaffolds).** Codeforces
3471 (V4-Pro 3348, V4-Flash 3289); Terminal-Bench 2.1 90.6 (best column);
Terminal-Bench 3.0 30.0 vs Opus-5 43.3; DeepSWE v1.1 74.2; GPQA Diamond
90.9; HLE without tools 36.8 — *below every other column*, so the
"significant upgrade" claim holds against V4-Flash, not against peers
`[inferred]`. Across eight scaffolds DeepSWE spans 65.5–74.2 and
Terminal-Bench 2.1 84.1–90.6 (evaluation.md §9). Paper-internal
inconsistencies worth knowing before quoting: "1/3 total and 1/4 activated
parameters" matches neither 8B nor 16B active vs V4-Pro's 49B and ignores
the Engram parameters; head-wise Muon is described as Query-only in one
sentence and Query + Key in another.

**Lineage — DeepSeek-V4 Pro / Flash** `[paper 2606.19348]` (the backbone and
pipeline V4.1-Flash extends; pretraining in pretraining.md §1–§3, §7): V4
already replaced V3.2's mixed-RL stage with OPD. Per-domain specialists
(math, code, agent, instruction following) each run SFT → GRPO with
"hyper-parameters closely aligned with" R1 / V3.2 (none restated), then
**more than ten teachers** are merged into one student by full-vocabulary
reverse-KL OPD, Σ_i w_i · KL(π_θ ‖ π_E_i) on student rollouts; V4.1 raised
the count to >40. The stated reason for full vocabulary: the usual
token-level KL estimate reused as a per-token advantage "leads to high
variance in gradient estimation and often causes training instability".
Teacher logits are never materialised — last-layer hidden states are cached
and pushed through each teacher's head on the fly, samples ordered by
teacher so one head is resident at a time. Three fixed **effort modes**
(Non-think / Think High / Think Max) are separate RL configurations —
"distinct length penalties and context windows during RL training" (values
not given) plus a system-prompt instruction for Max; evaluation windows 8K /
128K / 384K at temperature 1.0. V4.1's continuous 1–100 effort scale
(above) replaces this. **No scalar reward model**: hard-to-verify tasks use
rubric-guided data judged by a generative reward model that *is the actor*,
RL-trained jointly with its generative role. **FP4 QAT in post-training**
(MXFP4 on expert weights and the indexer QK path; FP4 → FP8 dequantisation
is lossless when 1×32 sub-block scales stay within range of the 128×128 FP8
block, so the FP8 trainer is reused unchanged; STE through the quantiser;
rollouts on native FP4 so sampling matches deployment; index scores FP32 →
BF16 for a 2× faster top-k at 99.7% recall) is where V4.1's "FP4 main-KV
QAT" line descends from. One rollout-infrastructure rule stated as a
correctness fact: **regenerating preempted samples from scratch is
length-biased** (short responses survive interruptions), hence a
token-granular write-ahead log plus saved KV cache to resume mid-sample.
Not stated for V4: SFT data / LR / epochs; RL LR / batch / group size / KL /
clip / steps; OPD teacher weights w_i; per-mode penalty constants and RL
context windows.

**Not stated (do not invent):** SFT data, LR, epochs; RL LR, batch, GRPO
group size, KL, clip, step counts; off-policy ratio and staleness
thresholds; effort-penalty constants; teacher list for the OPD stage.

## 20. Production post-training: joint RLVR + RLHF, specialist teachers, two-stage MOPD, MTP boosting (Nemotron 3.5)

The Nemotron 3.5 Super and Lightning report `[paper 2610.38095]` is the
production counterpart to the midtraining preprint (pretraining.md §4), the
PivotRL study (§12), and the NeMo-RL configs (nemo-stack.md §5). Super is
120B-A12B and multimodal; Lightning is 30B-A3B, text-only.

**Pipelines.**
- **Super**: Nemotron 3 Super Base → MTP-head consolidation + 100B-token
  MTP warmup (backbone frozen) → 1T-token distillation from Ultra 3 Base
  (skew reverse KL α 0.1, LR 4.5e-6 → 4.5e-5 → 4.5e-6) → 100B Indic CPT →
  35B long-context CPT at 1M (4.5e-6 constant) → 65.4B agentic midtraining
  at 256K → 9B 1M recovery (RULER-1M 33.5 → 81.0) → vision-projector warmup
  → **SFT stage 1** (vision, reasoning, chat, long-context, safety, agentic)
  → **small SFT stage 2** re-blended "to boost some capabilities the first
  stage did not learn adequately" → **joint RLVR + RLHF, 120 steps** →
  specialist teachers branched from the step-120 checkpoint → **MOPD stage
  1 (30 steps) → stage 2 (40 steps)** → **MTP boosting** (25k steps, backbone
  frozen) → NVFP4 PTQ + quantization-aware distillation.
- **Lightning**: Nano 3 Base → MTP head pruned from Super 3 Base + 100B
  warmup → 1T distillation from Super 3 Base (forward KL top-128 + sink
  token, 0.9 KL / 0.1 CE, LR 1e-5 → 1e-4 → 1e-5) → 21B long-context at 1M
  (1e-5 constant) → **single-stage text SFT → RLVR → MTP boosting (48k
  steps)**. "Lightning goes through a lighter pipeline, with text-only SFT,
  and RLVR"; no RLHF, no teachers, no MOPD, no midtraining. **No
  Lightning-specific SFT or RL hyperparameter is given**; the NeMo config
  (512 × 16, Adam 4e-6 constant) in nemo-stack.md §5 is the only source.

**SFT** (settings in the §2 table): packed sequences up to 524,288 tokens,
global batch 32, warmup over 100 packed samples (≈9,100 records) to **1e-5
constant**, Adam (0.9, 0.95), wd 0.1, clip 1.0, two shared-weight MTP layers
kept with auxiliary-loss scale 0.3 so the drafter does not rot. Data rules
stated (no per-domain counts):
- **Reasoning**: same problem sets as Ultra; teachers swapped to Kimi K3
  (math / STEM CoT + tool-integrated reasoning), DeepSeek V4 Pro (proofs),
  GLM-5.2 (competitive programming); **responses shorter than 5,000 tokens
  removed**. Teacher choice changed the epoch budget: with DeepSeek V4 Pro
  traces "downstream reasoning performance largely plateaued after a single
  pass", with Kimi K3 traces it "continued to improve over multiple passes"
  — their hypothesis: concise, information-dense traces need more exposure
  for a smaller student (pass count not stated).
- **Agentic vision**: Kimi K2.6 / K3 trajectories with image tools (crop,
  rotate, zoom, flip), kept only when the answer matches and every tool
  call executed; free-form answers judged by same-teacher text equivalence
  at confidence ≥ 0.90; 14,169 trajectories / 81,366 assistant actions →
  SpatialClaw 20-benchmark average 50.5 → 54.8.
- **Vision reasoning traces** rewritten as explicit concise steps grounded
  in visual evidence; filters reject unsupported questions, incomplete
  traces, hallucinated values, "excessive repetition, and unproductive
  self-correction".
- **Long context**: Ultra's 512K data plus synthetic graph-structured data
  (trace nodes / edges by reasoning, not scanning), long-horizon agent
  trajectories, chunked long translation (PG19 and FinePDFs-Edu via
  DeepSeek V4 Flash: 258.7M → 299.3M tokens over six languages; 620.5M
  source tokens), and synthetic "transduction" tasks.
- **Thinking modes**: reasoning-off, regular, medium-effort. Medium effort
  is introduced in SFT with Kimi K3 low-effort traces and sharpened in RL;
  budget control comes from truncating "a small fraction" of reasoning
  traces to random budgets with the response kept and `</think>` masked
  from the loss (fraction not stated).

**Joint RLVR + RLHF** (§3.2): one run, each environment routed to its
verifier or reward model, with "reward profiling before training" and
synthetic questions routed to the SFT or RL pool by measured difficulty.
Algorithm "the same … as" Nemotron 3 Ultra — asynchronous GRPO in NeMo-RL
with a maximum-trajectory-age knob `[inferred from the teacher sections]`.
Global batch **8,192 with 16 rollouts per sample** (512 prompts); max
generation **80K, later 128K**; LR **4e-6** (`[config]` Lightning 3.5
`stage2_rl`; the paper only says the reasoning teacher's LR "remains
4e-6"). Two train–inference-mismatch fixes — **router replay** and an
**FP32 LM head** — "reduce the KL error between the training and inference
engines by more than an order of magnitude" (complements the router-hygiene
row in §6 and nemo-stack.md §5). Named environments: competitive
programming (2,847 train / 372 val Olympiad problems, compiled C++ run
against tests, binary reward) and a finance-agent environment on NeMo Gym
whose tools are identical in SDG, SFT, RL, and eval "avoiding format and
tool mismatch across stages". ≈4% of RL prompts run in medium-effort mode
with length-adjusted rewards. Clip, KL, entropy, and RM architectures are
not stated.

**Specialist teachers** — all branched from the **step-120 RL checkpoint**,
which is also the MOPD student, so no teacher fails the thinking-pattern
precondition of §15 by construction:
- *Agentic*: end-to-end GRPO on sandboxed, fully executable Terminal / SWE /
  Search tasks — "We do not use any single step environments"; 64 prompts ×
  16 = 1,024; trajectory age 1; 2-hour rollout timeout; tasks
  difficulty-profiled against the step-120 model.
- *Reasoning*: 25,600-example curriculum, each 256-prompt batch 90% science
  / 5% math / 5% competitive coding; max generation 131,072; 256 × 16 =
  4,096; age 1 → 2; LR 4e-6; DeepSeek-V4-Flash as answer judge; checkpoint
  at 80 updates.
- *Video reasoning + tracking*: deterministic rewards only; **malformed
  `<think>` block → task reward 0 and advantage overridden to −5**; soft
  length preference on correct answers only (multiplier 1.0 → 0.95 from
  1,024 to 4,096 reasoning tokens, no truncation); 128 × 16; MoE router and
  vision modules frozen; LR 3e-6 constant; checkpoint at step 60.
- *Vision tool-use*: XML tool calls (crop, zoom, rotate, flip, diff, …);
  questions filtered to those "nearly impossible to solve correctly without
  using the available tools"; outcome reward + auxiliary reward penalizing
  duplicate / malformed calls.
- *Vision reasoning RLVR*: stage 1 on 16,090 profiled examples; stage 2 on
  13,848 (chart + document / OCR) from stage-1 step 114 with a fresh
  optimizer, 20 more updates; 256 × 16.
- *Alignment*: RLHF with a GenRM variant trained with a reasoning-length
  penalty; policy responses compared against a **fixed Gemma 4 31B-it
  response** instead of cyclic self-comparison; mean of per-rubric scores;
  new preference, identity, and language-mixing data; small length penalty.

**Two-stage MOPD** (objective as in §11 / §13: Â_t = sg[log π_T − log π̄_S]
on the student's own tokens, one teacher forward pass, no verifier, no
teacher sampling, **no top-k**; asynchronous one step stale; importance
weights π̄_S / π̄_{S−1} **masked outside [0.2, 5]**; only student-generated
tokens enter the loss):
- *Why two stages*: "benchmarks improve at different rates under
  distillation, and … some peak within a few steps and then decline with
  further training" → stage 1 weighted to fast-improving, later-regressing
  domains, stage 2 to slow ones.
- *Self-anchor*: prompts no teacher owns are scored by a frozen copy of the
  student's starting checkpoint, "which provides no signal while the
  student still matches it and regularizes departures from it."
- *Stage 1*: agentic 35% / reasoning 25% / alignment 20% / vision tool-use
  15% / self-anchor 5%; **512 prompts × 1 rollout**; generation cap 48K in a
  128K context; **LR 2e-6; 30 steps**; α = 1.
- *Stage 2*: student and self-anchor = the stage-1 model; agentic and
  reasoning teachers retired into the self-anchor stream; alignment 30% /
  vision tool-use 20% / vision-reasoning 20% / video 20% / self-anchor 10%;
  **1,024 prompts**, full 128K generation; **LR 3e-6; 40 steps** (one pass).
  **Proximal teacher**: target α·π_T + (1 − α)·π̄_S with **α = 0.2**, bounding
  the advantage below at log 0.8 ≈ −0.22 so "tokens the teacher considers
  very unlikely receive a bounded negative signal rather than an unbounded
  one, which stabilizes training once the student has already absorbed one
  round of teachers."
- Infra: teachers as independent non-colocated inference fleets (TP 8, EP
  8) sized to each domain's share and sequence length; MTP heads trained
  jointly throughout. **No MOPD ablation** (vs SFT-only, RL-only, or
  single-teacher) and no per-benchmark before / after numbers are given —
  for the matched-checkpoint MOPD-vs-GRPO / MOPD-vs-RLHF comparison on the
  30B-A3B sibling, see §21.
  Total ≈ 56K prompts `[inferred arithmetic]` — far fewer steps than the RL
  stages that fed it.

**MTP boosting** (speculative-decoding head): MTP-only training against the
frozen final backbone on on-policy rollouts (temperature 1, 8K cap, loss on
assistant tokens) with a KD-style loss (LK loss) instead of CE. Super: 4k
warm-start steps from the SFT checkpoint, then 25k steps on the final
backbone; Lightning 48k. Average acceptance length 4.287 / 3.787 (greedy /
sampled) → 4.718 / 4.612 = **+10.1% / +21.8%**; the SFT-stage head "retains
significant part of its acceptance-length improvement" on the final
backbone and plateaus after far fewer iterations, so boost last and warm
start from an earlier head `[inferred]`. GPU cost not stated.

**Effort modes and test-time scaling**: medium effort uses ≈2.2× fewer
tokens than regular "at the cost of approximately 9% drop in accuracy"
(AA Intelligence Index average), and the effect generalizes beyond the
math / STEM / coding prompts it was trained on. Parallel agents judged by
the same checkpoint (LLM-as-a-Verifier, 3–5 candidates, no training) add
+8–10 points on Terminal-Bench, DeepSWE, BrowseComp but +1–2.4 on SWE-bench
(evaluation.md §9).

**Results (Table 10, NeMo Gym; SWE on OpenCode, 3 runs; Terminal-Bench 2.1
Terminus 2, 8 runs).** Super vs Nemotron 3 Ultra (550B-A55B): SWE-bench Pro
**51.78 vs 49.66**, SWE-bench Verified 71.10 vs 73.93, Terminal-Bench 2.1
60.67 vs 54.78, BrowseComp 78.91 vs 67.85, GPQA-Diamond 89.52 vs 86.99, HLE
with tools 46.01 vs 37.40, GraphWalks ≤1M 89.71 vs 63.28; but **IFBench
70.86 vs 82.94**, MMLU-ProX 76.91 vs 83.10, AA-LCR 68.63 vs 75.19, τ²
Telecom 73.19 vs 83.00. A 12B-active student distilled from specialists
bought agentic and browsing gains with instruction-following, multilingual
knowledge, and long-context-reasoning regressions; MOPD stage 2 chased chat
and vision, not IF or multilingual breadth `[inferred]`. Lightning (BF16):
SWE-bench Verified 52.20, Terminal-Bench 2.1 24.44, GPQA-Diamond 76.45,
RULER-v1 1M 91.52, IFBench 72.00. Harness spread and decontamination
findings: evaluation.md §9.

**Not stated (do not invent):** per-domain SFT counts, total SFT tokens,
passes, stage-2 blend; RL loss form, clip, KL, entropy, step count beyond
120, environment mix, RM architecture; agentic-teacher LR / steps;
vision-tool-use teacher batch / LR / steps; alignment-teacher numerics;
MOPD token budget and ablations; MTP-boosting LR / batch; every Lightning
SFT and RL value.

## 21. Cascade RL with multi-domain on-policy distillation: stage order, per-domain settings, the MOPD-vs-RL comparison (Nemotron-Cascade 2)

Nemotron-Cascade 2 `[paper 2603.19220, v2 2026-03-22; HTML read 2026-11-03]`
is the NVIDIA study behind the production MOPD of §20: a 30B-A3B MoE
post-trained from **Nemotron-3-Nano-30B-A3B-Base** through SFT and seven
domain-wise RL stages with one MOPD re-balancing stage in the middle. It is
the one Cascade-RL paper that states every stage's batch, LR, steps, length
cap, and reward, and NVIDIA released the model, the SFT data
(`nvidia/Nemotron-Cascade-2-SFT-Data`), and the RL data
(`nvidia/Nemotron-Cascade-2-RL-data`: IF-RL 45,879 / multi-domain 18,147 /
MOPD 6,171 / SWE-RL 3,612 prompts). **No training YAML exists** — neither
NVIDIA-NeMo/Nemotron (no Cascade recipe as of 2026-11-03) nor NeMo-RL (which
ships the MOPD algorithm doc, `mopd-*` example configs for Qwen3-1.7B and
Nemotron Super Omni, and a `nemotron_cascade2_sft` dataset loader at
`b0b7dd5`, but no Cascade-2 config) — so SFT values are `[config]` only
because the HF dataset card repeats paper Table 7, and every RL value is
`[paper]`. Trainer: NeMo-RL; long-context rewards through NeMo Gym.

**Pipeline (§4.1, Figure 2):** SFT → **IF-RL → multi-domain RL → MOPD →
RLHF → long-context RL → code RL → SWE RL** (agentless, then execution-based
agentic; the paper does not say whether both ran sequentially in the final
model). Three ordering rules the authors state (§4.1.1, §4.2.2):

1. **Put the fragile domain first and its repairer later.** IF-RL "can
   negatively impact human alignment capabilities (e.g., ArenaHard), while
   our subsequent generative-reward-model-based RLHF has a negligible impact
   on instruction following scores" — so IF is maximized first and RLHF
   recovers alignment afterwards. The early IF-RL checkpoint also becomes a
   teacher for MOPD. (Nemotron-Cascade 1 ordered the stages differently; the
   order "is a dynamic function of the model's underlying behaviors".)
2. **Merge domains into one stage only when they neither conflict nor
   differ in cost.** MCQA + agentic tool calling + structured output trained
   jointly with "no performance degradation" and gains on MMLU-Pro,
   τ²-Bench, IFBench; their response lengths and verification times are
   similar, so no straggler waiting. Long-context RL is the counter-example:
   "incorporating other domains during long-context RL negatively affects
   performance on unrelated benchmarks" → long-context data only. No
   numbers are given for either comparison `[paper — qualitative]`.
3. **Insert MOPD as the stabilization point.** Cascade RL "does not fully
   eliminate capability drift as the number of training environments
   increases": RLVR "often reduces model entropy and shortens reasoning
   traces" (math regresses), RLHF "can partially trade off against
   instruction-following" → distill from the cascade's own best checkpoints.

**SFT** (§2 table row; `[config — HF card = Table 7]`): single stage, packed
to 256K, GBS 64, AdamW (0.9, **0.98**), wd 0.1, **5e-5 → 5e-6 cosine**, 200
warmup steps, 33,000 of 40,000 scheduled steps ("optimal performance after
approximately 1.5 epochs"). Card domain counts: math 5.23M (1.8M
tool-calling + 2.6M non-tool competition math + 816K proof generation /
verification), science 2.72M, general chat 13.97M (incl. ≈700K two-agent
role-play multi-turn), IF 820K, safety 3,570, conversational agent 822K,
SWE agent 440K (125K agentic in **non-thinking** mode + 389K agentless in
thinking mode), terminal agent 490K per §3.2.10 (the card repeats the
822,213 conversational-agent count here — card artifact). SWE data
ablation `[paper §3.2.9]`: agentic-only SFT 48.9 pass@1 / 62.8 pass@4 vs
agentic + agentless 49.9 / 65.2 on SWE-bench Verified (OpenHands) → keep
the agentless localization / repair / test-generation data. Teachers:
DeepSeek-V3.2(-Speciale), GPT-OSS-120B, Qwen3-235B-A22B, DeepSeek-V3-0324.
Chat template: a prepended empty `<think></think>` selects non-thinking
mode; `/think` tags removed.

**RL objective, every stage** `[paper §4.1.2, Eq. 1]`: GRPO run **strictly
on-policy** — one group of G rollouts, one gradient update — so the
importance ratio is exactly 1 and no clip is needed; **KL term removed**
(the objective is REINFORCE with group-normalized advantages and
token-level loss); entropy coefficient 0; staleness 0 by construction.
Exception: RLHF keeps **KL 0.03** "to keep the model capabilities on other
domains". Dynamic filtering (drop all-correct / all-wrong groups) in IF-RL.
Settings `[paper — Tables 8–10 + §4.2–4.8]`, LR **3e-6 AdamW (0.9, 0.95)**
in every stage, temperature 1.0 unless noted:

| Stage | Prompts × rollouts | Steps | Max response | Top-p | Overlong filter (Table) | Data / reward |
| --- | --- | --- | --- | --- | --- | --- |
| IF-RL | 128 × 16 | 180 | 49K | 1.0 | False (text: unfinished responses get reward 0 — an overlong *penalty*, added because long IF-RL "can lead to excessive token usage") | Nano-v3 verifiable-IF set; thinking mode only; **no reward model** (thinking mode scored higher on IFBench) |
| Multi-domain RL | 128 × 16 | 70 | 49K | 1.0 | True | 55% STEM MCQA / 30% Workplace-Assistant tool calling / 15% structured output (Nano-v3 blend) |
| MOPD | 128 × 4 = 512 responses (later: 512 × 1 "slightly more stable, similar results") | 52 (text: converges in 40–50) | 98K | 1.0 | False | see below |
| RLHF | 128 × 16 | 25 (text: "around 30") | 16K | 1.0 | True (text: "without applying overlong filtering") | GenRM Qwen3-235B-A22B-Thinking-2507 (HelpSteer3-trained), **all-pairs** comparison per prompt, Nano-v3 aggregation + length-normalized reward + quality-gated conciseness bonus; HelpSteer3 + commercial arena-140k subset + synthetic safety; thinking mode only |
| Long-context RL | 128 × 16 | 30 ("rapid increase in generated tokens beyond that point") | 49K total, input ≤ 32K | 1.0 | True (text: no overlength filtering) | Nano-v3 long-context sets only; NeMo Gym; LLM judge Qwen3-235B-A22B-Instruct-2507 |
| Code RL | 128 × 16 | 22 | **118K** | 0.95 | True | 3.5K prompts left after removing everything GPT-OSS-120B solves 8/8; strict binary test reward; 2,048 executions per step in 427.2 s on 384 CPU cores (async verifier) |
| Agentless SWE RL | 128 × 16 | 40–50 | 98,304 | 1.0 | — | code-repair prompts with golden + top-5 retrieved localizations, easy ones filtered; **GPT-OSS-120B as reward model**; loss masked for prompts where no rollout scores > 0.5 (they "degrade the stability") |
| Execution-based agentic SWE RL (Table 10) | **16 × 64 = 1,024** | not stated | 256K context, **200 turns** | temp **0.8** | — | OpenHands scaffold, unit-test rewards; SWE-Gym 20% + R2E-Subset 80%; instances solved 16/16 dropped, 90% of 0/16 instances dropped; LR 3e-6 → **0** with 10 warmup steps (the only decayed RL schedule) |

Tables 8–9 print the optimizer row as "AdamW / Adam / AdamW" across columns;
the text says AdamW throughout — treat as a table artifact. Prompt-pass
arithmetic `[inferred]`: IF-RL 23,040 prompts ≈ half the 45,879-prompt set;
multi-domain 8,960 ≈ half of 18,147; code RL 2,816 ≈ 0.8 of 3.5K; MOPD 128
× 52 = 6,656 ≈ one pass over the 6,171 MOPD prompts.

**MOPD** `[paper §4.4, Eq. 2–4]` — the written-out version of the §20
objective:

```
a_t   = log π_teacher_d(y_t | s_t) − log π_train(y_t | s_t)      # sampled token only, no top-k, no full vocab
r_t   = π_train(y_t | s_t) / π_inf(y_t | s_t)                    # train-vs-inference-engine ratio
w_t   = sg[r_t] · 1[0.5 ≤ r_t ≤ 2.0]                             # truncated IS weight
L     = −E[ (1/|V(y)|) Σ_{t∈V(y)} w_t · sg[a_t] · log π_train(y_t | s_t) ]   # V(y) = valid response tokens
```

One teacher per sample, chosen by the prompt's domain (hard routing, as in
§13). Teachers are **the cascade's own checkpoints**: math = the **initial
SFT checkpoint** (the two RLVR stages had eroded math; see §15), RLHF
teacher = RLHF run from the SFT checkpoint, multi-domain teacher = best
checkpoint after IF-RL + multi-domain RL; selection rule "strongest
validation checkpoint for each benchmark category". Same tokenizer and
vocabulary by construction. Prompts: the RLHF / IF-RL / multi-domain RL
pools plus AceReason-Math (HF counts: 1,853 math / 1,854 IF / 927 STEM /
927 structured / 610 workplace). Hyperparameters (text): **LR 2e-6 with a
linear warmup over the first 30 steps from 2e-7** — "gradient norms are
substantially larger at the beginning of training and decrease rapidly
after the warm-up phase" (Fig. 3b) — IS bounds **[0.5, 2.0]**; reverse KL
to the teachers falls to ≈0.01 by step 60 (Fig. 3a). **Table 8 lists the
MOPD LR as 3e-6 and 52 steps** — paper-internal inconsistency; quote the
text value with the warmup when recommending, and say so.

**Evidence** — matched-checkpoint comparisons, not full ablations:

- **MOPD vs GRPO on math** (Fig. 3c, AIME25 avg@64, same start, math-only
  data): GRPO 89.9 → 91.0 after 25 steps; MOPD **92.0 within 30 steps** =
  teacher level.
- **MOPD vs RLHF on alignment** (Table 3, ArenaHard v2 Hard / Creative):
  start 71.5 / 40.6; RLHF 100 steps 81.7 / 68.6, 160 steps 80.7 / 71.2;
  **MOPD 52 steps 85.5 / 71.0**. Dense token-level advantage vs sparse
  sequence reward is the authors' explanation.
- **Agentless RL transfers to the agentic scaffold** (Table 4, SWE-bench
  Verified): Agentless-Mini avg@4 41.9 → 44.3, pass@4 55.2 → 57.4;
  OpenHands avg@4 49.8 → 50.8, pass@4 64.2 → 65.0 — repair skill alone
  generalizes across scaffolds.
- **RLHF mode ablation** (qualitative): thinking + non-thinking RLHF
  converged faster and scored slightly higher, but the IF drop was
  "substantial enough that the gains obtained in the earlier RLVR stage
  cannot be fully recovered" → thinking mode only.
- **IF-RL**: IFBench 83.13% (§4.2) / 82.9 (Table 1) from 71.5 at the Nano
  baseline.

**Vs Nemotron-3-Nano-30B-A3B** (Table 1; same base, different
post-training, so a *pipeline* comparison, not an ablation): AIME25 89.1 →
92.4, HMMT-Feb25 84.6 → 94.6, LiveCodeBench v6 68.3 → **87.2**, LCB-Pro
Medium 3.5 → 27.6, HLE 10.6 → 17.7, ArenaHard v2 67.7 → 83.5, IFBench 71.5
→ 82.9, MultiChallenge 38.5 → 45.3, NIAH@1M 94.8 → 99.0, τ²-Bench 49.0 →
58.9, Terminal-Bench 2.0 8.5 → 21.1, SWE-bench Verified (OpenHands) 38.8 →
50.2, MMLU-ProX 59.5 → 72.5; **regressions**: BFCL v4 53.8 → 52.9, WMT24++
86.2 → 84.1; GPQA-Diamond 73.0 → 76.1 and MMLU-Pro 78.3 → 79.8 barely move.
Against Qwen3.5-35B-A3B it wins math, code, ArenaHard, IFBench and loses
knowledge (MMLU-Redux 86.3 vs 93.3, GPQA 76.1 vs 84.2), long-context
reasoning (AA-LCR 39.1 vs 58.5), and every agentic benchmark (τ² 58.9 vs
81.2, Terminal-Bench 21.1 vs 40.5, SWE-V 50.2 vs 69.2) — a reasoning-first
cascade, consistent with where its RL steps went. IMO 2025 35/42, IOI 2025
439.28 and ICPC-WF 10/12 use heavy test-time scaling (generate-verify-refine
with 128 proofs × 64 verifications; up to 50 rounds × 40 candidates per IOI
subtask), not plain sampling.

**Evaluation notes worth copying:** avg@64 AIME / HMMT at 131K budget,
temp 1.0; IMO-ProofBench graded by DeepSeek-V3.2-Speciale with the rule
"if any of 64 judge runs scores 0, the score is 0, else the mean" — mean
alone over-scored DeepSeek-Math-V2 by 11.9 points vs its human rating,
the rule cut that to 4.2; τ²-Bench with *latest-turn* thought retention
scores 3–5 points above the official no-carry-over protocol because the
SFT data was built that way — state the retention policy.

**Paper-internal inconsistencies** (cite the table, name the source): MOPD
LR 2e-6-with-warmup (text) vs 3e-6 (Table 8); MOPD steps 40–50 vs 52;
RLHF steps ≈30 vs 25; RLHF and long-context overlong filtering "not
applied" (text) vs True (Table 9); IFBench 83.13 vs 82.9.

**Not stated (do not invent):** SFT token count; per-stage before / after
benchmark values (Figure 2 is an image); any numeric domain-wise-vs-mixed
or stage-order ablation; a forgetting measurement across stages; agentic
SWE-RL step count and the agentless → agentic ordering; MOPD
teacher-selection thresholds; RLHF, long-context, and code-RL prompt sets
(not in the HF release); a Nemotron-Cascade 1 row in Table 1 (only
Cascade-14B in the coding table: LCB v6 74.6 vs 87.2); GPU budget.
