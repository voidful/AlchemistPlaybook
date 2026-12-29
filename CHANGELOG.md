# Changelog

Knowledge changes (new sources, corrected numbers) and packaging changes are
listed separately in each entry. The version here must match
`.claude-plugin/plugin.json` and `.codex-plugin/plugin.json`
(locked by `tests/test_doc_consistency.py`).

## 1.8.6 — List the choices made for the user

- Recipes, configs and diagnoses now end with a decision list: numbered
  choices the user did not specify, lettered alternatives, most influential
  first. A reply such as "1b, 3a" changes only those items.
- Updated both plugin manifests and rebuilt the skill archive. No changes
  to the recipe values or source inventory.

## 1.8.5 — Trace a warmup spike from the logs

- Link the symptom table and a narrow-screen checklist from the README.
  The checklist separates batch timing, warmup duration and peak learning
  rate, and explains when the evidence leaves the cause open.
- Updated both plugin manifests and rebuilt the skill archive. No changes
  to the recipe values or source inventory.

## 1.8.4 — Read compact model and token counts

- The estimator accepts K, M, B and T on count inputs. Invalid counts,
  utilization and hourly prices now give a command-line error before calculation.
- Rebuilt the skill archive and updated both plugin manifests. No changes
  to training references or recommendation bands.

## 1.8.3 — Trace diagnostic advice to the relevant run

- Separate possible causes, first checks and trial changes. Warmup spikes now
  lead to isolated schedule comparisons. SFT guidance distinguishes a
  starting range from a stopping rule. Speech examples keep OWSM and
  ESPnet schedules separate.
- Point to recipe sections for benchmark values and settings. No new sources.
- Rebuild the skill archive and synchronize both plugin versions.

## 1.8.2 — Catalyzed finetuning: official code, published scores, and the λ warning

Knowledge:

- Corrects 1.8.0. `continual-learning.md` §3 said that no code release and no
  numeric table were found. Both exist: `ChenWu98/catalyzed-finetuning`
  (Apache-2.0, read at commit f5ca54e) holds the reference implementation and
  `results/main.csv` with every published point.
- §3 now gives the best published score per task and method at no AIME loss,
  the released single-run defaults (task LR, λ), and the training and
  evaluation settings read from the scripts.
- §3 warns that large λ collapses with strong donors (alignment with the
  FineWeb-Edu donor at 1e-3: zero on both metrics at λ ≥ 0.75), and that the
  catalyzed model keeps less AIME than plain SFT at λ = 1 on the 1.7B tasks.
- §3 limits: one fixed training seed per task; AIME can end above the
  original model with no analysis in the paper; the configuration
  "fine-tune from A, then subtract the donor" was not run.

Packaging:

- Bibliography row and dashboard entry now cite the pinned repository;
  archive rebuilt; version 1.8.2.

## 1.8.1 — LLM-authored weight edits and LLM-driven merging: limits and reliability

Knowledge:

- `continual-learning.md` §9: what LLM-authored edits do and do not do on
  language models (format and termination repair, not a GRPO substitute;
  AWE-bench repeat rates), closed-form composition of experts (SkillVec),
  gated-neuron repair at scale (ModelRx), how little clever merge rules gain
  on RL experts, why merge coefficients are better learned inside
  distillation, and what exists for LLM-driven merging (LaMDAgent,
  BrainSurgery). Corrects the 1.8.0 statement that no LLM-driven merging of
  LLM experts was found: pipeline-level work exists; a weight-level
  LLM-authored merge was not found. Two rows added to the §12 evidence map.
- `post-training.md` §18: three follow-up bullets (repair vs new reasoning,
  reliability, misuse and trust).

Packaging:

- 16 bibliography rows, all marked abstract only; dashboard DATA; archive
  rebuilt; version 1.8.1.

## 1.8.0 — Continual learning: add a capability without forgetting

Knowledge:

- New `references/continual-learning.md`. It explains forgetting as movement
  along directions that old inputs use, gives a decision procedure, and
  covers catalyzed finetuning (arXiv 2612.34081: recipe, donor-LR rule,
  ablations, tested transplant code, limits), OPD and forgetting, RL experts →
  OPD, SDFT, replay for sequential experts, conflicting teachers, what the
  evidence says about tuning a few features, LLM-authored weight edits (GPT-6
  Astra, Claude Opus), a combined pipeline, metrics, stop rules, and an
  evidence map from an arXiv sweep of the last two years (2,089 papers found,
  826 relevant by abstract).
- `post-training.md`: MiniCPM5-2B in §13 (16 experts, full-vocabulary KL);
  JustRL II config in §5; follow-up studies in §18 that narrow the
  weight-space-programming claim; chooser row in §1; pointers in §8 and §15.
- `diagnostics.md`: two rows (off-target drift after new-task SFT; two updates
  that collide although old weights did not change). Pointers in `peft.md`
  and `evaluation.md`.

Packaging:

- 47 bibliography rows with their read status (full text, extract, or
  abstract only); routing row and trigger wording; dashboard DATA; eval case
  13 defined, not executed; archive rebuilt; version 1.8.0.

## 1.7.0 — Nemotron-Cascade 2: Cascade RL stage order and the MOPD-vs-RL comparison

Knowledge:

- Add Nemotron-Cascade 2 (arXiv 2603.19220) as the controlled study behind
  the Nemotron 3.5 production MOPD. `post-training.md` §21: the SFT →
  IF-RL → multi-domain RL → MOPD → RLHF → long-context RL → code RL → SWE RL
  cascade with every stage's prompts × rollouts, LR, steps, length cap,
  sampling, overlong handling, and reward or verifier (Tables 8–10); the
  three stage-ordering rules (fragile domain first and its repairer later,
  merge only non-conflicting domains with similar lengths, MOPD as the
  stabilization point); the strictly on-policy no-KL GRPO form; the MOPD
  objective written out (sampled-token advantage, truncated importance
  weights [0.5, 2.0], 30-step LR warmup) with the cascade's own checkpoints
  as teachers; the matched-checkpoint evidence (AIME25 MOPD 92.0 at 30
  steps vs GRPO 91.0 at 25; ArenaHard Hard 85.5 at 52 MOPD steps vs 80.7
  at 160 RLHF steps; agentless SWE RL transferring to OpenHands); the
  comparison against Nemotron-3-Nano-30B-A3B and Qwen3.5-35B-A3B; the
  paper-internal inconsistencies and what the paper leaves unstated. §1
  chooser row for multi-domain cascades, §2 SFT row (`[config]` from the
  HF dataset card: 5e-5 → 5e-6 cosine, GBS 64 × 256K, AdamW β₂ 0.98), §5
  strictly-on-policy GRPO note, §6 interference and agentless-SWE-RL rows,
  pointers from §13, §15, §20. `diagnostics.md`: sequential-RL
  interference, long-context RL token blow-up, OPD first-step gradient
  norms, IF-RL response lengthening.

Packaging:

- Bibliography row (released model, SFT and RL datasets; no training YAML
  in NVIDIA-NeMo/Nemotron or NeMo-RL); dashboard DATA source row; archive
  rebuilt; version 1.7.0 in both plugin manifests.

## 1.6.0 — DeepSeek-V4

Knowledge:

- Add the DeepSeek-V4 technical report (arXiv 2606.19348; V4-Pro 1.6T /
  49B active and V4-Flash 284B / 13B active, >32T tokens, 1M context) — the
  run whose optimizer configuration DeepSeek-V4.1-Flash "builds upon".
  `pretraining.md` §1 gains the Pro / Flash row (2.0e-4 / 2.7e-4 peaks,
  batch ramp to 94.4M / 75.5M, 4K → 16K → 64K → 1M), §2 the plain
  constant → cosine schedule, §3 the V4 ramp beside V4.1's no-ramp
  counter-example, §7 a million-token hybrid-attention block (1T dense
  warmup before sparse attention, CSA + HCA settings, mHC n_hc 4 / 20
  Sinkhorn iterations, hash-routed early MoE layers, Sqrt(Softplus)
  affinity, sample-level masking, data notes, what is not stated).
  `stability.md` §2 a MoE-outlier spike row, §3 the ε 1e-20 lineage, §5 the
  trillion-scale Muon block: 0.95 / wd 0.1 / update-RMS 0.18 with the hybrid
  Newton–Schulz coefficients, the AdamW parameter group, QK-RMSNorm in
  place of QK-Clip, and the two spike fixes (Anticipatory Routing, SwiGLU
  clamping). `post-training.md` §19 a lineage paragraph: SFT → GRPO
  specialists → >10-teacher full-vocabulary OPD replacing mixed RL, fixed
  effort modes, actor-as-generative-reward-model, MXFP4 QAT, and the
  length-bias rule for resuming preempted rollouts. Bibliography row added;
  the V4.1-Flash row no longer calls V4 "not separately reviewed".

Packaging:

- Dashboard DATA block gains the source row; archive rebuilt; version 1.6.0
  in both plugin manifests.

## 1.5.0 — DeepSeek-V4.1-Flash, Nemotron 3.5 post-training, weight-space programming

Knowledge:

- Add DeepSeek-V4.1-Flash (arXiv 2609.19969). `pretraining.md` §1 gains the
  run row (45T multimodal tokens, fixed 100.6M batch, 64K sparse attention
  from scratch, 1M at 34T), §2 the constant → cosine → constant-tail
  schedule, §3 the no-ramp counter-example, §7 the Muon-era multimodal MoE
  defaults (per-modality balance biases, optimizer-aware vision tower,
  structure deferred to post-training). `stability.md` §3/§5: head-wise Muon
  with the 0.18 RMS-matched learning rate, AdamW ε 1e-20 on the residual
  group, Sinkhorn-balanced momentum for embeddings and head.
  `post-training.md` §19: data- and environment-scale post-training —
  sample-level asynchronous dispatch (with the batch-level and prompt-level
  failure modes), model-merge re-initialization between RL runs,
  effort-conditioned length control with subgroup-normalized rewards,
  over-40-teacher full-vocabulary OPD, sandbox hardening after reward
  hacking.
- Add the Nemotron 3.5 Super and Lightning report (arXiv 2610.38095) as the
  production post-training recipe. `post-training.md` §20: the Super and
  Lightning pipelines, production SFT settings (1e-5 constant, 524,288-token
  packing, GBS 32, MTP auxiliary loss kept on), joint RLVR + RLHF with
  router replay and an FP32 LM head, specialist teachers branched from one
  RL checkpoint, two-stage MOPD with self-anchor and proximal teacher, MTP
  boosting, effort modes, and what the report leaves unstated. The
  midtraining bibliography row gains the report's restated stage and the
  Lightning exception.
- Add the Weight-Space Programming blog (MIT CSAIL, 2026-11-02) as a
  `[reported]` technique: `post-training.md` §18 (gradient-free LLM weight
  editing — the Qwen3.5-0.8B looping fix and the Gemma 3 270M null), one
  chooser row, and a diagnostics row for looping base models.
- `evaluation.md` §9: harness / effort / token-budget reporting rule,
  retrieval-plus-judge decontamination, and separating parallel-agent
  self-verification from pass@1. `diagnostics.md`: async-RL dispatch rows,
  multi-teacher OPD regression row, sandbox reward-hacking row, and the
  router-replay / FP32-head fix on the MoE RL row.

Packaging:

- Routing row for `post-training.md` names weight editing; dashboard DATA
  block (sources, routing, LR ladder anchor, date) updated; archive rebuilt;
  version 1.5.0 in both plugin manifests.

## 1.4.0 — NVIDIA NeMo stack as the default implementation route

Skill behavior:

- Adopt NVIDIA-NeMo/Nemotron (stage recipes and the `nemotron steps`
  catalog on Megatron-Bridge, NeMo AutoModel, NeMo-RL) and NVIDIA-NeMo/Gym
  (environments, verifiers, harnesses, evaluation) as the default
  implementation route when the user has not fixed a trainer (decision
  0007). The user's existing trainer still takes precedence; the skill then
  names the NeMo equivalent only where it adds a capability.
- New `references/nemo-stack.md`: stage → entry-point map, config-verified
  defaults for the pretrain/CPT, SFT, PEFT, DPO, RLVR/GRPO, and RLHF steps
  and for the Nano 3, Lightning 3.5, and Super 3 recipes, NeMo Gym
  environment and data-format rules, multi-environment batch sizing,
  token-ID capture for external harnesses, Gym evaluation and the Nemotron
  reproducibility recipes, hardware routing and containers, a skill-knob →
  config-key map, and pre-launch verification. Trigger, task handling,
  routing table, and resources updated.

Knowledge:

- Fold the Nemotron repository's training evidence into the topic
  references, marked `[reported]` with pinned commits: continued-
  pretraining guidebook (replay floor, non-monotonic retention, WSD-early
  vs cosine-long-run) and team FAQ (long-context CPT constant LRs,
  checkpoint merging, mixture heuristic) in `pretraining.md`; SFT guidebook
  (constant LR, data-volume knee, reasoning blend, instruction-following
  regression and replay, language fidelity) and FAQ (fine-tune from the
  post-trained checkpoint, Super SFT warmup, MoE mixture rule) in
  `post-training.md`; full-SFT-vs-LoRA in `peft.md`; MoE monitoring
  signals and the language-fidelity metric in `evaluation.md`; two
  diagnostics rows; NeMo-RL GRPO defaults with an LR-regime note in
  `post-training.md` §5 and `text-llm-baselines.md`, because the Nemotron
  MoE GRPO configs run above the dense RL anchors.

Documentation and validation:

- Decision record 0007; glossary, architecture, conventions (repo-pinned
  `[config]` rule), and index updated; dashboard DATA block (routing,
  sources with a new "Training stack" area, decisions, timeline); README
  mention; plugin descriptions; new workspace eval case
  `nemo-stack-implementation` (defined, not executed); archive rebuilt;
  version 1.4.0 in both plugin manifests.

## 1.3.0 — Nemotron 3.5 agentic midtraining recipe

Knowledge:

- Add "Priming Base Models for Agentic Post-Training: An Open Midtraining
  Recipe" (NVIDIA, arXiv 2610.22019). `pretraining.md` §1 gains a
  stage-only row and §4 a full agentic-coding midtraining entry: the 256K
  blend (natural software-engineering data, pretraining replay,
  long-context data; agentic traces capped at a small share), per-source
  construction and loss-masking rules, the constant-LR training setup, and
  the ablations on traces, tool-response masking, replay share, learning
  rate, and stage ordering relative to long-context extension. The
  continued-pretraining guidance now states two learning-rate regimes
  (EvoLM full re-warm vs Nemotron moderate constant LR) and two controlled
  replay points.
- `evaluation.md`: a fourth eval rule and a §4 short-fixed-SFT decision
  protocol — base-model proxies (bits-per-byte, LoCoDiff, RepoBench) trend
  but do not decide; pinned harness settings, pass@k reporting,
  general-capability regression groups, context-economy failures, and
  run-to-run noise budgets; harness-dependence note in §9.
- `post-training.md`: chooser row for agentic midtraining, the Nemotron
  agentic SFT settings, tool-response-masking and SFT-length-vs-RL rules,
  the 20-step GRPO persistence check with its mixed-reward prompt filter,
  and a failure-mode row. `diagnostics.md`: two symptom rows (general
  benchmarks sagging under a too-high midtraining LR; context-window-fill
  agents). Bibliography rows for the paper and for Terminal-Bench,
  SWE-bench Multilingual/Pro, DeepSWE, LoCoDiff/RepoBench, BrowseComp.

Packaging:

- `midtraining` added to the trigger description; routing rows for
  `pretraining.md` and `evaluation.md` name the new coverage; dashboard
  DATA block (sources, routing, timeline) updated; archive rebuilt;
  version 1.3.0 in both plugin manifests.

## 1.2.0 — task-scoped guidance and progressive disclosure

Skill behavior:

- Shorten the trigger to training tasks and move the text-LLM baseline and
  LR ladder to a routed reference. Preserve their calculator consistency
  checks and mark the moved source anchors and transfer heuristics.
- Replace mandatory intake and fixed answer headings with context-aware
  task handling. Complete requested local config edits and relevant checks;
  distinguish provisional diagnosis, syntax validation, and training results.
- Follow the user's reporting format and existing tracker. Keep HTML,
  git checkpoints, and publishing as scoped workflow options. Explain
  coupled repairs without claiming an isolated causal result.
- Add the Provencher article and OpenAI Astra guide as workflow sources,
  with an explicit boundary against using them for training hyperparameters.

Documentation and validation:

- Rewrite the GitHub README around installation, realistic tasks, evidence
  labels, workflow choices, and validation limits. Record partial
  supersessions in decision 0006; preserve earlier decision bodies.
- Add behavioral regression definitions and an isolated config fixture.
  Fresh agent executions remain unrun; historical results remain unchanged.
- Update repository guidance, routing, the report DATA block, plugin
  descriptions and versions, and rebuild the skill archive.

## 1.1.0 — SEED (self-evolving OPD for agentic RL)

Knowledge:

- Add SEED (arXiv 2607.14777 + jinyangwu/Seed repo): new
  `post-training.md` §17 — self-evolving hindsight-skill distillation for
  agentic RL. The policy analyzes its own completed trajectories into
  hindsight skills and distills the skill-induced log-prob shift back into
  itself via a sigmoid-gated OPD loss joint with GRPO (`L = L_rl +
  λ_opd·L_opd`; repo defaults λ_opd 0.01, β_opd 5.0 `[config]` — not in
  the paper text). Positions SEED as the fourth OPD teacher construction
  (self-teacher with privileged hindsight context) alongside §11/§13/§15;
  new algorithm-chooser row for sparse-reward agentic RL without a
  stronger teacher; bibliography row + `SEED` added to the SKILL.md
  trigger source list and the dashboard DATA block.

## 1.0.0 — plugin packaging, tests, CI (state to date)

First versioned release. Knowledge state to date (full history in `git log`):
recipes distilled from LLaMA 1-3, OLMo 1-3, DeepSeek-V3, SmolLM2, Kimi K2,
GLM-5, PivotRL, Agents-A1, EvoLM, LFM2, VibeThinker, FAC-Synthesis, Zephyr,
Tulu 3, SimPO, ORPO, QLoRA, Whisper, OWSM, wav2vec 2.0, HuBERT; three-tier
evaluation framework; HTML-artifact experiment tracking with report-detail
standard and dashboard template.

Knowledge fixes:

- `estimate.py` LR ladder: pretrain ≤2B band corrected to `2e-4 - 1e-3`
  (was `4e-4 - 1e-3`) and EvoLM-1B 2e-4 `[config]` added to its sources —
  realigning the script with the SKILL.md table after the EvoLM integration.
  `tests/test_doc_consistency.py` now locks the two against each other.

Packaging:

- Installable as a Claude Code plugin: `.claude-plugin/plugin.json` +
  `marketplace.json` (`/plugin marketplace add voidful/AlchemistPlaybook`),
  plus a `.codex-plugin/plugin.json` for Codex. The skill stays at
  `alchemist-playbook/`, so the previously documented clone+symlink install
  keeps working.
- MIT `LICENSE` (previously no license — all rights reserved by default).
- `tests/` suite (stdlib `unittest`): `estimate.py` math/CLI behavior,
  template validity (DeepSpeed JSON, TRL YAML, dashboard self-containedness),
  SKILL.md ↔ `estimate.py` consistency, §-citation integrity, version sync.
- GitHub Actions CI running `scripts/check_docs.py` + the test suite on every
  push/PR.
