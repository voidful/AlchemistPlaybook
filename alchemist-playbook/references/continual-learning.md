# Continual learning: add a capability without forgetting the rest

Use this file when a post-trained model (SFT, or SFT + RL) must gain one or
a few capabilities and keep everything else. Verification tags: `[config]`,
`[paper]`, `[reported]`, `[heuristic]`. Numbers that belong to a single
recipe stay in that recipe's section; this file links to them.

## Contents
1. What forgetting is: the problem behind the methods
2. Decision procedure
3. Catalyzed finetuning: learn on a simulated pretrained copy, transplant the update
4. On-policy distillation and forgetting: what the controlled studies agree on
5. RL experts → OPD back into the SFT model (MiniCPM5 pattern)
6. Self-distillation from demonstrations (SDFT) and its limit
7. Capabilities that arrive one after another; teachers that conflict
8. "Tune only a few features": what the evidence supports
9. A frontier LLM as the author of the merge (Astra, Opus)
10. Combined pipeline for an SFT model
11. Measurement and stop rules
12. Evidence map: two-year literature sweep
13. Conflicts and gaps in the evidence

## 1. What forgetting is: the problem behind the methods

**The core statement** `[heuristic — synthesis of the sources below]`: the
new-task loss constrains the model only on new-task inputs. All capabilities
share the same weights, so the update also moves the model on inputs the
loss never sees. Forgetting is this unconstrained off-target movement. It is
an under-specified objective, not a storage limit.

A second-order view shows where a method can act. Let A be the model before
the update, Δ the weight update, g and H the gradient and curvature of the
old-task loss at A:

```
ΔL_old ≈ g_old · Δ + ½ Δᵀ H_old Δ        g_old ≈ 0 when A is already good at the old task
```

**This view has direct support** `[paper 2612.02912]` (Llama-3.2 1B / 3B,
LoRA): a Fisher-weighted update size, tr(ΔWᵀ G ΔW Σ), with Σ the second
moment of each layer's inputs on *general text*, predicted forgetting for
held-out optimizers with R² 0.55–0.79. New-task KL and plain weight distance
did not transfer (R² ≤ 0.11). Removing the main general-text input directions
from every update cut WikiText forgetting about ninefold (0.112 → 0.012) at
similar GSM8K accuracy (18.5 → 18.0), although the weights moved *farther*.
Random directions of equal rank did not help. **What matters is not how far
the weights move but whether they move in directions old inputs use.**

| Lever | What it changes | Methods |
| --- | --- | --- |
| Smaller Δ for the same new-task gain | distance | RL, OPD, SDFT (§4–§6); lower LR; LoRA (peft.md §1); λ scaling (§3) |
| Same size, safer direction | Δ avoids high-curvature directions of old tasks | subspace tuning and input-subspace penalties (§8), catalyzed finetuning (§3), feature-level regularizers (§8) |
| Put the old task back in the objective | g_old and H_old become visible | replay, KL to A, self-anchor stream (§7; post-training.md §20) |
| Repair afterwards | a second pass restores old behavior | OPD from earlier checkpoints (post-training.md §11, §21) |

**Two different failures look the same on a benchmark:**
- *Misrouting*: the ability is still in the weights, but the model now reads
  old prompts as the new task. Post-training narrows the prior over tasks,
  so new data looks like more supervision for the tasks A already does, and
  the update lands on the weights that support them. This is the implicit
  task-inference hypothesis that catalyzed finetuning builds on
  `[paper 2612.34081 §2.1]`.
  Independent support: performance drops often reflect lost task alignment
  rather than lost knowledge `[paper 2501.13453, ICLR 2025 — abstract]`, and
  forgetting in instruction tuning came mainly from biased function
  activation, not overwritten functions `[paper 2502.11019 — abstract]`.
- *Damage*: the representation itself was overwritten.
- *Forgetting needs no overwriting.* In a controlled two-task weight-editing
  study, four of six sequential runs left **every tensor of the first edit
  identical**, and the first task still fell (4–55 points for one editor,
  90.5% → 0 for the other): both edits fired on the same prompt format
  `[paper 2611.26841 — App. F]`. Freezing or masking old weights is therefore
  not a sufficient defense; the model must also tell the tasks apart.
- Cheap test: give few-shot old-task prompts, or run a short OPD pass with A
  as teacher. Fast recovery points to misrouting; slow or partial recovery
  points to damage.

**What to measure** — the studies disagree on *where* to measure drift:
- RL's Razor `[paper 2509.04259]`: the KL between tuned and original policy,
  measured **on the new task**, predicts forgetting across methods. At
  matched new-task accuracy, RL keeps more than SFT because on-policy
  updates prefer solutions close to the original policy.
- OPDArena `[paper 2610.25651]`: change measured **on out-of-domain
  prompts** tracks forgetting more consistently than in-domain change. It
  defines ρ = D_OOD / D_in (JS divergence from the base model); lower ρ
  means the update stays where it was wanted.
- "RL Forgets!" `[paper 2607.04364 — abstract]` gives the same reason: KL
  terms are computed on current-task data, while forgetting is drift on
  prior-task data. RL without an old-task term also forgets.
- Use both: D_in is the price of learning, D_OOD is the waste. **Look for
  low ρ at a fixed new-task gain** `[heuristic]`. Neither number is enough
  alone: shrinking all change also blocks learning, and a model that barely
  moved can show a high ρ with no forgetting (§4 table, base teacher).

## 2. Decision procedure

First ask whether A already has the ability in latent form. Sample K answers
per target prompt and compare Pass@K with Pass@1 (post-training.md §9). The
routing below is `[heuristic]`; each method's evidence is in its section.

| Situation | First choice | Why |
| --- | --- | --- |
| Pass@K clearly above Pass@1, answers verifiable | RL expert branched from A (post-training.md §5), then λ-merge or OPD | the ability only needs sharpening; on-policy change stays small |
| Pass@K near zero, demonstrations exist | Catalyzed finetuning (§3) | information must enter the weights, so make the update transferable |
| Demonstrations exist, model follows in-context examples well, ≥7B | SDFT (§6) | turns off-policy demonstrations into on-policy targets |
| Several abilities at once | One expert per ability from A → multi-teacher OPD into A, with A as self-anchor (§5, §10) | parallel experts never overwrite each other |
| Abilities arrive over months; old experts are gone | OPD with replay toward the previous student (§7) | needs prompts and one snapshot only |
| ~Hundreds of labeled examples | Restrict capacity first (LoRA, peft.md §1) | full FT overfits at this scale |
| A *localized defect* blocks an ability A already has | Diagnose the direction, consider a weight edit (post-training.md §18) | removes an obstacle; adds no ability |
| An earlier stage already caused the loss | OPD from the checkpoint that still had it (post-training.md §21) | the ancestor is a valid teacher |

**Tune the plain SFT baseline for retention first.** Much published SFT
forgetting is a hyperparameter choice `[paper 2611.34579]`. Qwen2.5-7B, tool
use: 5e-5 with batch 64 scored 67.35 and dropped the prior average from 64.97
to 54.26; 1e-5 with batch 16 scored 66.32 and kept 63.54. Tuned this way SFT
was competitive with SDFT. Select on gain **plus** retention, over a small
retention set that includes generative tasks: instruction following, code,
math, and safety fell most, while multiple-choice scores stayed stable. A
related bound says per-step forgetting grows with LR × √loss, so lower the LR
on high-loss batches `[paper 2605.20005 — abstract]`.

Plain SFT with this tuning, followed by a λ sweep, is the baseline every
option must beat.

## 3. Catalyzed finetuning: learn on a simulated pretrained copy, transplant the update

Wu, Chavan, Raghunathan `[paper 2612.34081 v1, 2026-12-21]`. Official code
and every published score: `ChenWu98/catalyzed-finetuning` (Apache-2.0),
read at commit `f5ca54e` (2026-12-23). In this section `[config]` means a
value read from `scripts/train.py`, `scripts/run.py`, `scripts/evaluate.py`,
or `results/main.csv` at that commit.

```
B = briefly finetune A on general pretraining text      # simulated "pretrained" donor
C = finetune B on the new task
A' = A + λ (C − B)                                       # discard the pretraining update B − A
```

**Why B instead of A.** A short pass of next-token training on web text
widens the narrow task prior of A, so the new-task update interferes less.
**Why B instead of the real base model.** Grafting uses the released base as
donor and has the same formula. The base lacks the skills A gained in
post-training and sits farther from A, so it learns less of the new task. On
proof writing grafting even lost AIME accuracy and fell behind SFT + merging.
Catalyzed finetuning also needs no base checkpoint, which many open-weight
releases omit `[paper §2.1, §3.3]`.

**Recipe** `[paper §3.2, App. B; config]` (full finetuning, no LoRA variant tested):

| Knob | A → B (pretraining text) | B → C (new task) |
| --- | --- | --- |
| Data | ≈300M tokens of FineWeb-Edu or DCLM-Baseline, plain text | task data; loss on response tokens incl. thinking (all tokens for document data) |
| Sequence × batch | 4,096 × 32; 2,288 updates | batch 32 (science: 16) |
| Optimizer | AdamW (0.9, 0.95), wd 0.01, clip 1 | same settings, **fresh optimizer state** |
| LR | see the next table | sweep {1e-5, 3e-5, 5e-5} (proofs {1e-5, 3e-5}) |
| Schedule | 45-update linear warmup → constant | cosine, warmup ratio 0.1 (reasoning) / 0.04 (alignment) |
| Epochs | — | 5 (reasoning) / 1 (alignment, ≈40K documents) |
| λ | — | evaluate every checkpoint at {0.25, 0.5, 0.75, 1} |

Released settings `[config]`:
- Single-run defaults (task LR, λ) in `scripts/run.py`: proofs (3e-5, 0.75),
  alignment (1e-5, 0.25), hard math (5e-5, 0.5), science (5e-5, 0.5).
- `scripts/run.py` starts `scripts/train.py` with FSDP on eight GPUs by
  default (`--gpus` 1, 2, 4, or 8; the count must divide the global batch).
  It keeps fp32 master weights, runs bf16 mixed precision, and uses gradient
  checkpointing. Each task has one fixed seed. The data order is seeded per
  epoch, so the run from A and the run from B see the same batches.
- `scripts/evaluate.py`: temperature 1.0 and top-p 1.0 (alignment: 0.6, 0.95,
  top-k 20); up to 32,768 new tokens for math and science, 8,192 for
  alignment.
- Proof and alignment grading calls a paid judge API, and the prepared data
  needs a Hugging Face login `[reported: repository README]`.

**The donor LR is the main knob: it sets how much of A the donor gives up.**

| New task | Donor LR used in the main figure | Reading |
| --- | --- | --- |
| Proof generation (4B) | 3e-6 (DCLM) / 1e-7 (FineWeb-Edu) | the task builds on A's math skill → keep it |
| Hard math, science (1.7B) | 5e-5 | middle ground |
| Installing beliefs (4B) | 5e-4 (DCLM) / 1e-3 (FineWeb-Edu) | the task needs little of A → widen the prior more |

On FineWeb-Edu donors, the ranges 1e-7–2e-5 beat 3e-5–5e-5 for proofs, and
5e-4–1e-3 won for beliefs `[paper §4.1, App. B; figure-level]`. Practical
sweep: {1e-6, 1e-5, 1e-4}, starting low when the new task reuses A's skills
`[heuristic]`.

**Results** `[paper §3.3]`: new-task gain 1.4×–3.8× that of the strongest
baseline per task with no AIME loss, against SFT + merging, replay (4–16
math examples per step), KL to A (weight 0.1 or 1), and grafting. The main
advantage is *more learning* at equal retention, not only less forgetting.

Every published point for SFT + merging, grafting, and both donors is in
`results/main.csv` (180 rows; the replay and KL baselines are not in the
file). Best task score among the points whose AIME is at least that of A
`[config]`:

| Task (model) | A: AIME / task | SFT + merging | Grafting | Catalyzed, FineWeb-Edu | Catalyzed, DCLM |
| --- | --- | --- | --- | --- | --- |
| Proofs (4B) | 75.4 / 16.0 | 24.4 (λ 0.75) | none (AIME ≤ 68.3) | 31.8 (donor 1e-7, λ 0.75) | 31.3 (donor 3e-6, λ 0.5) |
| Alignment (4B) | 71.7 / 69.8 | 70.1 (λ 0.5) | 71.8 (λ 0.25) | 82.6 (donor 1e-3, λ 0.25) | none (AIME ≤ 71.2, task 76.8 there) |
| Hard math (1.7B) | 34.8 / 1.3 | none (AIME ≤ 31.0) | 5.1 (λ 0.5) | 7.0 (donor 5e-5, λ 0.5) | 6.6 (donor 5e-5, λ 0.5) |
| Science (1.7B) | 33.3 / 83.0 | 85.4 (λ 0.5) | 87.8 (λ 0.75) | 89.8 (donor 5e-5, λ 0.5) | 89.7 (donor 5e-5, λ 0.5) |

Read the table with its noise in mind. AIME 2025 has 30 problems. The CSV
lists 8 or 16 attempts per problem, and the same Qwen3-1.7B scores 34.8 and
33.3 in the hard-math and science blocks. The task sets are small as well:
60 proofs × 3 attempts, 200 alignment scenarios × 3, 111 hard-math problems,
200 science questions `[config; paper §3]`.

**λ is the second knob, and λ = 1 is rarely safe** `[config]`:
- Alignment, FineWeb-Edu donor at 1e-3: λ 0.25 gives AIME 66.2–72.9 and task
  82.6–85.1; λ 0.5 gives AIME 17.1–49.6 and task 2.4–14.4; λ ≥ 0.75 gives 0
  on both. DCLM donor at 5e-4: usable to λ 0.5 (AIME 37.9–65.4, task
  78.1–82.2); at λ 1, AIME ≤ 8.8 and task ≈ 0.
- Hard math and science, donor 5e-5: best at λ 0.5. At λ 1 the catalyzed
  model keeps less AIME than plain SFT at λ 1 (7.5–15.4 against 14.6–25.0).
- Proofs, donor 1e-7 or 3e-6: a mild loss at λ 1 (AIME 67.9–75.0).
- Rule `[heuristic]`: the stronger the donor, the smaller the usable λ. Start
  at 0.25 for a donor LR of 5e-4 or more, 0.5 near 5e-5, and 0.75 at 3e-6 or
  less. These match the released defaults. Sweep λ downward before you judge
  a donor.

**AIME can end above A** `[config]`. On hard math, every catalyzed and
grafted point at λ ≤ 0.5 scores above A (37.1–43.3 against 34.8), and every
SFT point scores below (≤ 31.0). On science most catalyzed and grafted
points do (catalyzed 30.4–41.7, grafting 34.6–40.4, against 33.3), while SFT
stays at 31.2–36.2. The paper gives no analysis of this effect. It does not
show that nothing else was lost: AIME is the only retention measure.

**What the ablations rule out** `[paper §3.4–§4.2]`:
- Norm-matched Gaussian noise and gradient-ascent unlearning are much worse
  donors, so weakening A is not the mechanism.
- Music-only text and Tülu 3 chat data do not match general web text across
  tasks, so the donor data must be *broad*.
- Keeping the pretraining update, A + λ(C − A), is strongly worse. Subtract
  B, not A. This is the easiest implementation error.
- Sharpness of the donor does not predict success across tasks.

**Transplant** (compute in fp32, save in bf16 as in the paper; keep A's config
— the paper's 4B base and post-trained models differ in RoPE base):

```python
import torch

@torch.no_grad()
def transplant(a, b, c, lam):
    """a, b, c: state dicts of A, B, C. Returns A + lam * (C - B)."""
    assert a.keys() == b.keys() == c.keys(), "checkpoint keys differ"
    out = {}
    for k, wa in a.items():
        if not wa.is_floating_point():
            out[k] = wa.clone()
            continue
        assert wa.shape == b[k].shape == c[k].shape, k
        out[k] = (wa.float() + lam * (c[k].float() - b[k].float())).to(torch.bfloat16)
    return out
```

Sanity checks `[heuristic]`: λ = 0 must reproduce A; λ = 1 with B = A must
reproduce plain SFT; log ‖C − B‖ / ‖A‖ per tensor. Three checkpoints are
kept at once, so plan disk space.

**Limits to state when citing.** Retention was measured on **AIME 2025
only** — instruction following, code, safety, and multilingual retention are
untested. Models are Qwen3-1.7B and Qwen3-4B in thinking mode, post-trained
heavily with RL. A model with SFT only, a larger model, MoE, LoRA, speech or
multimodal models, and repeated transplants are all untested. No rule for
choosing λ or the donor LR is given beyond the per-task defaults. The
released code trains each task with one fixed seed, so the scores carry no
training-seed spread `[config]`. One configuration was not run: fine-tune
directly from A and subtract the donor, A + λ(C_A − B), where C_A is A
finetuned on the new task. Whether the donor must be the starting point of
the task run is open `[paper: absent from the v1 text and appendices]`. v1
preprint.

## 4. On-policy distillation and forgetting: what the controlled studies agree on

OPD mechanics and preconditions are in post-training.md §15; objectives and
production settings are in §11, §13, §20, §21 there. This section covers
only forgetting.

- **OPD can consolidate experts without broad forgetting**
  `[paper 2612.13544]` (30B-A3B students, RL teachers trained on two of
  three domains, 512 prompts per step, reverse KL). In the distilled domain
  students recovered 97% of the expert gain; in the teacher's *other* domain
  55% arrived with no prompts from it; the held-out domain showed no
  systematic drop, also in longer runs.
- **Prompts drive recovery.** Without in-domain prompts recovery was ≈30%;
  ≈3K in-domain prompts gave 93–98%, and it was flat after ≈100 steps. Buy
  prompt coverage before tokens.
- **Off-prompt transfer cuts both ways.** Whatever the teacher changed
  outside the target also leaks into the student. Audit the teacher's
  off-target behavior before distilling.
- **How the teacher was trained decides selectivity**
  `[paper 2610.25651 — Table 3]`. One Qwen3-4B student, three versions of the
  same Qwen3-8B teacher, step 120 (D in 10⁻² nats):

  | Teacher (Qwen3-8B) | D_in | D_OOD | ρ | Math Δ | OOD Δ |
  | --- | --- | --- | --- | --- | --- |
  | Base | 0.36 | 0.23 | 0.643 | +1.01 | +0.31 |
  | After SFT | 5.39 | 1.18 | 0.218 | +1.87 | −1.92 |
  | After RL (RLVR) | 3.13 | 0.43 | 0.138 | +12.49 | −0.23 |

  The RL-trained teacher gives the most learning per unit of off-target
  change. The base teacher changes little and teaches little. The SFT teacher
  moves the student most and costs the most retention.
- **Retention is inherited, not created.** Students distilled from their own
  RL-trained checkpoint, Self-OPD (RLVR), combined math gains with strong
  retention. Self-OPD from an SFT checkpoint and OPD from larger base
  teachers forgot more `[paper 2610.25651]`.
- **On-policy data alone is not protection** `[paper 2607.01763 — abstract]`:
  on-policy *self*-distillation (SDPO) forgot more than GRPO in continual
  post-training and could collapse, with larger drift in weights and
  responses and amplified formatting artifacts.

## 5. RL experts → OPD back into the SFT model (MiniCPM5 pattern)

Pattern: SFT model A → parallel RL experts, each branched from A → OPD of
all experts into one student. The MiniCPM5-1B and MiniCPM5-2B facts (expert
count, objective, gains, what is not stated) are in post-training.md §13;
the RL recipe behind the 2B experts, JustRL II, is in post-training.md §5.

Why the pattern resists forgetting `[heuristic — synthesis]`:
1. **Isolation.** Each expert optimizes one reward on its own copy. No
   sequential stage can erode another.
2. **Selective teachers.** RL experts from A satisfy both OPD preconditions,
   and RL-trained teachers gave the most learning per off-target change (§4).
3. **Behavior is merged, not weights.** Conflicts are settled per prompt by
   routing to one teacher, not per parameter by averaging.
4. **Free data.** Each expert's RL prompts are reused for distillation.

What it does not give you: an ability A cannot reach by sampling. RL
sharpens what is latent (post-training.md §9). For a missing ability, build
that one expert with §3 or §6 and keep the rest of the pattern.

MiniCPM5 reports no retention ablation. Its evidence is a net gain over the
SFT model, not a measured absence of forgetting.

## 6. Self-distillation from demonstrations (SDFT) and its limit

SDFT `[paper 2601.19897]`: the teacher is the same model with the
demonstration in its context; the student sees only the query; the loss is a
per-token KL on the student's own rollouts.

| Qwen2.5-7B-Instruct | New task: SFT → SDFT | Prior tasks (start 65.5): SFT → SDFT |
| --- | --- | --- |
| Science Q&A | 66.2 → 70.2 | 53.4 → 64.5 |
| Tool use | 63.2 → 70.6 | 56.0 → 65.4 |
| Medical | 35.5 → 40.2 | 60.2 → 65.4 |

- Settings `[paper — Tables 3–4]`: full FT; LR swept {5e-6, 1e-5, 5e-5}, cosine
  with 10 warmup steps, batch {16, 32, 64}, 1–2 epochs, wd 0; **EMA teacher**
  with rate {0.01, 0.02, 0.05}. A frozen teacher underperformed and the live
  student as teacher diverged.
- The paper frames the loss as reverse KL but reports forward KL as best in
  practice. Name the direction you use.
- Cost ≈2.5× the FLOPs and ≈4× the wall-clock of SFT.
- **Scale limit**: SDFT minus SFT was −3.3 at 3B, +4.0 at 7B, +6.9 at 14B. It
  needs strong in-context learning, so do not default to it for a 1–3B
  model.
- It leaked phrases from the hidden context; masking the first few tokens
  helped. It could not install a new mode such as chain-of-thought in a
  non-reasoning model.
- Read together with the SDPO result in §4: self-distillation is safer than
  SFT, not safer than RL.

## 7. Capabilities that arrive one after another; teachers that conflict

**Sequential experts: replay toward the previous student**
`[paper 2611.02746 v3]` (R1-Distill-1.5B; logic → math → code → safety →
instruction following; 14-benchmark average):

| Setup | Steps | Average |
| --- | --- | --- |
| Sequential OPD, no replay | 104 | 42.87 |
| + replay, 7 steps per stage shared by all earlier domains | 132 | 46.66 |
| + replay, 7 steps **per earlier domain** per stage | 174 | 48.95 |
| Joint OPD with all experts | 208 | 49.02 |

- Store only the prompts and the previous-stage model. Old experts and old
  responses are not needed.
- A fixed share per old domain closes the gap to joint training. A shared
  budget does not, because each domain's share shrinks as stages accumulate.
- Added feature-alignment losses helped only when the budget was scarce.
- Settings: LR 1e-5 constant, 32 prompts × 4 responses, student top-16.
  Mostly one training run per setup; differences below ≈0.5 are noise.

**Cheapest replay: the model's own old answers** `[paper 2605.29495 —
abstract]`. Roll out the latest checkpoint on a few old prompts, keep the
answers that pass a reward, and mix them in as ordinary SFT data. On TRACE
with Qwen2.5-7B-Instruct, backward transfer went from −13.93 to −0.65 at a 10%
budget and −2.29 at 1%. No teacher and no extra loss.

**Conflicting teachers: alternate, do not average** — CaMOPD
`[paper 2605.27115]` (recover general ability, preserve a domain). Gradients
of the two goals mostly had negative dot products, so averaging cancels
them. The fix: 3 recovery steps then 1 preservation step, keep the samples
that hold 80% of the teacher–student gap, scale recovery by 2. Role-play 4B:
general 49.07 vs 43.78 and domain 45.00 vs 42.86 for vanilla multi-teacher
OPD. Medical 8B: general 45.84 vs 42.29, domain tied. LR 2e-6, 120 steps,
batch 512.

Diagnostic for any mixed objective `[heuristic]`: log the cosine between the
new-task and the retention gradient. If it stays negative, alternate steps
or separate the stages before raising the replay share.

## 8. "Tune only a few features": what the evidence supports

| Evidence | What it shows | What it does not show |
| --- | --- | --- |
| Weight-Space Programming (post-training.md §18) `[reported]` | one direction written by two MLP layers can gate the final answer | no training, no finetuning baseline, a null result on the second model; it removed an obstacle |
| RL subnetworks `[paper 2505.11711 v2]` | RL leaves 68.5–96.0% of weights unchanged vs 6–15% for SFT; training **only** the found subnetwork matched or beat full training (DPO average 40.3 → 41.9, PRIME 69.8 → 72.2) | the subnetwork spans nearly all matrices and is nearly full-rank, so it is not "a few layers"; it was found *after* a full run; forgetting was not measured |
| **Deletion Tuning** `[paper 2611.10866, NeurIPS 2026]` | learning *which* <0.05% of weights to zero (a mask on MLP gate projections) matched full FT in RL, SFT, and OPD: Llama 8B GSM8K 83.55 vs 83.24, Qwen 14B math 55.43 vs 54.87. Prior tasks stayed within 1 point of base; full FT lost 1.3–3.1, LoRA up to 5.4 | the mask is found by gradient training over all gate weights; 1B lags full FT (54.44 vs 60.50); injecting new knowledge and task sequences untested |
| **Subspace Tuning (SST)** `[paper 2610.22293]` | allow updates only outside the top 99% of singular directions. Qwen3-8B science: SFT 77.6 new / 55.5 prior → 80.1 / 80.0 (base prior 81.0); about 1 point lost at ≥8B; +1.5% step cost | protects weight directions, not named features; small instruct models show a narrower win; project the *applied step*, since projecting the gradient under Adam still leaks |
| RL feature study `[paper 2604.25011, ACL 2026 — abstract]` | a **compact, task-agnostic feature set mediates RL's gains**: disabling it hurts the RL model, amplifying it helps the base. SFT adds many specialized features instead | an analysis plus interventions, not a training method |
| SAE as stethoscope `[paper 2605.28649 — abstract]` | SAEs work for **choosing layers**: raw task vectors in SAE-selected layers raised number theory 29.6 → 39.4 (Gemma-3-4B) | projecting an update *onto* SAE features discarded ≈97% of its energy and gave no gain |
| SAE-guided activation regularizer `[paper 2606.26629]` | penalizing drift of features used by old tasks cut backward transfer loss from −0.185 (LoRA) to −0.041, or −0.012 with replay (Gemma-2-9B, TRACE) | the margin over EWC (−0.060) is within seed noise on Gemma, and EWC retained better on Llama; penalizing everything outside the task features was not tested |
| SAE-FD `[paper 2605.25525 — abstract]` | distilling only active SAE features: 52.70 vs 50.40 average accuracy, 34% less forgetting (LLaMA-2, TRACE) | details not verified here |
| FAC (post-training.md §14) `[paper]` | a few samples that activate *missing* task features replace a much larger set | a data-selection result; little effect on GSM8K / LiveCodeBench; retention not measured |

**Reading** `[heuristic]`:
- **Yes, a small part can be enough — if training chooses it.** The best
  evidence is Deletion Tuning and the RL subnetworks. Picking a few features
  or layers by hand before training has much weaker support.
- A few features can *gate* an answer. This is not the same as a few
  features *containing* the skill. Zeroing weights can only re-route what the
  model already has. Missing knowledge still needs new content.
- Constrain **where old inputs live**, not how many weights move: SST and the
  input-subspace result in §1 protect old behavior with dense updates.
- Sparsity seems to be a *result* of learning near the model's own
  distribution, more than a setting to impose. The subnetwork paper names
  in-distribution data as the main cause and found little effect from KL
  terms or gradient clipping.
- The useful division of labor: **choose data by the features to add (FAC),
  choose the penalty by the features to protect (SAE drift)**. No source
  tests this combination.
- Before relying on one SAE layer for reasoning, note that FAC's single
  mid-layer SAE under-captured multi-step reasoning.

## 9. A frontier LLM as the author of the merge (Astra, Opus)

Question: can GPT-6 Astra or Claude Opus decide *how* to combine A, B, C, or
several experts, instead of one global λ? Background on weight-space
programming (WSP) is in post-training.md §18.

**Short answer.** Use the LLM to *repair or route* an update that gradients
learned, not to replace the training. Three results point the same way:

- *Learn, then edit* `[paper 2612.16706 — abstract]` (robot VLA policy): LoRA
  raised the new task from 20.0% to 73.7% and dropped old tasks from 97.5% to
  26.0%. GPT-6 Astra then wrote a short program that keeps the update active
  on new-task inputs and quiet on old ones. Forgetting fell by 88–94% in four
  independent sessions of under an hour each.
- *Post-hoc repair of LoRA drift on 4B–27B LLMs*
  `[paper 2612.31817 — abstract]`: editing agents could not create the new
  skill, but cut general-text KL drift by up to 94% at equal task accuracy.
  **Independent runs converged on the same closed-form filter** of the LoRA
  input factor, built from domain and general activation covariances
  (Contrastive Covariance Filtering). It targets the same object as §1.
- *Is the LLM needed?* `[paper 2611.34612 — abstract]`: a closed-form,
  retention-protected solver beat LLM editors on several benchmarks, and
  giving it to agents as a tool raised their scores sharply.

Four more results set the limits (all read at abstract level):

- *Not a substitute for RL* `[paper 2612.25872]`: under a matched protocol on
  four reasoning benchmarks, LLM-authored edits improved 1 of 20 settings on
  questions whose base answer already parsed; GRPO improved 12. The gains
  came from rescaling the embeddings of one or two tokens (end of turn,
  answer tags), and constrained decoding matched them.
- *Low repeat rate* `[paper 2612.06726]` (AWE-bench, twelve editor LLMs on
  Qwen3.5-0.8B): of 69 runs, 10 closed three quarters of the gap to a
  reference edit, 4 also passed every numeric gate, and 1 passed the strict
  audit. Over three sessions, 0 of 33 editor–task cells met every gate each
  time.
- *Composition already has a closed form* `[paper 2612.02295]` (SkillVec):
  skill vectors extracted from separately trained LoRA adapters, with their
  sensitivity to common input directions removed, combine by plain addition.
  Six skills on six models: 70.5% average, 9.2 points above the best merging
  baseline, with ≈96% of base general performance kept.
- *Gated neurons scale* `[paper 2612.32829]` (ModelRx): each fix is compiled
  into a self-gated MLP neuron that fires on failure states and stays
  near-silent on healthy inputs, in standalone weights up to 31B (2–13
  neurons per checkpoint), behind code-enforced acceptance gates. It first
  tests whether a non-weight control already solves the problem.

So try the closed-form operators first (the filter above, SkillVec), give the
agent such solvers as tools, and gate every edit on held-out checks.

**How much is there to win by merging RL experts more cleverly?** Often
little on average (abstract level). Two RL specialists from one parent
(AppWorld difficulty 1 and 2, Qwen3-8B) had near-orthogonal task vectors
(cosine 0.06–0.10), and every merge rule tied the jointly trained model
`[paper 2607.16062]`. Merge, mixed RL, and multi-teacher OPD on shared
experts differed by at most 1.4 points on average but by up to 8.6 on a
single benchmark `[paper 2608.27409]`. Coefficients for a merge that will be
distilled are hard to pick in one shot: the benchmark score of a merge did
not predict its result after distillation, and strong settings lay outside
convex averaging `[paper 2609.34745]`. Learning the mixing coefficients
inside the distillation objective reached 94.7% average recovery, against
80.9% for plain multi-teacher OPD from the same start at 1.7B
`[paper 2611.03953]`. Look for the gain in the benchmarks that break, not in
the mean.

**What exists for LLM-driven merging** `[as of 2026-12-24, abstract level]`:
an LLM agent that builds whole post-training pipelines with model merging as
one action (LaMDAgent `[paper 2505.21963]`: +9.0 tool-use points with
instruction following kept), and a declarative plan format for checkpoint
operations that coding agents write and review reliably (BrainSurgery
`[paper 2606.09707]`, 1.7B–32B). **Not found**: an LLM editor that writes the
weight-level merge of several trained LLM experts. Closest evidence on that
question:

*Two tasks in one Qwen2.5-0.5B* `[paper 2611.26841 — Table 19; one run per
cell]`, mean accuracy over both tasks:

| Route | Fine-tuning (Adam / LoRA / rank-1) | LLM editor |
| --- | --- | --- |
| Joint, both tasks visible | 83.7 / 83.0 / 82.5 | Astra 85.0, Gemini 4 Argon 84.2 |
| Sequential, first task not mentioned | 73.8 / 74.2 / 70.7 | Astra 77.4, Gemini 72.4 |
| Sequential, first task in view | 84.4 / 84.0 / 83.6 | Gemini **91.7** (Astra not run) |
| Sum of two separate updates | 44.7 / 46.7 / 73.6 | Astra 56.3, Opus 5.5 47.0, Fable 5.1 42.4 |

- Adding separately made updates mostly breaks both tasks, whoever wrote
  them. This is the failure a smart merge must fix.
- An LLM editor forgets like fine-tuning does **unless it is told what the
  model already holds**. With that information it read the earlier program
  and kept the two apart. The value is in reading and routing, not in a
  better average.

*Structure from the LLM, coefficients from an optimizer*
`[paper 2611.22228]` (diffusion concept editing, not LLMs): the LLM writes a
program that returns a few update directions, including directions built to
leave a protected subspace unchanged; CMA-ES fits the coefficients within 24
evaluations. One-shot Astra programs gained +10.0 points over a hand-written
baseline at equal budget, Opus +2.7 (not detectable). The gain over random
search was +5.6 with an interval that touches zero. A rewrite round raised
the proxy score and **lowered** the real one by 9.7.

**Suggested protocol** `[heuristic — untested for LLM merges]`. Before any
edit, test the non-weight controls: constrained decoding, thinking off,
sampling settings. In two audits they recovered most of an edit's gain
`[paper 2612.25872; 2611.38097 — abstracts]`.
1. *Division of labor.* The LLM proposes structure: tensor groups, which
   directions of Δ to drop, a projection that keeps old-task activations
   fixed. A numeric search fits at most ~8–16 coefficients. Never ask the
   LLM to type weight values.
2. *Show behavior, not raw weights.* Per-block ‖Δ‖, cosine between expert
   deltas, activation drift on old-task prompts, and the score after
   transplanting one block at a time.
3. *Describe what must survive.* List old capabilities with example prompts.
4. *Three splits.* Practice for the editor, dev for selection, a locked set
   used once. Editor-estimated gains shrink on held-out data
   (post-training.md §18).
5. *Equal-budget controls.* Global λ sweep; random per-group coefficients;
   CMA-ES per layer without an LLM. The LLM earns its place only if it beats
   the third one.
6. *Score the file yourself.* Do not accept the editor's summary as a result.
7. *Keep the edit reversible.* Store tensors, directions, and coefficients.

**Which editor?** The comparisons conflict: Astra led in the diffusion study,
Opus 5.5 made the smaller repair in a policy-fixing replication
`[paper 2611.39858]`, and the single-task models behind the table above were
close (Astra 91.6, Opus 5.5 89.8). Run both under
the same budget; do not assume a winner.

**Where it could fit best** `[heuristic — untested]`: repairing what a merge
breaks, not choosing its coefficients. The reliable LLM edits above act on
control behavior: stopping, answer format, mode switching, a gated trigger.
Merging and finetuning tend to damage the same behaviors: the
merge-then-distill recipe adds a stopping correction to keep each expert's
stopping behavior `[paper 2612.28478 — abstract]`, and SFT forgetting
concentrated on generative tasks while multiple-choice scores stayed stable
(§2). So split the post-merge gap into format or termination failures and
content failures before choosing: an edit or a closed-form filter for the
first, a distillation stage for the second (§5). Other candidates: per-block
λ for one catalyzed update (§3), or finding the shared trigger when a merged
model misroutes.

## 10. Combined pipeline for an SFT model

`[heuristic — each step has a source; the full chain is untested]`

1. **Freeze A.** Record every retained capability on A (§11). Keep A as a
   teacher.
2. **Probe** Pass@1 and Pass@K on each target ability (§2).
3. **Build one expert per ability, all branched from A.** Latent and
   verifiable → RL. Missing with demonstrations → catalyzed finetuning; its
   output A + λ(C − B) is the expert.
4. **Audit each expert** for new-task gain, ρ, and off-target loss. Drop or
   retrain an expert whose gain does not justify its D_OOD; the student will
   inherit both.
5. **One expert, acceptable frontier → stop.** Ship the best λ. This is the
   cheapest exit. If general drift remains, filter the update (§9) or train
   with an input-subspace constraint (§8) before adding a stage.
6. **Several experts → multi-teacher OPD.** When all experts share A as
   parent, start the student from a **merge of the experts** instead of A
   `[paper 2612.28478]`: from a strong merge, 25 steps matched the final level
   of prior methods (4–8× fewer steps), and using the merge as an extra
   reference reached 102.5% / 100.0% mean recovery (SmolLM3-3B / Qwen3-4B).
   Plain OPD from a merge can erode domains where the merge already equals
   its teacher, so down-weight penalties on verified answers. Route each
   prompt to one teacher. Reuse expert prompts, ≈3K or more per domain (§4).
   Add a self-anchor stream: old-task prompts scored by frozen A. Start from the
   share, LR, and warmup in post-training.md §20–§21.
7. **Conflict check.** Negative gradient cosine → alternate steps (§7).
8. **Do not add old deltas to a model that has moved on.** An update that
   helped an early checkpoint (+5.9 points) hurt mature ones (−3.8 to −10.0 at
   0.6B–8B); averaging beat addition and same-size distillation there
   `[paper 2612.17722]`. Learn C − B on the *current* A.
9. **Later additions** → the previous student as replay teacher, a fixed
   share per old domain (§7).

Smallest experiment that tests the chain: {SFT, catalyzed} expert × {λ-merge,
OPD into A} on one new task, three seeds, with new-task score, worst
retained score, and ρ. It separates "better update" from "better
consolidation".

## 11. Measurement and stop rules

The retention suite and per-type benchmarks are in evaluation.md §4. For a
capability-add project also log:

| Metric | Definition | Use |
| --- | --- | --- |
| New-task gain | S_new(A') − S_new(A) | must beat plain SFT + λ sweep |
| Worst retained drop | max over k of S_k(A) − S_k(A') | gate on the worst capability; an average hides one collapse |
| D_in, D_OOD, ρ | JS divergence of next-token distributions from A on new-task / old-task prompts | early warning before benchmarks move |
| Flips 1→0 and 0→1 | per-item correct→wrong and wrong→correct against A | averages cancel losses with gains `[paper 2510.17776 — abstract]` |
| Fisher-weighted update size | tr(ΔWᵀ G ΔW Σ), Σ and G from ≈1,000 tokens of general text on A | training-time forgetting monitor without an eval run (§1) |
| λ frontier | both scores at λ ∈ {0.25, 0.5, 0.75, 1} | compare methods by frontier, not by one checkpoint |
| Length and format drift | response length, EOS rate, thinking-tag validity | the first visible sign of misrouting |

Stop rules `[heuristic]`: set the tolerated worst drop before launch, from
A's own seed-to-seed spread. Stop when D_OOD rises while the new-task score
is flat. Re-run A on the suite with the same decoding settings: small sets
such as AIME (30 problems) are noisy, so one run cannot show a small drop.

## 12. Evidence map: two-year literature sweep

Method: arXiv API, 23 topic queries, papers submitted 2024-12-24 to
2026-12-24 (run on 2026-12-24): 2,089 unique papers, 826 whose abstract
covers forgetting or retention in language models, 61 abstracts read in this
step, the central ones read further. Queries covered forgetting, continual
post-training, OPD and self-distillation, merging and task vectors,
weight-space programming, SAEs, replay, null-space methods, and speech. The
general OPD query was cut at the newest 400 of 928; its forgetting-related
subset was complete. A second sweep the same day covered weight-space
programming (95 papers, every title read, about 50 abstracts) and LLM-driven
or closed-form merging (10 more queries). This is a broad sweep, not proof of
completeness.

| Claim | Evidence for | Evidence against or limits |
| --- | --- | --- |
| Direction relative to old inputs drives forgetting, not distance | 2612.02912 (held-out optimizers, causal test); 2612.28623 (a tangent-kernel score ranks which skills will move before training, ICLR 2027); 2610.22293 | small models and LoRA in the first; scaling the whole update back also recovers a lot (2612.03595) |
| Much forgetting is misrouting | 2501.13453; 2502.11019; 2611.26841; 2607.11020 (a forgotten fact is still present) | 2605.28860 finds real circuit disruption under SFT at 3B: both occur |
| RL forgets less than SFT | 2509.04259; 2510.18874 (cause: on-policy data, not the KL term); 2605.28860 | 2607.04364 (RL forgets across diverse multimodal tasks); 2510.21978 (long RLVR regresses general skills) |
| On-policy training is *required* for retention | 2601.19897; 2605.29495 | 2611.34579 (tuned SFT rivals SDFT); 2607.01763 (SDPO forgets more than GRPO); 2610.22293 (SDFT lost 24 points on Qwen3-8B science without a subspace constraint) |
| Constraining the subspace works | 2610.22293; 2512.11391 (null-space RL for safety, ICLR 2026); 2609.34605 (projection between teachers in multi-teacher OPD) | the constraint must hold during training; a good initialization is not enough (2612.02912) |
| Post-hoc repair works | 2605.20296 (keep the spikes of Δ, revert its noise bulk; closed form, ICLR 2027); 2612.31817; 2612.03595 | repairs drift, creates no skill |
| Plain merging prevents forgetting | 2604.01538 (clinical + instruct interpolation) | 2510.17776 (not reliable at scale); 2612.17722 (depends on the recipient) |
| An LLM editor can replace training | 2611.26841 (matches fine-tuning on six short tasks from 16 examples) | 2612.25872 (1 of 20 settings vs 12 for GRPO); 2611.38097 (thinking off recovers 93% of the edit's gain); 2612.31817 (cannot create the skill); 2612.06726 (1 of 69 runs passes a strict audit) |
| Merging RL experts needs a clever rule | 2601.13572 (RL task vectors are sparse and heterogeneous; keep the unique parts); 2612.02295 | 2607.16062 (all rules tie joint RL); 2608.27409 (≤1.4 points on average) |
| Vocabulary matters | 2610.09835: forgetting concentrated in output embeddings of tokens absent from the new data; a larger Adam ε on the output projection alone removed 39–68% | tested up to 12B; recovery after training stayed under 5% |

Items cited here by ID only were read at abstract level unless another
section gives more detail.

**Speech and audio** (relevant to speech.md):
- Spoken-LM training in stages (ASR, TTS, spoken QA): **experience replay was
  the most effective** of replay, model merging, and LoRA down-scaling;
  combinations helped further `[paper 2505.17496, Interspeech 2025 — abstract]`.
- Most speech-aware LMs follow instructions far worse than text LLMs;
  Speech-IFEval separates that loss from speech perception
  `[paper 2505.19037, Interspeech 2025 — abstract]`. Add it to the retention
  suite of any audio-language project.
- No source found applies catalyzed finetuning, SST, or Deletion Tuning to
  audio-language models.

## 13. Conflicts and gaps in the evidence

- **Does OPD forget?** No systematic forgetting with joint multi-domain
  teachers at 30B-A3B (2612.13544); clear forgetting when experts are
  distilled one after another at 1.5B (2611.02746); more than GRPO with a
  drifting self-teacher (2607.01763). The difference is what anchors the old
  domains and how selective the teacher is, not the on-policy sampling
  itself `[heuristic]`.
- **Which divergence matters?** New-task KL (RL's Razor) or out-of-domain
  change (OPDArena). Log both.
- **Catalyzed finetuning vs OPD, SDFT, RL experts, or LLM-authored merges**
  has not been compared in any source read here. Do not claim one beats the other.
- **On-policy or not?** Tuned SFT closing the gap (2611.34579) means that
  comparisons against an untuned SFT baseline can overstate any method here.
  Catalyzed finetuning swept the task LR but not the batch size. Tune the
  baseline yourself.
- **Speech and audio-language models**: §12 lists the only direct evidence.
  Treat every hyperparameter in this file as a text-LLM anchor.
