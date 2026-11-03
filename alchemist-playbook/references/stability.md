# Stability: loss spikes, divergence, precision

Verification tags: `[config]`, `[paper]`, `[reported]`.

## Contents
1. Spike triage SOP (do this first)
2. Spike taxonomy and causes
3. The optimizer stability stack
4. The architecture stability stack
5. MuonClip and modern optimizers
6. Precision rules (bf16 / fp16 / FP8)
7. Monitoring: the minimal dashboard
8. Predicting instability before the big run

## 1. Spike triage SOP

When a user reports a spike or NaN, walk this order:

1. **Characterize**: single spike that recovers, repeated spikes, or
   divergence? Pull loss AND grad-norm curves. Grad-norm precedes loss.
2. **Rewind + skip** (the proven emergency fix): restart from the last good
   checkpoint and skip the offending data window. PaLM: rewind ~100 steps
   before the spike, skip 200–500 batches — spikes did not recur `[paper]`.
   OLMo applied the same data-skip practice `[paper]`. Note PaLM's finding:
   the same batches on a *different* checkpoint did not spike — it is a
   batch×state interaction, so skipping is legitimate, not data denial.
3. **If spikes repeat**, stop firefighting and fix the stack: §3 then §4.
4. **If NaN (not spike)**: almost always precision or a div-by-zero
   (attention mask rows fully masked, log(0) in a custom loss, fp16
   overflow). Check §6 before touching LR.

## 2. Spike taxonomy

| Pattern | Mechanism | Primary fix |
| --- | --- | --- |
| Spike at warmup end | LR peaks before optimizer state is calibrated | longer warmup; lower peak LR |
| Random spikes mid-run, recover | bad batch × stale Adam second moment | β₂ 0.95; rewind+skip; data cleaning |
| Spikes correlated with batch-size/seq change | effective-LR shift | re-warm LR briefly after batch jumps `[heuristic]` |
| Slow logit growth → blowup | attention-logit or output-logit divergence | QK-norm; z-loss; see §4 |
| Late-run spikes at large scale | LR too high for late loss landscape | check schedule actually decays; Wortsman: instability grows with scale at fixed LR `[paper]` |
| Immediate NaN step 1 | init/precision/mask bug | overfit-1-batch test; fp32 norms |
| Recurring spikes in a large MoE that rollbacks do not cure | outliers in the MoE layers, amplified by the router ("vicious cycle induced by routing") | Anticipatory Routing + SwiGLU clamping (§5, DeepSeek-V4 `[paper 2606.19348]`) |

## 3. Optimizer stability stack (cheap, do first)

- **β₂ = 0.95** (from 0.999). Long second-moment memory is the spike
  amplifier at scale. LLaMA, OLMo, DeepSeek all ship 0.95 `[paper/config]`.
- **ε = 1e-8** (from 1e-5). OLMo 2 found large ε distorts updates;
  config-verified `[config]`. DeepSeek-V4 and V4.1-Flash run their residual
  AdamW group (norms, non-matrix params) at **ε = 1e-20** `[paper
  2606.19348, 2609.19969]` —
  the rule is "small enough not to bias updates", not one specific decade.
- **Global grad clip 1.0** — universal. If clip events are frequent
  (>~1% of steps) the LR is too high; clipping is a seatbelt, not a brake
  `[heuristic]`.
- **Warmup**: 2000 steps standard; 8000 at 405B `[paper]`; OLMo 2 counts
  8.4B tokens `[config]`. Under-warmup shows up as warmup-end spikes.
- **Weight decay 0.1**, applied decoupled (AdamW); commonly skipped for
  norms/embeddings. PaLM instead used dynamic wd ∝ lr² `[paper]` — exotic,
  do not recommend by default.

## 4. Architecture stability stack (ranked by evidence)

1. **QK-norm** — RMSNorm on queries and keys before attention. Direct
   anti-dote to attention-logit growth. Adopted by OLMo 2 `[paper]`;
   validated at small scale by Wortsman et al. 2309.14322 `[paper]`.
   Caveat: changes attention dynamics slightly; adopt at run start, not
   mid-run.
2. **z-loss** — auxiliary `c·log²Z` on the softmax normalizer keeps output
   logits bounded. PaLM c=1e-4 `[paper]`; OLMo 2 c=1e-5 `[paper]`,
   OLMo-core 32B script ships 1e-5 `[config]`.
3. **Norm placement** — OLMo 2 reordered to normalize each sublayer's
   *output* before the residual add (keeps the residual stream clean while
   bounding sublayer output scale) `[paper]`.
4. **Embedding protection** — GLM-130B shrank embedding-layer gradients
   (α=0.1) to stop early spikes `[paper]`; "Spike No More" (2312.16903)
   argues for scaled embeddings (×√d) + small init `[paper]`.
5. **Init** — OLMo 2: plain normal(0, 0.02) everywhere beat clever scaled
   inits for stability `[paper]`.
6. **fp32 in norms and softmax** — RMSNorm/LayerNorm statistics and
   attention softmax in fp32 even under bf16 autocast (standard in
   Megatron/OLMo stacks) `[reported]`.

## 5. MuonClip and modern optimizers

- **Muon** (orthogonalized momentum via Newton–Schulz, applied to 2D weight
  matrices; AdamW retained for embeddings/norms/head). Moonlight
  `[paper 2502.16982]`: Muon reached AdamW-comparable loss with ≈52% of the
  FLOPs (~2× compute efficiency) at 16B-MoE/5.7T-token scale, but required
  (a) weight decay (0.1, including on RMSNorm γ) and (b) rescaling updates
  to match AdamW's typical update RMS (~0.2) so one global LR works across
  parameter shapes.
- **MuonClip / QK-Clip** (Kimi K2 `[paper 2507.20534]`): Muon plus a
  per-head clip on query/key projection weights whenever max attention
  logit exceeds τ=100. K2 (1T-param MoE, 32B active) pretrained on 15.5T
  tokens with **zero loss spikes**; max logits hit the τ=100 cap early,
  then naturally decayed below it after ~30% of training.
- **Muon Split** (GLM-5 `[paper 2602.15763]`): with MLA attention, Muon's
  matrix orthogonalization applied to the whole fused up-projections
  (W^UQ/W^UK/W^UV) underperformed GQA; splitting these matrices **per head**
  and orthogonalizing each head's block independently let per-head weights
  update at their own scales, closed the MLA-vs-GQA quality gap, and — the
  stability payoff — kept attention-logit scale flat through a 28.5T-token
  pretrain **without any clipping strategy**. Contrast with K2 above: both
  are trillion-scale Muon+MLA runs; K2 bolted on QK-Clip (τ=100), GLM-5
  restructured the orthogonalization so no clip was needed.
- **Muon at 1.6T with no clip at all** (DeepSeek-V4 Pro / Flash `[paper
  2606.19348]` — the configuration V4.1-Flash "builds upon"): Muon
  (Nesterov momentum 0.95, decoupled wd 0.1) on every weight matrix, update
  RMS rescaled to **0.18** so the AdamW LR — 2.0e-4 Pro / 2.7e-4 Flash — is
  reused as-is; per step the orthogonalised matrix is scaled by
  √max(n, m) · γ and applied as W ← W(1 − ηλ) − ηO. AdamW (0.9, 0.95,
  ε 1e-20, wd 0.1) covers the embeddings, the prediction head, all RMSNorm
  weights, and the static biases and gates of the mHC modules (the
  training-setup section lists only the first three; the optimizer section
  adds the mHC terms). Orthogonalisation is a **hybrid Newton–Schulz**: 10
  iterations, the first 8 with (a, b, c) = (3.4445, −4.7750, 2.0315) for
  fast convergence, the last 2 with (2, −1.5, 0.5) to pin singular values
  at 1; it is stable in BF16 matmuls, so MoE gradients are synchronised in
  stochastically rounded BF16 (all-to-all + local FP32 sum rather than a
  ring reduce-scatter). **No QK-Clip**: RMSNorm on each query head and on the
  single compressed KV entry "effectively prevents attention logits from
  exploding" — the third trillion-scale Muon answer to logit growth: K2
  clipped, GLM-5 split per head, V4 normalised. Not head-wise and no
  Sinkhorn-momentum; both are V4.1-Flash additions (next bullet). **Spikes
  still happened** and were traced to MoE outliers that routing amplified;
  rollbacks alone "do not prevent the recurrence". Two fixes, mechanism
  admittedly not understood: **Anticipatory Routing** — routing indices
  computed with the parameters from step t − Δt (cached from a look-ahead
  forward pass, ≈20% wall-clock while on), auto-enabled after a short
  rollback whenever a spike is detected and switched off again later, "all
  without compromising model performance"; and **SwiGLU clamping** — linear
  branch clamped to [−10, 10], gate capped at 10, on for the whole run of
  both models. Gradient clipping is never mentioned.
- **Head-wise Muon with an RMS-matched LR** (DeepSeek-V4.1-Flash `[paper
  2609.19969]`; the V4 block above with the changes below): Muon (Nesterov momentum 0.95, decoupled wd 0.1) on every
  linear matrix with the update RMS rescaled to **0.18** so the AdamW
  learning rate (2.6e-4) is reused as-is ("close to the factor 0.2 used in
  Moonlight"); Q/K projections orthogonalized **per head** (the same per-head
  logic as GLM-5's Muon Split; the paper also cites Kimi-K3) — "head-wise
  Muon outperforms vanilla Muon". AdamW (0.9, 0.95, ε 1e-20, wd 0.1) only
  for RMSNorm weights and other non-matrix parameters. Embeddings, output
  head, and Engram tables use a **Sinkhorn-balanced momentum update** (K = 11
  alternating row/column normalizations, τ = 1e-3 row mask, no weight decay,
  Nesterov, same 0.95 momentum and 0.18 RMS): one momentum buffer,
  "empirically outperforming Adam". Outcome: 45T tokens "with no
  instability"; gradient clipping is never mentioned in the report.
- Guidance: for AdamW users with logit-growth symptoms, QK-norm (§4) is the
  established fix; QK-Clip is the Muon-ecosystem equivalent. Do not switch
  optimizer families mid-run.

## 6. Precision rules

- **bf16 everywhere, fp32 where it counts**: master weights and gradient
  all-reduce in fp32 (OLMo-core ships `reduce_dtype: fp32` `[config]`),
  norms/softmax fp32.
- **fp16 is legacy-hazard**: needs dynamic loss scaling; silent overflow
  caused BLOOM-era instabilities — BLOOM-176B chose bf16 for this reason
  `[paper]`. If a user is on V100s (fp16-only), keep loss-scale logs on the
  dashboard.
- **FP8 is real but not free**: DeepSeek-V3 trained with FP8 GEMMs using
  fine-grained (tile/block-wise) scaling and higher-precision accumulation
  `[paper]`. Without those two ingredients, expect divergence. The HF
  Ultra-Scale Playbook's systematic runs also found FP8 less stable than
  bf16 `[reported]`. Recommend FP8 only with a framework that implements
  per-tile scaling (e.g., DeepSeek-style or Transformer Engine), never as
  a flag flip.

## 7. Monitoring: the minimal dashboard

Log every N≤50 steps: loss, global grad-norm, LR, tokens-seen, throughput;
every ~1000 steps: val loss on a frozen slice (OLMo cadence `[paper]`).
If instability is suspected, add: max attention logit per layer, output
logit max/mean, loss-scale (fp16), and clip-event rate. Alert thresholds
`[heuristic]`: grad-norm > 3× running median; max attention logit > 50 and
rising (K2 clipped at 100); clip rate > 2% of steps.

## 8. Predicting instability cheaply

Wortsman et al. 2309.14322 `[paper]`: small models at high LR reproduce
large-model instabilities (attention-logit growth, output-logit
divergence). Practical transfer: before a big run, sweep LR ×{1, 2, 4, 8}
on a proxy (~100M–1B); if the LR-vs-loss bowl is narrow or QK-norm/z-loss
visibly widen it, ship the stability stack in the big run. The same paper
validated that QK-norm and z-loss extend the trainable LR range — the
basis for treating them as default-on at ≥30B scale `[heuristic]`.
