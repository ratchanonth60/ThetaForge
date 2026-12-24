# Boosting In-Context Retrieval in Gemma 4 E2B by Scaling 1–3 Attention Heads (Zero Training)

> **TL;DR.** Scaling the output columns of **three local sliding-attention heads**—`(23, 0)`, `(23, 6)`, and `(28, 6)`—by `1.5×` in frozen `google/gemma-4-E2B` (1,179,648 weights, **0.0255%** of text parameters, zero gradients, zero fine-tuning, bit-exact rollback) improves counterfactual in-context lookup across **five languages** (`en`, `th`, and unseen `ja`, `ko`, `es`), **three disjoint value vocabularies** (letters, cities, colors), and **three formats** (tables, JSON, natural prose) with **zero regressions** on locked transfer confirmation (+5.47 pp, 21/0) and **+0.0003 to +0.0015 nats/token** change on long-context and published WikiText-2 validation perplexity.
>
> Dissecting the three heads reveals a clean **mechanistic division of labor** between in-context retrieval and parametric memory: **`(23, 0)` alone** (1 of 280 heads, **0.0085%** of parameters) is a dedicated question-entity copier (62–70% attention on the queried entity) that carries almost all direct 1-hop recall (+5.00 pp across 5 languages; zeroing it collapses recall from 126 to 56/160), yet pumping a real-world entity at layer 23 also fires the **parametric factual-recall MLPs in layers 25–29** (+0.542 prior logits). **`(23, 6)`** dampens those L27–28 parametric MLPs (−0.170 prior logits) while **`(28, 6)`** sits *after* L25–28 right before global full-attention layer 29, boosting context readout (+0.181 attention margin) with zero MLP prior injection (+0.002). Together, the three heads maximize accuracy even when context contradicts real-world facts.

---

## 1. Why Late-Head Editing Failed—and What Led Upstream

Gemma 4 E2B (`google/gemma-4-E2B` `@433813a6`, 35 text layers, 8 attention heads per layer, 4.63B unique text parameters) uses a **hybrid attention schedule**: four local sliding-attention layers (window = 512 tokens) followed by one global full-attention layer at layers **4, 9, 14, 19, 24, 29, and 34**.

Every experiment used a strict **counterfactual swap-pair** metric (`both`): each prompt binds 16 keys to 16 single-token values, then swaps the queried key's value with another key. A pair counts as correct only if the model selects the right value **both before and after the swap**. Pre-declared pass criteria, SHA-256 pre-run locks, matched neighbor-head controls (shifting each head index by `+1 mod 8`), removal ablations (`gain = 0`), and bit-exact rollback checks were enforced throughout.

1. **Late output heads failed primary validation.** Direct logit attribution on development locker tables (`en`/`th`, `near` < 512 and `far` > 512 tokens) pointed to late global-attention heads `(29, 2)` and `(34, 7)`. Scaling their `o_proj` columns by `1.5×` on locked validation (`seed 2026122402`, 512 swap pairs) raised immediate first-token hits (`663 → 689`, +2.54 pp, 25 of 26 gains in Thai), but **hurt** counterfactual `both` accuracy (`395 → 390/512`, −0.98 pp, 95% CI −2.34 to +0.20). Strengthening output writers made the model emit a letter sooner instead of a newline, without improving which binding it retrieved.
2. **Tracing query formation pointed immediately before global attention.** Projecting the key-contrast vector (`K_correct − K_partner`) backward through RoPE, `q_norm`, and `q_proj` of readers `(24, 3)`, `(29, 2)`, and `(34, 7)` identified three upstream query writers: **`(23, 0)`** and **`(23, 6)`** (feeding global layer 24) and **`(28, 6)`** (feeding global layers 29 and 34). Crucially, layers 23 and 28 are the **final sliding-attention layers immediately preceding global full-attention layers 24 and 29**. Because they only read the local question at the end of the prompt, their query-writing role is invariant to whether the answer sits 50 tokens or 1,000 tokens back.

```mermaid
flowchart LR
  Q["Local Question Token\n(e.g., Greece / Niran / ZR-0421)"] --> H230["Layer 23, Head 0\n(Sliding: Entity Copier\n62–70% attn on entity)"]
  Q --> H236["Layer 23, Head 6\n(Sliding: Context Framer\n−0.170 MLP prior)"]
  H230 --> L24["Layer 24, Head 3\n(Global Full-Attn Lookup)"]
  H236 --> L24
  H230 --> MLP["Layers 25–29 MLPs\n(Parametric Fact Memory\n+0.542 prior logits if real entity)"]
  H236 -. "dampens L27–28" .-> MLP
  Q --> H286["Layer 28, Head 6\n(Sliding: Post-MLP Query\n+0.002 prior, +0.181 attn)"]
  L24 --> L29["Layers 29 & 34\n(Global Full-Attn Readout)"]
  H286 --> L29
  MLP --> OUT["Final Logits\n(Context Answer vs Real-World Prior)"]
  L29 --> OUT
```

---

## 2. Main Quantitative Results

All evaluations below ran offline in BF16 on `google/gemma-4-E2B` (`@433813a6`, `model.safetensors` SHA-256 `76dc84a5...`) with zero training, zero fine-tuning, and exact post-run weight restoration.

### A. Locker-Table Validation (`seed 2026122403`, 512 pairs) & Free Generation

Scaling `UPSTREAM = ((23, 0), (23, 6), (28, 6))` by `1.5×` passed all 6 pre-declared validation checks (independent audit + all 4 BF16 tie-breaking rules confirmed):

| Arm | Params changed | Both / 512 | Δ vs orig [95% CI] | Fixes / Breaks | 16-way / 1,024 | 1st token / 1,024 | Loss (nats) |
| --- | ---: | ---: | :---: | :---: | ---: | ---: | ---: |
| Original | 0 | 389 | — | — | 838 | 660 | 1.719 |
| **Upstream `× 1.5`** | **0.0255%** | **426** | **+7.23 pp [+5.08, +9.38]** | **39 / 2** | **899** | **694** | **1.547** |
| Neighbor `× 1.5` | 0.0255% | 371 | −3.52 pp [−5.66, −1.56] | 3 / 21 | 799 | 634 | 1.825 |
| Remove (`× 0`) | 0.0255% | 144 | −47.85 pp [−52.15, −43.55] | 2 / 247 | 357 | 317 | 3.116 |

- **Cross-lingual asymmetry on lockers:** 36 of 37 gained pairs came from Thai (`th_near` 88→99, `th_far` 64→89; `en_near` 116→116, `en_far` 121→122). Removing the three heads collapsed Thai (`th_near` 88→8, `th_far` 64→8) while `en_near` retained 91/128.
- **Free generation nuance (`max_new_tokens=48`, 32 tables = 256 prompts):** On `th_far`, the unedited base model often echoes `\nZR-xxxx = ` before retrieving the letter, lifting unedited free-generation accuracy to **246/256** (120/128 pairs). Even near that ceiling, `patch` improved to **250/256** (+1.56 pp, CI [+0.39, +3.13], 4 fixes / 0 regressions, all in `th_near` twins) while `neighbor` fell to **241/256** (−1.95 pp, 0/5).

### B. Locked Out-of-Template, Unseen-Language & Long-Context Confirmation (`seed 2026122404`)

With `UPSTREAM` and `gain = 1.5` completely frozen (zero tuning), we evaluated on a disjoint value domain (**16 single-token cities** paired with person names), **two new formats** (JSON records and natural prose), **unseen Japanese (`ja`)** alongside `en` and `th`, and matched `near`/`far` naturalistic filler = **768 prompts (384 swap pairs)**, plus 32-token free generation (192 prompts / 96 pairs) and 24 multi-paragraph long-context passages (19,378 tokens > 600 tokens each).

| Arm | Both / 384 | Δ [95% CI] (fix/brk) | EN / 128 | TH / 128 | JA (unseen) / 128 | JSON / 192 | Prose / 192 | Free gen / 192 (both / 96) | Long-ctx `≥512` NLL (EN / TH / JA) |
| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| Original | 319 | — | 122 | 88 | 109 | 150 | 169 | 155 (70) | 3.068 / 1.849 / 2.302 |
| **Upstream `× 1.5`** | **340** | **+5.47 pp [+3.13, +8.07] (21/0)** | **125** | **97** | **118** | **159** | **181** | **165 (75)** | **3.069 / 1.849 / 2.303** |
| Neighbor `× 1.5` | 309 | −2.60 pp [−4.17, −1.30] (0/10) | 120 | 83 | 106 | 147 | 162 | 148 (66) | 3.071 / 1.849 / 2.304 |
| Remove (`× 0`) | 62 | −66.93 pp (0/257) | 23 | 22 | 17 | 17 | 45 | — | 3.078 / 1.853 / 2.308 |

- Passed **9/9** pre-declared criteria with **zero regressions** (`21/0` on `both`, `62/0` on 1st token).
- Unseen **Japanese** gained **+7.03 pp** (+9 pairs, CI [+3.13, +11.72], 0 regressions), matching Thai (+7.03 pp); English prose reached **64/64 (100%)**.
- Free generation rose **+5.21 pp** on swap pairs (`70 → 75/96`, 6 fixes / 1 regression; prose `31 → 36/48`, Japanese `24 → 27/32`), while `neighbor` fell −4.17 pp (`0/4`).
- Long-context NLL past 512 tokens shifted by at most **+0.0015 nats/token**, and 64-token continuation 4-gram repetition stayed flat (`0.0246 → 0.0273`).

### C. One Head of 280 (`(23, 0)`) vs 3 Heads (`UPSTREAM`) Across Five Tasks & WikiText-2

Open-dev subset ablation (`seed 2026122401`) revealed that **head `(23, 0)` alone** (393,216 parameters = **0.0085%** of text weights) drove a smooth, monotonic gain curve from `1.0 → 2.5×` (`both` `103 → 111 → 114 → 115 → 115 → 117/128`), whereas zeroing negative-attribution heads `(26, 0)` and `(29, 0)` degraded dev `both` (`103 → 99`).

We locked a 5-task confirmation suite (`experiments/gemma_single_head.py`, fixed `gain = 1.5`) spanning **5 languages (`en/th/ja` + unseen `ko/es`)** on a third disjoint vocabulary (**16 single-token colors**), **state updates**, **2-hop chaining**, **parametric capitals vs counterfactual overrides**, and **published WikiText-2 validation perplexity** (32 × 1,024-token blocks = 32,736 real Wikipedia tokens):

| Arm | Params | 5-lang colors / 160 (EN/TH/JA/KO/ES) | Updates / 48 (stale) | 2-hop / 48 | Param / 16 | Override / 32 (prior) | WikiText-2 PPL (far NLL) |
| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| Original | 0 | 126 (29/19/30/29/19) | 48 (0) | 31 | 16 | 17 (1) | 7.903 (1.9061) |
| **Single `(23, 0)`** | **0.0085%** | **134** (30/21/30/29/**24**) | **48 (0)** | 30 | 16 | 14 (5) | **7.906 (1.9064)** |
| **Upstream (3 heads)** | **0.0255%** | **132** (30/21/30/29/22) | 47 (1) | 31 | 16 | **18 (2)** | 7.909 (1.9064) |
| Neighbor `(23, 1)` | 0.0085% | 124 (29/18/30/29/18) | 48 (0) | 30 | 16 | 16 (1) | 7.908 (1.9066) |
| Remove `(23, 0)` | 0.0085% | **56** (13/3/22/14/4) | 48 (0) | **16** | 16 | **6** (0) | 7.930 (1.9098) |

- **`single (23, 0)` passed all 7/7 pre-declared criteria:** +5.00 pp on 5-language color lookup (CI [+1.88, +8.13], 8 fixes / 0 regressions; unseen Spanish **19 → 24/32**), 48/48 state updates (0 stale), 16/16 parametric capitals, and **+0.00032 nats** on WikiText-2 validation (+0.00029 past 512 tokens). Zeroing `(23, 0)` alone destroyed 5-language lookup (`126 → 56/160`, −43.75 pp).

---

## 3. Mechanistic Dissection: Why `(23, 0)` Amplifies Real-World Priors and How `(23, 6)` + `(28, 6)` Rescue Context Faithfulness

On counterfactual overrides (*"In this fictional atlas, the capital of Germany is Paris. What is the capital of Germany?"*), `single (23, 0)` lowered NLL of the fictional answer yet **still flipped** `Greece → Athens`, `Ireland → Dublin`, and `Germany → Berlin`, raising prior picks from `1 → 5`—while 3-head `upstream` flipped all three back to the fictional answer (`18/32`, prior picks `2`).

Running a complete 8-subset causal ablation on both the recorded 64-prompt override (`rec64`, 32 pairs) and a fresh 192-prompt trilingual `near`/`far` override (`fresh192`, 96 pairs, `seed 2026122409`), alongside attention-pattern anatomy and layer-by-layer **Direct Logit Attribution (Attn vs MLP, layers 23–34)** onto `logit(fake) − logit(true_prior)`, exposes the exact mechanism:

| Subset (`× 1.5`) | `rec64` both / 32 (prior) | `fresh192` both / 96 (prior) | `fresh192` mean `log P(fake)−log P(prior)` | EN DLA `ΔAttn (fake−prior)` | EN DLA `ΔMLP prior` | EN DLA Total `Δ(fake−prior)` |
| --- | :---: | :---: | ---: | ---: | ---: | ---: |
| Original | 17 (1) | 63 (6) | +1.517 | 0.000 | 0.000 | 0.000 |
| `only_23_0` | 14 (5) | 65 (8) | +1.490 | +0.165 | **+0.542** | **−0.410** |
| `only_23_6` | 15 (1) | 65 (4) | +1.563 | +0.048 | **−0.170** | **+0.154** |
| `only_28_6` | 17 (1) | 64 (5) | +1.544 | **+0.181** | −0.096 | **+0.148** |
| `h23_6_28_6` | 16 (1) | 64 (4) | **+1.595** | +0.186 | **−0.288** | **+0.281** |
| **`all_three` (`UPSTREAM`)** | **18 (2)** | **67 (5)** | **+1.556** | **+0.322** | +0.282 | −0.136 |

1. **`(23, 0)` is a dedicated question-entity copier:** At the final token (`Capital:`), `(23, 0)` places **62.2% (`near`) to 69.6% (`far`)** of its attention mass directly onto the queried entity token (`Greece`, `Germany`), compared to only **12.7–20.9%** for `(23, 6)` and **6.9–11.8%** for `(28, 6)`. Copying the raw country token into layer 23 feeds global lookup head `(24, 3)` (lifting `far` retrieval and non-English languages), **but simultaneously triggers parametric factual-recall MLPs across layers 25–29** (`L25 +0.111`, `L26 +0.072`, `L27 +0.114`, `L28 +0.173`, `L29 +0.085`; sum **`+0.542` prior logits**).
2. **`(23, 6)` suppresses the L27–28 parametric MLP prior:** Scaling `(23, 6)` reduces MLP prior logits by **`−0.170`** (concentrated in L27 `−0.066` and L28 `−0.063`) and increases net `fake − prior` margin (`+0.154`).
3. **`(28, 6)` bypasses layers 25–28 completely:** Positioned at layer 28—*after* the L25–28 parametric MLP recall block and immediately before global full-attention layer 29—`(28, 6)` injects virtually zero parametric prior (`total prior = +0.002`) while boosting global attention readout in L29 (`+0.098` fake, `+0.005` prior) and L34 (`+0.186` fake, `+0.082` prior; total `ΔAttn diff = +0.181`).
4. **Why `all_three` wins overall under conflict:** Combining all three cuts `(23, 0)`'s MLP prior surge nearly in half (`+0.542 → +0.282`) while doubling the global attention `fake − prior` boost (`+0.165 → +0.322`, with L29 Attn contributing `+0.179` fake and `+0.000` prior), achieving the highest counterfactual accuracy on **both** datasets (`18/32` and `67/96`) with lower prior interference than baseline (`6 → 5`).

---

## 4. Why Scalar `1.5×` Works Cross-Lingually: Geometry, Low-Rank Subspace, and Automatic Discovery (Algorithm 1)

### A. Cross-Lingual Shared Direction + Magnitude Deficit (5 Languages)

Measuring the post-norm residual vectors emitted by `(23, 0)`, `(23, 6)`, `(28, 6)` and neighbor control `(23, 1)` on 16 parallel entity queries across `en`, `th`, `ja`, `ko`, and `es` (`runs/gemma-recall/geometry_svd.py`) reveals a clean geometric explanation for why an isotropic `1.5×` scalar helps unrelated scripts simultaneously:

| Head | Distance | Centered cosine vs EN (`th / ja / ko / es`) | Centered norm ratio vs EN (`en / th / ja / ko / es`) |
| --- | --- | :---: | :---: |
| **`(23, 0)`** | `near` | **0.894 / 0.921 / 0.919 / 0.905** | 1.00 / 1.24 / 1.51 / 1.35 / 1.00 |
| **`(23, 0)`** | `far` | **0.773 / 0.902 / 0.910 / 0.904** | 1.00 / **0.655** / 1.25 / 1.11 / **0.855** |
| **`(23, 6)`** | `far` | **0.875 / 0.924 / 0.944 / 0.935** | 1.00 / **0.452** / 1.15 / 1.05 / 0.952 |
| **`(28, 6)`** | `far` | **0.845 / 0.865 / 0.869 / 0.883** | 1.00 / **0.443** / **0.654** / **0.689** / **0.775** |
| `(23, 1)` (neighbor) | `far` | 0.325 / 0.637 / 0.613 / 0.639 | 1.00 / 0.723 / 1.06 / 0.949 / 0.930 |

All three query heads already project entity queries across Latin, Thai, Japanese, Korean, and Spanish into a **tightly shared cross-lingual direction** (`0.84–0.94` centered cosine with English, vs `0.33–0.64` for neighbor `(23, 1)`), while suffering a strong **magnitude deficit** at distance—most acutely in distant Thai (`0.655×` in `(23, 0)`, `0.452×` in `(23, 6)`, `0.443×` in `(28, 6)`) and Spanish (`0.855×` in `(23, 0)`, `0.775×` in `(28, 6)`). Multiplying `(23, 0)` by `1.5×` directly restores distant Thai's query norm (`0.655 × 1.5 = 0.98 ≈ 1.00`) without rotating the shared cross-lingual subspace.

### B. Low-Rank Causal Concentration of `W_O^(23, 0)`

Although `W_O^(23, 0)` (`1536 × 256`, sliding head dimension 256) has a high effective rank (`169.6` by spectral entropy), scaling only its top-`r` singular directions (`W + 0.5 U_r Σ_r V_r^T`) on open dev `2026122401` shows the retrieval boost is strongly concentrated in the leading singular subspace:

- **Top-16** singular vectors (25.3% energy, 28,672 low-rank floats = **0.0006%** of text parameters): `both` `103 → 111/128` (+6.25 pp)
- **Top-64** (61.2% energy): `both` `112/128` (+7.03 pp, **90%** of full NLL reduction: `1.656 → 1.489` vs full `1.471`)
- **Top-128** (83.0% energy): `both` `113/128` (+7.81 pp, matching full rank 256: `113/128`, NLL `1.473` vs `1.471`)
- **Causal control `drop_top_64`** (scaling the remaining 192 orthogonal singular directions, 38.8% energy): only `+1.56 pp` (`105/128`, NLL `1.639` — just 10% of the NLL drop)

### C. Architecture-Agnostic Automatic Discovery (Algorithm 1)

[experiments/query_head_discovery.py](../experiments/query_head_discovery.py) implements **Algorithm 1** without any hardcoded layer or head indices (supporting both hybrid shared-KV models like Gemma 4 and standard GQA models like Qwen/Llama): (1) identify global reader heads on 32 calibration prompts; (2) invert RoPE and trace backward query-margin contributions from each reader to upstream heads; (3) classify top candidates on 16 override prompts into `entity_copier` (`α_entity ≥ 0.35`, `ΔMLP_prior > 0.1`) vs `prior_safe_booster` (`Δmargin > 0`, `ΔMLP_prior ≤ 0.02`).

Run **blindly** on `google/gemma-4-E2B` in **25.7 seconds** (zero gradients):
- Stage 1–2 recovered the repeated hybrid boundary motif across depth: `(18, 7) → (19, 1)`, `(23, 0)/(23, 6) → (24, 3)`, and `(28, 6)/(24, 7) → (29, 5)`.
- Stage 3 automatically recovered **`minimal_edit = [(23, 0)]`** (`entity_attn = 0.584`, `ΔMLP_prior = +0.659`) and proposed **`balanced_edit = [(23, 0), (18, 7), (24, 7)]`** (pairing `(23, 0)` with two strong prior-dampening heads: `(18, 7)` `ΔMLP_prior = −0.350`, and `(24, 7)` `ΔMLP_prior = −0.662`).
- Evaluated on unseen `fresh192` counterfactual overrides, blind **`algo1_balanced`** achieved the highest accuracy (**68/96**, vs `manual_upstream` 67/96, `original` 63/96, `algo1_neighbor` 62/96), **halved prior picks (`6 → 3`)**, and raised mean `fake − prior` margin by **+0.392 nats** (`+1.517 → +1.909`, vs `+1.556` for `manual_upstream`).

---

## 5. Honest Boundaries & Open Questions

- **Not a multi-hop or prefix-disambiguation fix:** Head `(23, 0)` is *necessary* for 2-hop retrieval (`31 → 16/48` when removed) and lowers NLL (`2.327 → 2.167`), but scaling it by `1.5×` does not raise 2-hop accuracy (`30/48`; `upstream` `31/48`). Likewise, on English same-number `twins` tables (`ZR-6179` vs `XZ-6179`), all 21 baseline swap-partner errors remained 21/21 under `UPSTREAM`.
- **Single-head vs 3-head recommendation:** Use **`single (23, 0)`** (0.0085% of weights) for minimal arbitrary-entity 1-hop lookup; use **`UPSTREAM = ((23, 0), (23, 6), (28, 6))`** (0.0255% of weights) whenever prompts may contradict memorized real-world knowledge.
- **Single model tested so far:** All results are on base `google/gemma-4-E2B`. Testing whether the analogous last-sliding-layer query heads exist in instruction-tuned checkpoints (`gemma-4-E2B-it`) and larger scales (`gemma-4-E4B`, where full-attention layers sit at `5, 11, 17, 23, 29, 35, 41` and candidate query layers are `22, 28, 34`) is the natural next step.

---

## 6. Reproduction

```bash
python -m unittest discover -s tests -p 'test_gemma*.py'
python -m unittest discover -s tests -p 'test_query_head_discovery.py'
python -m experiments.query_head_discovery --device cuda --output runs/algorithm1.json
python -m experiments.gemma_recall validate --site upstream --device cuda --output-dir runs/early-validation
python -m experiments.gemma_transfer --device cuda --output-dir runs/transfer-confirmation
python -m experiments.gemma_single_head --device cuda --output-dir runs/single-head-confirmation
```

Full protocol details, lock hashes, and audit scripts live in [docs/GEMMA-RECALL.md](GEMMA-RECALL.md).
