# Editing attention in Gemma 4 E2B

## Validation protocol, 2026-12-24

Use the pretrained [Gemma 4 E2B](https://huggingface.co/google/gemma-4-E2B/tree/433813a669639fd7eaa83155828e9000ed357d53) base model. Freeze all parameters. Work in BF16 with the original tokenizer and eager causal attention. The [runner](../experiments/gemma_recall.py) loads the multimodal checkpoint locally and runs text only. On a 6 GB GPU the per-layer embedding table stays on CPU. The device hooks transfer the requested rows without changing their values.

**Hypothesis.** Two late attention heads contribute directly to the difference between a correct letter and its alternative. Increasing their output may help the model use a binding in the prompt. [Wu et al.](https://arxiv.org/abs/2404.15574) motivate looking at individual heads. The locations below come from our development data.

### Intervention

Indices start at zero. Multiply the following columns of the attention output projection by 1.5. A head occupies one consecutive block of input columns of `o_proj.weight` because the model concatenates the heads before applying the projection.

| Arm | Layer 29 | Layer 34 |
| --- | --- | --- |
| Original | unchanged | unchanged |
| Patch | head 2, columns 1024–1535 | head 7, columns 3584–4095 |
| Neighbor | head 3, columns 1536–2047 | head 0, columns 0–511 |
| Remove | zero head 2 | zero head 7 |

The neighbor control shifts each head by one modulo eight. Removal tests dependence on these heads. Only the patch can be selected. Each edit touches 1,572,864 entries across two 1,536 × 512 blocks. Enforce the 0.1% limit against unique text parameters, including the per-layer embeddings. Use no gradients, fitting, LoRA or automated weight search. The original file stays untouched. Restore by copying the original bits even on exceptions, verify the complete text state hash and repeat the first table after rollback.

### Questions

- Seed 2026122401 supplies 32 development tables. Seed 2026122402 supplies 128 validation tables. Each table associates 16 different locker identifiers with a permutation of 16 single-token letters. Query positions cover all 16 rows equally.
- Half the tables have distinct numbers. In the other half, each number appears twice under different prefixes. Ask for the same key after exchanging its value with another one. For repeated numbers, exchange the values of the two matching numbers.
- Use Thai and English versions of each question. Present the table close to the question and again separated by 80 unrelated serial numbers. Verify that the correct code is inside or outside the 512-token sliding window as specified. Global attention remains available.
- Each arm gets the same 1,024 validation prompts in the same order, one forward pass per prompt in batches of two. Supply only the question and table. All scoring uses the distribution at the final colon. No prompt-specific patch or Python answer substitution.

### Decision

The primary measure counts a **pair** only if both original and swapped answers are correct when choosing among the 16 code tokens. Each table contributes four pairs. Also report individual 16-way accuracy, unrestricted next-token accuracy (including a leading space), and mean negative log probability of the correct token under the full vocabulary. A preamble or newline can cost a first-token point even if the model would answer correctly later.

Compute paired percentage-point changes and percentile 95% intervals with 5,000 [bootstrap](../experiments/compare_vision.py) draws, seed 20261216. Resample whole tables, keeping the two languages, both distances and both assignments together. Report the counts fixed and broken.

Keep the original unless **all** of these validation conditions hold.

1. The lower bound on the primary change versus original exceeds zero and the patch beats the neighbor on the primary count.
2. Full-vocabulary first-token accuracy and individual 16-way accuracy each match or exceed the original.
3. Next-token loss on [24 authored sentence pairs](../examples/gemma/language.tsv) increases by at most 0.02 nats per token in each language. Score all tokens after BOS, starting a new context for every sentence. This small regression check cannot establish general language quality.

These decisions use validation data. A claim of generalization requires separately authorized confirmation on fresh questions.

## Development notes

On the first 16 tables (128 prompts), completing a row like `ZR-0421 =` gave **128/128** correct. Keeping the assignments and asking in words gave **94/128** immediately correct. On the 32 distant Thai prompts the model emitted the correct letter first only twice, but picked it 27 times among the 16 letters. Its other first tokens were the start of the identifier or a newline. That gap is why the primary criterion checks the selected code after a swap.

We looked at two signals at the last prompt token.

- **Reading the answer.** Layer 24 head 3 assigned the most attention to the correct letter, averaging 0.538 nearby and 0.450 at a distance. Zeroing its output reduced immediate correct answers to 51. Scaling its output by 1.5 raised them to 95.
- **Writing the answer.** For each head we projected its contribution to the residual stream onto the output embedding difference between the two possible correct letters in a swap. We applied the observed normalization factors and intervening layer scalars, holding other paths fixed. Layers 34 head 7 and 29 head 2 contributed the largest average direct margins before logit soft-capping. This attribution omits indirect effects. The intervention measures the actual change.

| Development, same 128 questions | First token | 16-way | Both of a pair |
| --- | ---: | ---: | ---: |
| Original | 94 | 122 | 60/64 |
| Layer 24 head 3 × 1.5 | 95 | 120 | 58/64 |
| Two late heads × 1.5 | 99 | 120 | 59/64 |
| Query normalization × 1.5 in layers 24, 29 and 34 | 95 | 121 | 59/64 |

The late edit had the highest first-token score. We kept its gain fixed and tried it on 16 more development tables with repeated numbers. Across all 32 tables it changed first-token accuracy from 174/256 to 181/256 and both-correct pairs from 103/128 to 102/128. The head choices and the question format reflect development feedback.

### Follow-up at an earlier stage of retrieval

After observing the late patch's first-token improvement and primary decline on validation, we traced the **query** at the last prompt position using only the 128 nearby development prompts. For each reader, subtract the key of the swap partner from the correct row's key. Undo the query rotation on this difference and project it back through the query normalization and projection, holding the observed normalization scales fixed. The resulting direction measures how much an earlier residual contribution favors the relevant row over its partner. This is a linear decomposition at a particular input, with no gradients or weights fitted from the differences.

Two heads in layer 23 (0 and 6) contributed positively to the query margin at layer 24 head 3 on 118 and 110 of the 128 prompts. Layer 28 head 6 did so on 123/128 for layer 29 head 2 and 125/128 for layer 34 head 7. The follow-up multiplies those **three earlier output blocks** by the same 1.5, touching 1,179,648 entries. The neighbor control uses (23, 1), (23, 7), (28, 7).

Use the same development questions, budget, comparisons and decision rule. Use validation seed 2026122403 for this second question. Compare each intervention to its own matched baseline. Treat this follow-up as exploratory. Letter ties use the first winner in `BCDEFGHJKLMNPQRS` order. Full-vocabulary ties use the lowest token ID. The runner also saves all tied code IDs for rechecking the decision.

## Late-head validation

**Keep the original.** Strengthening two late heads made the correct letter more likely to appear immediately. The model still picked the wrong letter more often when restricted to the 16 possible codes.

| Arm | Both correct / 512 | 16-way / 1,024 | First token / 1,024 | Full-vocabulary loss, nats |
| --- | ---: | ---: | ---: | ---: |
| Original | 395 | 859 | 663 | 1.693 |
| Late patch | 390 | 849 | 689 | 1.599 |
| Neighbor | 391 | 857 | 671 | 1.688 |
| Remove | 220 | 643 | 272 | 3.073 |

The primary change was **−0.98 percentage points** (95% interval −2.34 to +0.20), with two fixes and seven regressions. The first-token change was +2.54 points (+1.66 to +3.61). Of the 26 newly correct first tokens, 25 were in Thai. For example, when asked about locker `ZR-6336`, the original produced a newline and the patch produced ` B`. Both already ranked B first among the 16 codes.

On ordinary sentences, mean loss changed by +0.0045 nats per English token and +0.0009 per Thai token. The edited blocks comprised 0.0340% of the 4,628,569,344 text parameters. A separate CPU run replaced the blocks directly from the checkpoint. All 16 sampled top-token and code predictions matched CUDA. The largest absolute loss difference was 0.081 nats.

## Upstream-head validation

**Patch selected (exploratory validation).** Scaling the three upstream query-writing heads `(23, 0)`, `(23, 6)` and `(28, 6)` by 1.5 touched 1,179,648 of 4,628,569,344 text parameters (0.0255%) and passed all six pre-declared criteria on validation seed `2026122403`. In Gemma 4 E2B's hybrid attention schedule, layers 23 and 28 are the final local sliding-attention layers immediately preceding global full-attention layers 24 and 29.

| Arm | Both correct / 512 | 16-way / 1,024 | First token / 1,024 | Full-vocabulary loss, nats |
| --- | ---: | ---: | ---: | ---: |
| Original | 389 | 838 | 660 | 1.719 |
| Upstream patch | 426 | 899 | 694 | 1.547 |
| Neighbor | 371 | 799 | 634 | 1.825 |
| Remove | 144 | 357 | 317 | 3.116 |

The primary change was **+7.23 percentage points** (95% interval +5.08 to +9.38), with 39 fixes and 2 regressions. Neighbor dropped −3.52 points (−5.66 to −1.56) and removal dropped −47.85 points (−52.15 to −43.55). All four BF16 tie-breaking readings remained clearly positive (strict unique-winner CI +4.88 to +9.38; ties fell from 43 to 29). Mean language loss changed by −0.0019 nats in English and +0.0051 in Thai.

Subgroup breakdown showed that **36 of 37 gained pairs came from Thai**: `en_near` stayed 116→116, `en_far` moved 121→122, `th_near` rose 88→99 (`exact` 154→184), and `th_far` rose 64→89 (`choice` 154→199, `exact` 16→19). Removing the three heads collapsed Thai (`th_near` 88→8, `th_far` 64→8) while `en_near` retained 91/128. On English `twins=True` tables, all 21 errors in `original` picked the swap partner and remained 21/21 under the patch.

### Free-generation and dev mechanistic follow-ups

- **Expanded free generation (`max_new_tokens=48`, 32 evenly spaced validation tables = 256 prompts / 128 pairs):** An earlier 12-token CPU check tied 50/64 vs 50/64 because Thai sentences were truncated mid-word. Allowing 48 tokens on CUDA raised `original` to **246/256** (120/128 pairs, only 2 missing letters) because on `th_far` the base model echoes `ZR-xxxx = ` before retrieving the letter. Even near that ceiling, `patch` rose to **250/256** (+1.56 pp, 95% interval +0.39 to +3.13, 4 fixes / 0 regressions; 122/128 pairs, 2 fixes / 0 regressions), while `neighbor` fell to **241/256** (−1.95 pp, 0 fixes / 5 regressions). All four fixes occurred on `th_near` `twins=True` prompts.
- **Dev head-subset ablation (seed `2026122401`, 128 pairs):** On open development data, a **single head** `(23, 0)` (393,216 parameters, 0.0085% of the text model) drove almost the entire gain (`both` 103→114/128, +8.59 pp, NLL 1.656→1.472), outperforming `all_three` (111/128, NLL 1.476). Dropping `(23, 0)` reduced the gain to +1.56 pp (`drop_23_0` 105/128, `l28_only` 105/128, `only_23_6` 106/128, all NLL ≈ 1.65). The locked transfer confirmation below kept the pre-declared `all_three` patch unchanged.
- **Near/far and twins query attribution (seed `2026122401`):** Across both `near` and `far` distances and both languages, `(23, 0)` and `(23, 6)` remained the top two query writers for layer 24 head 3 (`en_near` +1.00/+0.79, `en_far` +0.96/+0.80, `th_near` +0.85/+0.53, `th_far` +0.78/+0.60). On `twins=True` pairs, `(23, 0)` contributed identically on correct (+0.488) and failed (+0.490) pairs even as actual L24 margin collapsed from +1.79 to +0.32, explaining why boosting `(23, 0)` did not resolve English prefix confusion. Layers `(26, 0)` and `(29, 0)` consistently produced the largest negative query margins into L29 (−0.09 to −0.30) and L34 (−0.23 to −0.50).

## Out-of-template and long-context confirmation protocol

Declared before running [gemma_transfer.py](../experiments/gemma_transfer.py) with seed `2026122404`. The intervention stays completely frozen at `UPSTREAM = ((23, 0), (23, 6), (28, 6))`, gain `1.5`, with matched `original`, `neighbor = ((23, 1), (23, 7), (28, 7))`, and `remove` (gain `0`) arms. No head selection or tuning.

- **Disjoint values and formats:** 16 single-token city names (`Paris`..`Boston`, single-token both with and without a leading space, disjoint from locker letters) paired with 16 distinct person names across **two new formats**: JSON records (`json`) and natural multi-sentence prose (`prose`), with no `ZR-xxxx = L` tables.
- **Languages and distance:** 32 base scenarios × 2 formats × 2 distances (`near` < 512 tokens, `far` > 512 tokens using matched naturalistic facility-log filler) × 3 languages (`en`, `th`, and unseen `ja`) × 2 counterfactual swaps = **768 prompts (384 swap pairs)** per arm. Choice scoring combines spaced and bare single-token city probabilities via log-sum-exp so no language is penalized for spacing conventions.
- **Free generation:** 32-token greedy decoding on 8 evenly spaced scenarios (192 prompts, 96 swap pairs) for `original`, `patch`, and `neighbor`.
- **Long-context regression and repetition:** Teacher-forced NLL on [24 multi-paragraph passages](../examples/gemma/long_context.jsonl) (8 each in `en`, `th`, `ja`, every passage > 600 tokens) measured both overall and specifically at positions `>= 512` past the sliding window, plus 64-token greedy continuation 4-gram repetition rates on 12 passages.
- **Pass criteria:** (1) lower bound of 95% scenario-bootstrap CI on overall `both` delta > 0 pp and `patch` beats `neighbor` on `both`; (2) unseen language `ja` `both` does not drop below `original`; (3) both overall NLL and `pos >= 512` NLL increase by at most 0.02 nats/token in each language (`en`, `th`, `ja`).

## Out-of-template and long-context confirmation results

**Passed all nine pre-declared checks** behind lock `runs/gemma-recall/before-transfer.sha256` with zero regressions across all 768 prompts / 384 swap pairs.

| Arm | Both / 384 | EN / 128 | TH / 128 | JA (unseen) / 128 | JSON / 192 | Prose / 192 | First token / 768 | Loss, nats |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 319 | 122 | 88 | 109 | 150 | 169 | 581 | 1.443 |
| Upstream patch | 340 | 125 | 97 | 118 | 159 | 181 | 643 | 1.219 |
| Neighbor | 309 | 120 | 83 | 106 | 147 | 162 | 550 | 1.563 |
| Remove | 62 | 23 | 22 | 17 | 17 | 45 | 124 | 3.394 |

- **Primary transfer gain:** **+5.47 percentage points** (95% scenario-bootstrap interval **+3.13 to +8.07**, **21 fixes / 0 regressions**). Unrestricted first-token accuracy rose **+8.07 points** (+5.99 to +10.29, **62 fixes / 0 regressions**). Neighbor dropped −2.60 points (−4.17 to −1.30, 0 fixes / 10 regressions) and removal collapsed recall to 62/384 (−66.93 points) across all three languages (`en` 23, `th` 22, `ja` 17).
- **Per-language gains (`both`):** `en` +2.34 pp (0.00 to +4.69, 3/0), `th` +7.03 pp (+3.13 to +10.94, 9/0), unseen `ja` **+7.03 pp** (+3.13 to +11.72, 9/0). Every language × distance and format × language cell improved or held.
- **Free generation (32 max tokens, 192 prompts / 96 pairs):** `original` 155/192 (`both` 70/96, 11 missing cities), `patch` **165/192** (`both` **75/96**, +5.21 pp, CI +0.00 to +10.42, 6 fixes / 1 regression, 7 missing; prose pairs 31→36/48, unseen `ja` pairs 24→27/32), `neighbor` 148/192 (`both` 66/96, −4.17 pp, 0 fixes / 4 regressions).
- **Long-context regression (24 passages, 19,378 tokens) and repetition:** Overall NLL deltas were `en` −0.00002, `th` +0.00043, `ja` −0.00072 nats/token. Past the 512-token sliding window (`pos >= 512`), NLL deltas were `en` +0.00148, `th` +0.00061, `ja` +0.00012 nats/token — all more than 10× inside the 0.02 threshold. Mean 4-gram repetition across twelve 64-token continuations stayed essentially unchanged (`0.0246` → `0.0273`).

## Single-head `(23, 0)` confirmation protocol

Declared before running [gemma_single_head.py](../experiments/gemma_single_head.py). Following the open-dev ablation showing that a single sliding-attention head `(23, 0)` (393,216 parameters, **0.0085%** of the text model — 1 of 280 heads) accounted for the dev gain, this suite compares five strictly frozen arms with no tuning: `original`, `single` (`(23, 0) × 1.5`), `upstream` (`(23, 0), (23, 6), (28, 6) × 1.5`), `neighbor` (`(23, 1) × 1.5`) and `remove_single` (`(23, 0) × 0`).

- **5-language disjoint color transfer (seed `2026122405`):** 16 single-token colors (`red`..`black`) across `en`, `th`, `ja` plus two newly unseen languages (`ko`, `es`), alternating YAML and prose formats across `near` (< 512) and `far` (> 512) = **320 prompts (160 swap pairs)**.
- **State-update stress test (seed `2026122406`):** 16 scenarios × `en`/`th`/`ja` × 2 swaps = **96 prompts (48 pairs)** assigning an initial city and later reassigning the person to a new city (swapping old vs new to test whether the edit tracks the latest update or sticks to the stale mention).
- **2-hop chained retrieval (seed `2026122407`):** 16 scenarios × `en`/`th`/`ja` × 2 swaps = **96 prompts (48 pairs)** resolving `Person → Project → Color`.
- **Parametric world knowledge vs counterfactual context override (seed `2026122408`):** 16 no-context world-capital queries (`Paris`..`Beijing`) plus 64 counterfactual atlas overrides (`en`/`th`, 32 pairs) measuring both context faithfulness and real-world prior interference.
- **Published WikiText-2 validation perplexity:** 32 contiguous 1,024-token blocks (32,736 real Wikipedia tokens from cached `Salesforce/wikitext` `wikitext-2-raw-v1` validation split `@b08601e0`, leaving test closed), measuring NLL overall, `< 512`, and `>= 512`.
- **Pass criteria for `single` (`(23, 0) × 1.5`):** (1) 95% scenario-bootstrap lower bound on 5-language color `both` > 0 pp and beats `neighbor (23, 1)`; (2) unseen `ko` + `es` `both` >= `original`; (3) state-update `both` >= `original`; (4) parametric capital accuracy >= `original`; (5) WikiText-2 validation NLL increases by <= 0.02 nats/token overall and at `pos >= 512`.

## Single-head `(23, 0)` results and boundaries

Before running the locked suite, an open-dev sweep on seed `2026122401` (`runs/gemma-recall/single_head_dev.json`) showed a smooth monotonic gain curve for head `(23, 0)` from `1.0 → 1.25 → 1.5 → 1.75 → 2.0 → 2.5`: `both` rose `103 → 111 → 114 → 115 → 115 → 117/128` (+10.94 pp, NLL `1.656 → 1.307`) with language NLL within +0.007 nats. Zeroing the negative-attribution heads `(26, 0)` and `(29, 0)` hurt dev `both` (`103 → 99` alone; `114 → 110` alongside `(23, 0) × 1.5`), falsifying the naive suppressor-removal hypothesis.

On the locked suite at fixed `gain = 1.5` (`runs/gemma-recall/before-single-head.sha256`), **`single` (`(23, 0) × 1.5`, 0.0085% of text parameters) passed all seven pre-declared criteria**, while exposing clear task boundaries on 2-hop chaining and counterfactual overrides:

| Arm | 5-lang colors / 160 | EN / TH / JA / KO / ES | Updates / 48 (stale) | 2-hop / 48 | Param / 16 | Override / 32 (prior) | WikiText-2 PPL (far NLL) |
| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| Original | 126 | 29 / 19 / 30 / 29 / 19 | 48 (0) | 31 | 16 | 17 (1) | 7.903 (1.9061) |
| **Single `(23, 0)`** | **134** | **30 / 21 / 30 / 29 / 24** | **48 (0)** | 30 | 16 | 14 (5) | 7.906 (1.9064) |
| **Upstream (3 heads)** | **132** | 30 / 21 / 30 / 29 / 22 | 47 (1) | 31 | 16 | **18 (2)** | 7.909 (1.9064) |
| Neighbor `(23, 1)` | 124 | 29 / 18 / 30 / 29 / 18 | 48 (0) | 30 | 16 | 16 (1) | 7.908 (1.9066) |
| Remove `(23, 0)` | 56 | 13 / 3 / 22 / 14 / 4 | 48 (0) | 16 | 16 | 6 (0) | 7.930 (1.9098) |

- **5-language 16-color transfer:** `single` gained **+5.00 pp** (95% CI **+1.88 to +8.13**, **8 fixes / 0 regressions**, unseen Spanish 19→24/32, Thai 19→21, English 29→30; `exact` +5.31 pp, 18/1), slightly ahead of 3-head `upstream` (+3.75 pp, CI +1.25 to +6.88, 6/0). `neighbor (23, 1)` fell −1.25 pp (0/2). Zeroing only head `(23, 0)` collapsed recall across all five languages from 126 to **56/160** (−43.75 pp, 0/70).
- **Published WikiText-2 validation (32,736 tokens):** `single` changed NLL by **+0.00032** overall (PPL 7.903 → 7.906) and **+0.00029** past 512 tokens; `upstream` changed +0.00072 overall and +0.00026 past 512 tokens.
- **State updates & parametric memory:** `single` preserved **48/48** state updates (0 stale picks, NLL 0.833 → 0.762) and **16/16** parametric capitals (NLL 0.348 → 0.339).
- **Task boundaries discovered:** (1) On **2-hop chained retrieval**, `(23, 0)` is necessary (`31 → 16` when removed), but scaling it by 1.5 does not improve 2-hop accuracy (`31 → 30`, `upstream` 31). (2) On **counterfactual overrides against strong world-knowledge priors**, `single` regressed on English (`14 → 11/16`, total `17 → 14/32`, real-world prior picks `1 → 5`, CI −21.88 to +3.13), whereas 3-head `upstream` avoided that regression (`18/32`, EN 14/16, TH 4/16, prior picks 2). Head `(23, 0)` alone is the minimal single-head edit for direct 1-hop entity lookup; keeping `(23, 6)` and `(28, 6)` in `upstream` trades a small drop in 1-hop color gain for better stability under counterfactual prior conflict.

### Mechanistic dissection of `(23, 0)` vs `(23, 6)` and `(28, 6)` under prior conflict

An 8-subset causal ablation on both the recorded 64-prompt override (`rec64`, 32 pairs) and a fresh 192-prompt trilingual `near`/`far` override (`fresh192`, 96 pairs, seed `2026122409`), combined with attention-pattern anatomy and layer-by-layer direct logit attribution (`Attn` vs `MLP`, layers 23–34) on English overrides (`runs/gemma-recall/dissect_override.py`, `runs/gemma-recall/override_dla.json`), explains the divergence:

- **Attention anatomy:** `(23, 0)` places **62.2% (`near`) to 69.6% (`far`)** of its last-token attention directly on the queried country name (`q_country`), versus **12.7–20.9%** for `(23, 6)` and **6.9–11.8%** for `(28, 6)` (which sit largely on BOS and framing tokens).
- **Direct logit attribution (`logit(fake) − logit(true_prior)`):**
  - Scaling `only_23_0` amplifies parametric factual-recall MLPs across layers 25–29 (`L25 +0.111`, `L26 +0.072`, `L27 +0.114`, `L28 +0.173`, `L29 +0.085`; sum **`+0.542` prior logits**, net total diff **`−0.410`**), raising prior picks on both sets (`1→5` on `rec64`, `6→8` on `fresh192`).
  - Scaling `only_23_6` dampens L27–28 parametric MLP priors (`−0.170` prior logits, net total diff **`+0.154`**), cutting `fresh192` prior picks (`6→4`).
  - Scaling `only_28_6` sits *after* L25–28 right before global full-attention layer 29: virtually zero prior injection (`+0.002` total prior) and strong global-attention readout (`L29 +0.098`, `L34 +0.186`; `ΔAttn diff = +0.181`, net total **`+0.148`**).
  - Combining all three (`all_three`) halves the MLP prior burst (`+0.542 → +0.282`) and doubles the global attention margin (`+0.165 → +0.322`, with L29 Attn contributing `+0.179` fake and `+0.000` prior), winning both datasets outright (`rec64` **18/32**, `fresh192` **67/96**, prior picks `6→5`).

For a self-contained narrative summary of the full study—including the 5-language cross-lingual norm/cosine proof, the SVD low-rank causal sweep of `W_O^(23, 0)`, blind architecture-agnostic head discovery via [query_head_discovery.py](../experiments/query_head_discovery.py), and the **4-model Phase 2 benchmark** across `Qwen/Qwen2.5-1.5B`, `google/gemma-4-E2B`, `google/gemma-4-E2B-it`, and `google/gemma-4-E4B` on Locker-swap, published XQuAD (`en`/`th`/`es`), Counterfactual Override + 2-pass CAD, ARC-Challenge, and WikiText-2 via [cross_model_eval.py](../experiments/cross_model_eval.py)—see [GEMMA-QUERY-HEADS-REPORT.md](GEMMA-QUERY-HEADS-REPORT.md).

## Run locally

From a checkout with the project dependencies, use Transformers 5.27.1 and PyTorch 2.16.0 for the recorded environment. Cache the pinned snapshot's `model.safetensors`, `config.json`, `tokenizer.json` and `tokenizer_config.json` in the Hugging Face cache first. The runner works offline. Each command requires a new output directory. Use `--device cpu` when CUDA is unavailable.

```bash
python -m experiments.gemma_recall inspect --device cuda --output-dir runs/inspect-heads
python -m experiments.gemma_recall pilot --device cuda --output-dir runs/recall-pilot
python -m experiments.gemma_recall validate --device cuda --output-dir runs/recall-validation
python -m experiments.gemma_recall pilot --site upstream --device cuda --output-dir runs/early-pilot
python -m experiments.gemma_recall validate --site upstream --device cuda --output-dir runs/early-validation
python -m experiments.gemma_transfer --device cuda --output-dir runs/transfer-confirmation
python -m experiments.gemma_single_head --device cuda --output-dir runs/single-head-confirmation
python -m experiments.query_head_discovery --device cuda --output runs/algorithm1.json
python -m unittest discover -s tests -p 'test_gemma*.py'
python -m unittest discover -s tests -p 'test_query_head_discovery.py'
python -m unittest discover -s tests -p 'test_cross_model_eval.py'
```

`inspect` saves last-token attention to the correct answer for all 280 heads. `pilot` and `validate` save the questions, per-arm token IDs and losses, and a report with paired differences. The edit can also be applied temporarily to a frozen model.

```python
import torch
from experiments.gemma_recall import edit_heads, load_gemma

with torch.inference_mode():
    model, tokenizer = load_gemma("cuda")
    ids = tokenizer("ZR-0421 = C\nZR-3821 = B\nZR-0421 =", return_tensors="pt").input_ids.cuda()
    with edit_heads(model.model.language_model) as edit:
        output = model(input_ids=ids, use_cache=False, logits_to_keep=1)
        print(edit, tokenizer.decode(output.logits[0, -1].argmax().item()))
    # Original columns have been restored.
```
