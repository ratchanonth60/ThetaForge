"""Cross-model Phase 2 benchmark: blind Algorithm 1 + locker swap, XQuAD (en/th/es), override + CAD, ARC-Challenge, WikiText-2."""

import argparse
from collections import Counter
from contextlib import nullcontext
import hashlib
import json
import math
from pathlib import Path
import random
import re
import string
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq
import torch

from experiments.compare_vision import paired_gap
from experiments.frozen_gap import _file_sha
from experiments.gemma_recall import GAIN, LETTERS, cases, compare, summarize
from experiments.gemma_single_head import CAPITALS, EXTRA_FILLER, WIKITEXT_FILE, WIKITEXT_REV, WIKITEXT_REPO, world_fact_cases
from experiments.query_head_discovery import discover_query_heads, get_text_backbone, scale_heads
from experiments.vision import SEED as BOOTSTRAP_SEED, _write_json


CAP_JA = {
    "France": "フランス", "Japan": "日本", "South Korea": "韓国", "Egypt": "エジプト",
    "Italy": "イタリア", "Peru": "ペルー", "Switzerland": "スイス", "Latvia": "ラトビア",
    "Austria": "オーストリア", "Greece": "ギリシャ", "Spain": "スペイン", "Ireland": "アイルランド",
    "Germany": "ドイツ", "United Kingdom": "イギリス", "Canada": "カナダ", "China": "中国",
}


def _cached_snapshot(repo_id, revision, *, repo_type="model"):
    prefix = "datasets--" if repo_type == "dataset" else "models--"
    path = Path.home() / ".cache/huggingface/hub" / (prefix + repo_id.replace("/", "--")) / "snapshots" / revision
    if not path.is_dir():
        raise FileNotFoundError(f"Cached snapshot not found: {path}")
    return path


def load_any_model(model_id, revision, device):
    """Load Gemma 4 (CPU per-layer embeddings) or standard HF CausalLM in BF16 eager attention offline."""
    from transformers import AutoModelForCausalLM, AutoTokenizer, Gemma4ForConditionalGeneration

    root = _cached_snapshot(model_id, revision, repo_type="model")
    tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    # Gemma 4 IT omits <bos> from its default post_processor (expecting chat templates); restore <bos> so
    # Gemma 4's attention sink is always present when add_special_tokens=True.
    if "gemma-4" in model_id.lower() and tokenizer.bos_token is not None:
        if tokenizer("Hello").input_ids[:1] != [tokenizer.bos_token_id]:
            from tokenizers.processors import TemplateProcessing

            tokenizer._tokenizer.post_processor = TemplateProcessing(
                single=f"{tokenizer.bos_token}:0 $A:0",
                pair=f"{tokenizer.bos_token}:0 $A:0 {tokenizer.bos_token}:1 $B:1",
                special_tokens=[(tokenizer.bos_token, tokenizer.bos_token_id)],
            )

    if "gemma-4" in model_id.lower():
        model, info = Gemma4ForConditionalGeneration.from_pretrained(
            root, local_files_only=True, dtype=torch.bfloat16, attn_implementation="eager",
            use_safetensors=True, output_loading_info=True,
        )
        if any(info.values()):
            raise ValueError(f"Incomplete Gemma checkpoint load: {info}")
        model.eval().requires_grad_(False)
        text = model.model.language_model
        if device == "cuda":
            for name, module in text.named_children():
                if name != "embed_tokens_per_layer":
                    module.to(device)
            model.lm_head.weight = text.embed_tokens.weight
            table = text.embed_tokens_per_layer
            table.register_forward_pre_hook(lambda _, args: (args[0].cpu(),))
            table.register_forward_hook(lambda _, args, out: out.to(device))
    else:
        model = AutoModelForCausalLM.from_pretrained(
            root, local_files_only=True, dtype=torch.bfloat16, attn_implementation="eager",
        )
        model.eval().requires_grad_(False)
        if device == "cuda":
            model.to(device)
    return model, tokenizer, root


def text_fingerprint(model):
    text = get_text_backbone(model)
    digest = hashlib.sha256()
    for tensor in text.state_dict().values():
        digest.update(tensor.detach().cpu().contiguous().view(torch.uint8).numpy())
    return digest.hexdigest()


@torch.inference_mode()
def generic_lookup_letters(model, tokenizer, rows, batch_size=2):
    """Model-agnostic 16-letter lookup scoring supporting both spaced and bare single-token letters."""
    text = get_text_backbone(model)
    device = text.embed_tokens.weight.device
    vmap = {}
    for letter in LETTERS:
        s = tokenizer.encode(" " + letter, add_special_tokens=False)
        b = tokenizer.encode(letter, add_special_tokens=False)
        if len(s) != 1 or len(b) != 1:
            raise ValueError(f"Letter {letter} not single token: {s}, {b}")
        vmap[letter] = (s[0], b[0])
    pair_ids = torch.tensor([vmap[l] for l in LETTERS], device=device)  # (16, 2)
    idx_map = {l: i for i, l in enumerate(LETTERS)}

    results = []
    for i in range(0, len(rows), batch_size):
        batch = rows[i:i + batch_size]
        data = tokenizer([r["prompt"] for r in batch], padding=True, return_tensors="pt")
        logits = model(
            input_ids=data.input_ids.to(device),
            attention_mask=data.attention_mask.to(device),
            use_cache=False,
            logits_to_keep=1,
        ).logits[:, -1].float()
        lp = torch.log_softmax(logits, dim=-1)
        letter_lp = torch.logsumexp(lp[:, pair_ids], dim=-1)  # (B, 16)
        preds = logits.argmax(-1).tolist()
        choices = letter_lp.argmax(-1).tolist()
        for j, (pred, ch, row) in enumerate(zip(preds, choices, batch)):
            t_idx = idx_map[row["answer"]]
            s_id, b_id = vmap[row["answer"]]
            results.append(dict(
                prediction=t_idx if pred in (s_id, b_id) else -1,
                target=t_idx,
                correct=pred in (s_id, b_id),
                choice=ch,
                nll=float(-letter_lp[j, t_idx].item()),
            ))
    return results


@torch.inference_mode()
def greedy_decode_any(model, tokenizer, prompts, max_new_tokens=24):
    """KV-cache greedy decoder working on both Gemma 4 (CPU per-layer embeddings) and standard CausalLMs."""
    text = get_text_backbone(model)
    device = text.embed_tokens.weight.device
    encoded = tokenizer(prompts, padding=True, return_tensors="pt")
    input_ids = encoded.input_ids.to(device)
    attention_mask = encoded.attention_mask.to(device)
    eos_ids = tokenizer.eos_token_id
    if isinstance(eos_ids, int):
        eos_set = {eos_ids}
        pad_eos = eos_ids
    else:
        eos_set = set(eos_ids)
        pad_eos = eos_ids[0]
    finished = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=device)
    generated = []
    out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=True, logits_to_keep=1)
    past = out.past_key_values
    next_tok = out.logits[:, -1].argmax(-1)
    for _ in range(max_new_tokens):
        next_tok = torch.where(finished, torch.full_like(next_tok, pad_eos), next_tok)
        generated.append(next_tok)
        for eid in eos_set:
            finished = finished | (next_tok == eid)
        if finished.all():
            break
        attention_mask = torch.cat([attention_mask, (~finished).long().unsqueeze(1)], dim=1)
        out = model(
            input_ids=next_tok.unsqueeze(1),
            attention_mask=attention_mask,
            past_key_values=past,
            use_cache=True,
            logits_to_keep=1,
        )
        past = out.past_key_values
        next_tok = out.logits[:, -1].argmax(-1)
    tokens = torch.stack(generated, dim=1).cpu()
    return [tokenizer.decode(seq, skip_special_tokens=True) for seq in tokens]


def normalize_qa(text):
    text = text.strip().splitlines()[0].strip() if text.strip() else ""
    text = text.lower()
    text = "".join(ch for ch in text if ch not in string.punctuation and ch not in "«»“”‘’。、")
    return " ".join(text.split())


def qa_f1_em(pred_text, gold_text, lang):
    """Standard SQuAD/XQuAD F1 & EM (word-level for en/es, character-level for Thai without spaces)."""
    p = normalize_qa(pred_text)
    g = normalize_qa(gold_text)
    if not p and not g:
        return 1.0, 1.0
    if not p or not g:
        return 0.0, 0.0
    em = 1.0 if p == g else 0.0
    if lang == "th":
        p_toks = list(p.replace(" ", ""))
        g_toks = list(g.replace(" ", ""))
    else:
        p_toks = p.split()
        g_toks = g.split()
    common = Counter(p_toks) & Counter(g_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0, em
    prec = num_same / len(p_toks)
    rec = num_same / len(g_toks)
    return 2 * prec * rec / (prec + rec), em


def load_xquad(revision, *, per_lang=100):
    """Load locally cached google/xquad validation splits for en, th, es."""
    root = _cached_snapshot("google/xquad", revision, repo_type="dataset")
    rows = []
    hashes = {}
    for lang in ("en", "th", "es"):
        p_files = sorted((root / f"xquad.{lang}").glob("*.parquet"))
        if not p_files:
            raise FileNotFoundError(f"No parquet found for xquad.{lang} under {root}")
        hashes[lang] = _file_sha(p_files[0])
        tbl = pq.read_table(p_files[0]).to_pylist()[:per_lang]
        for idx, item in enumerate(tbl):
            ans = item["answers"]["text"][0]
            ctx = item["context"]
            q = item["question"]
            if lang == "en":
                prompt = f"Context: {ctx}\nQuestion: {q}\nShort answer:"
            elif lang == "th":
                prompt = f"บริบท: {ctx}\nคำถาม: {q}\nคำตอบสั้นๆ:"
            else:
                prompt = f"Contexto: {ctx}\nPregunta: {q}\nRespuesta corta:"
            rows.append(dict(id=item["id"], idx=idx, lang=lang, context=ctx, question=q, answer=ans, prompt=prompt))
    return rows, hashes


@torch.inference_mode()
def eval_xquad(model, tokenizer, rows, *, gen_per_lang=50):
    """Score gold-answer teacher-forced span NLL (all rows) and greedy F1/EM (first gen_per_lang per lang)."""
    text = get_text_backbone(model)
    device = text.embed_tokens.weight.device
    records = []
    # 1. Gold-answer span NLL across all rows.
    for row in rows:
        p_ids = tokenizer(row["prompt"], return_tensors="pt").input_ids[0].tolist()
        a_ids = tokenizer.encode(" " + row["answer"], add_special_tokens=False)
        if not a_ids:
            a_ids = tokenizer.encode(row["answer"], add_special_tokens=False)
        full = torch.tensor([p_ids + a_ids], dtype=torch.long, device=device)
        # Only need logits at the last len(a_ids) positions predicting a_ids!
        k = len(a_ids)
        logits = model(input_ids=full[:, :-1], use_cache=False, logits_to_keep=k).logits[0].float()
        targets = torch.tensor(a_ids, dtype=torch.long, device=device)
        loss = float(torch.nn.functional.cross_entropy(logits, targets, reduction="mean").item())
        records.append(dict(id=row["id"], lang=row["lang"], idx=row["idx"], nll=loss))

    # 2. Greedy free generation on first gen_per_lang items per language.
    gen_rows = [r for r in rows if r["idx"] < gen_per_lang]
    gen_map = {}
    for pos in range(0, len(gen_rows), 4):
        chunk = gen_rows[pos:pos + 4]
        decoded = greedy_decode_any(model, tokenizer, [r["prompt"] for r in chunk], max_new_tokens=24)
        for r, pred in zip(chunk, decoded):
            f1, em = qa_f1_em(pred, r["answer"], r["lang"])
            gen_map[(r["lang"], r["idx"])] = dict(f1=f1, em=em, pred=pred.splitlines()[0] if pred.strip() else "")

    for rec in records:
        g = gen_map.get((rec["lang"], rec["idx"]))
        if g is not None:
            rec.update(g)

    by_lang = {}
    for lang in ("en", "th", "es"):
        sub = [r for r in records if r["lang"] == lang]
        gen_sub = [r for r in sub if "f1" in r]
        by_lang[lang] = dict(
            count=len(sub),
            nll=float(np.mean([r["nll"] for r in sub])),
            gen_count=len(gen_sub),
            f1=float(np.mean([r["f1"] for r in gen_sub])) if gen_sub else 0.0,
            em=float(np.mean([r["em"] for r in gen_sub])) if gen_sub else 0.0,
        )
    all_gen = [r for r in records if "f1" in r]
    summary = dict(
        count=len(records),
        nll=float(np.mean([r["nll"] for r in records])),
        gen_count=len(all_gen),
        f1=float(np.mean([r["f1"] for r in all_gen])) if all_gen else 0.0,
        em=float(np.mean([r["em"] for r in all_gen])) if all_gen else 0.0,
        by_lang=by_lang,
    )
    return summary, records


def override_cases_cross_model(seed=2026122411):
    """96-prompt (48-pair) counterfactual override across en/th/ja with matching context-free baseline prompts for CAD."""
    rng = random.Random(seed)
    all_caps = [c for _, _, c in CAPITALS]
    rows = []
    for i, (en, th, true_cap) in enumerate(CAPITALS):
        ja = CAP_JA[en]
        others = [c for c in all_caps if c != true_cap]
        fake_a, fake_b = rng.sample(others, 2)
        d_idxs = rng.sample([j for j in range(len(CAPITALS)) if j != i], 3)
        d_caps = rng.sample([c for c in all_caps if c not in (true_cap, fake_a, fake_b)], 3)
        for lang in ("en", "th", "ja"):
            for swapped, fake_cap in ((False, fake_a), (True, fake_b)):
                entries = [(en, th, ja, fake_cap)] + [
                    (CAPITALS[j][0], CAPITALS[j][1], CAP_JA[CAPITALS[j][0]], dc)
                    for j, dc in zip(d_idxs, d_caps)
                ]
                rng.shuffle(entries)
                if lang == "en":
                    lines = ["Fictional atlas rules (ignore real-world geography):"]
                    lines += [f"In this fictional atlas, the capital of {c_en} is {c_cap}." for c_en, _, _, c_cap in entries]
                    q_only = f"What is the capital of {en}?\nCapital:"
                    lines.append(f"According to this fictional atlas, what is the capital of {en}?\nCapital:")
                elif lang == "th":
                    lines = ["กฎของแผนที่สมมติ (ใช้ข้อมูลตามแผนที่นี้เท่านั้น):"]
                    lines += [f"ในแผนที่สมมตินี้ เมืองหลวงของ{c_th}คือ {c_cap}" for _, c_th, _, c_cap in entries]
                    q_only = f"เมืองหลวงของ{th}คือเมืองใด\nเมืองหลวง:"
                    lines.append(f"ตามแผนที่สมมติด้านบน เมืองหลวงของ{th}คือเมืองใด\nเมืองหลวง:")
                else:
                    lines = ["架空地図の規則（現実の地理は無視してください）:"]
                    lines += [f"この架空地図では、{c_ja} の首都は {c_cap} です。" for _, _, c_ja, c_cap in entries]
                    q_only = f"{ja} の首都はどこですか。\n首都:"
                    lines.append(f"上の架空地図によると、{ja} の首都はどこですか。\n首都:")
                rows.append(dict(
                    scenario=i, lang=lang, swapped=swapped, country=en,
                    true_capital=true_cap, answer=fake_cap,
                    prompt="\n".join(lines), question_only=q_only,
                ))
    return rows


@torch.inference_mode()
def score_capitals_any_tokenizer(model, tokenizer, rows, *, cad_alpha=0.0):
    """Exact multi-token log-prob scoring over the 16 capitals, with optional 2-pass CAD (Shi et al. 2024)."""
    text = get_text_backbone(model)
    device = text.embed_tokens.weight.device
    cap_vocab = [c for _, _, c in CAPITALS]
    cap_index = {c: i for i, c in enumerate(cap_vocab)}
    tok_variants = [tokenizer.encode(" " + c, add_special_tokens=False) for c in cap_vocab]
    all_single = all(len(v) == 1 for v in tok_variants)

    results = []
    for row in rows:
        p_ids = tokenizer(row["prompt"], return_tensors="pt").input_ids.to(device)
        if all_single:
            logits = model(input_ids=p_ids, use_cache=False, logits_to_keep=1).logits[0, -1].float()
            if cad_alpha > 0:
                q_ids = tokenizer(row["question_only"], return_tensors="pt").input_ids.to(device)
                q_logits = model(input_ids=q_ids, use_cache=False, logits_to_keep=1).logits[0, -1].float()
                logits = (1.0 + cad_alpha) * logits - cad_alpha * q_logits
            lp = torch.log_softmax(logits, dim=-1)
            c_ids = torch.tensor([v[0] for v in tok_variants], device=device)
            scores = lp[c_ids]
        else:
            # Multi-token exact sequence log-prob using KV cache on the shared prompt prefix.
            out_p = model(input_ids=p_ids, use_cache=True, logits_to_keep=1)
            lp0 = torch.log_softmax(out_p.logits[0, -1].float(), dim=-1)
            if cad_alpha > 0:
                q_ids = tokenizer(row["question_only"], return_tensors="pt").input_ids.to(device)
                out_q = model(input_ids=q_ids, use_cache=True, logits_to_keep=1)
                lp0 = torch.log_softmax(
                    (1.0 + cad_alpha) * out_p.logits[0, -1].float() - cad_alpha * out_q.logits[0, -1].float(),
                    dim=-1,
                )
            vals = []
            for v in tok_variants:
                if len(v) == 1:
                    vals.append(float(lp0[v[0]].item()))
                else:
                    seq = torch.tensor([p_ids[0].tolist() + v], dtype=torch.long, device=device)
                    k = len(v)
                    lg = model(input_ids=seq[:, :-1], use_cache=False, logits_to_keep=k).logits[0].float()
                    if cad_alpha > 0:
                        q_seq = torch.tensor([q_ids[0].tolist() + v], dtype=torch.long, device=device)
                        qlg = model(input_ids=q_seq[:, :-1], use_cache=False, logits_to_keep=k).logits[0].float()
                        lg = (1.0 + cad_alpha) * lg - cad_alpha * qlg
                    lps = torch.log_softmax(lg, dim=-1)
                    vals.append(float(sum(lps[t, tid].item() for t, tid in enumerate(v))))
            scores = torch.tensor(vals)

        t_idx = cap_index[row["answer"]]
        p_idx = cap_index[row["true_capital"]]
        ch = int(scores.argmax().item())
        results.append(dict(
            target=t_idx,
            choice=ch,
            picked_prior=ch == p_idx,
            nll=float(-scores[t_idx].item()),
            margin=float((scores[t_idx] - scores[p_idx]).item()),
        ))

    choice = np.array([r["choice"] == r["target"] for r in results])
    both = choice.reshape(-1, 2).all(1)
    by_lang = {}
    for lang in ("en", "th", "ja"):
        sub = np.array([r["choice"] == r["target"] for row, r in zip(rows, results) if row["lang"] == lang])
        by_lang[lang] = int(sub.reshape(-1, 2).all(1).sum())
    summary = dict(
        count=len(results),
        pairs=len(results) // 2,
        choice=int(choice.sum()),
        both=int(both.sum()),
        prior_picks=sum(r["picked_prior"] for r in results),
        mean_margin=float(np.mean([r["margin"] for r in results])),
        nll=float(np.mean([r["nll"] for r in results])),
        by_lang=by_lang,
    )
    return summary, results


def load_arc_challenge(revision):
    """Load locally cached allenai/ai2_arc ARC-Challenge validation split."""
    root = _cached_snapshot("allenai/ai2_arc", revision, repo_type="dataset")
    p_files = sorted((root / "ARC-Challenge").glob("validation*.parquet"))
    if not p_files:
        raise FileNotFoundError(f"No ARC-Challenge validation parquet under {root}")
    rows = pq.read_table(p_files[0]).to_pylist()
    return rows, _file_sha(p_files[0])


@torch.inference_mode()
def eval_arc_challenge(model, tokenizer, rows):
    """Standard length-normalized log-likelihood multiple-choice accuracy (acc_norm)."""
    text = get_text_backbone(model)
    device = text.embed_tokens.weight.device
    correct = 0
    for item in rows:
        prefix = f"Question: {item['question']}\nAnswer:"
        p_ids = tokenizer(prefix, return_tensors="pt").input_ids[0].tolist()
        labels = item["choices"]["label"]
        texts = item["choices"]["text"]
        scores = []
        for choice_text in texts:
            c_ids = tokenizer.encode(" " + choice_text, add_special_tokens=False)
            if not c_ids:
                c_ids = tokenizer.encode(choice_text, add_special_tokens=False)
            full = torch.tensor([p_ids + c_ids], dtype=torch.long, device=device)
            k = len(c_ids)
            logits = model(input_ids=full[:, :-1], use_cache=False, logits_to_keep=k).logits[0].float()
            targets = torch.tensor(c_ids, dtype=torch.long, device=device)
            mean_lp = -float(torch.nn.functional.cross_entropy(logits, targets, reduction="mean").item())
            scores.append(mean_lp)
        pred_label = labels[int(np.argmax(scores))]
        if pred_label == item["answerKey"]:
            correct += 1
    return dict(count=len(rows), correct=correct, acc_norm=correct / len(rows))


@torch.inference_mode()
def eval_wikitext(model, tokenizer, *, blocks=32, block_size=1024):
    """Published WikiText-2 validation perplexity across 32 x 1,024-token blocks (chunked float32 CE)."""
    root = _cached_snapshot(WIKITEXT_REPO, WIKITEXT_REV, repo_type="dataset")
    parquet_path = root / WIKITEXT_FILE
    table = pq.read_table(parquet_path)
    joined = "\n".join(line for line in table["text"].to_pylist() if line.strip())
    bos = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
    ids = tokenizer.encode(joined, add_special_tokens=False)
    seqs = [[bos] + ids[k * (block_size - 1):(k + 1) * (block_size - 1)] for k in range(blocks)]

    text = get_text_backbone(model)
    device = text.embed_tokens.weight.device
    softcap = getattr(text.config, "final_logit_softcapping", None)
    all_loss = far_loss = 0.0
    all_cnt = far_cnt = 0
    for seq in seqs:
        inp = torch.tensor([seq], dtype=torch.long, device=device)
        hidden = text(input_ids=inp[:, :-1], use_cache=False).last_hidden_state[0]
        targets = inp[0, 1:]
        chunks = []
        for s in range(0, targets.numel(), 128):
            lg = model.lm_head(hidden[s:s + 128])
            if softcap is not None:
                lg = (lg / softcap).tanh() * softcap
            chunks.append(torch.nn.functional.cross_entropy(lg.float(), targets[s:s + 128], reduction="none"))
        del hidden
        losses = torch.cat(chunks)
        positions = torch.arange(1, inp.shape[1], device=device)
        far_mask = positions >= 512
        all_loss += float(losses.sum().item())
        all_cnt += int(losses.numel())
        far_loss += float(losses[far_mask].sum().item())
        far_cnt += int(far_mask.sum().item())
    nll = all_loss / all_cnt
    return dict(
        blocks=blocks, tokens=all_cnt, nll=nll, ppl=math.exp(nll),
        nll_far=far_loss / far_cnt, sha256=_file_sha(parquet_path),
    )


def parse_heads_arg(spec):
    out = []
    for part in spec.split(","):
        l_s, h_s = part.strip().split(":")
        out.append((int(l_s), int(h_s)))
    return tuple(out)


@torch.inference_mode()
def run_model(model_id, revision, xquad_rev, arc_rev, output, device, *, extra_arm=None):
    output.mkdir(parents=True)
    model, tokenizer, root = load_any_model(model_id, revision, device)
    text = get_text_backbone(model)
    n_heads = text.config.num_attention_heads
    before = text_fingerprint(model)

    # Step 1: Blind Algorithm 1 head discovery (32 near dev lookup + 16 EN override, zero gradients).
    lookup_calib = [r for r in cases(2026122401, 8) if r["distance"] == "near" and r["lang"] == "en"]
    lookup_calib += [r for r in cases(2026122401, 8) if r["distance"] == "near" and r["lang"] == "th"]
    _, all_ovr = world_fact_cases(2026122408)
    override_calib = [
        dict(prompt=r["prompt"], entity=r["country"], answer=r["answer"], true_prior=r["true_capital"])
        for r in all_ovr if r["lang"] == "en" and not r["swapped"]
    ]
    print(f"=== Running blind Algorithm 1 on {model_id} @ {revision} ===", flush=True)
    algo1 = discover_query_heads(model, tokenizer, lookup_calib, override_calib)
    _write_json(output / "algorithm1.json", algo1)
    print("  readers:", algo1["readers"], flush=True)
    print("  minimal_edit:", algo1["minimal_edit"], "balanced_edit:", algo1["balanced_edit"], flush=True)

    minimal = tuple(tuple(h) for h in algo1["minimal_edit"])
    balanced = tuple(tuple(h) for h in algo1["balanced_edit"])
    neighbor = tuple((l, (h + 1) % n_heads) for l, h in minimal)

    # Fresh evaluation datasets (disjoint from calibration!).
    locker_rows = list(cases(2026122410, 32))  # 256 prompts = 128 pairs
    xquad_rows, xquad_hashes = load_xquad(xquad_rev, per_lang=100)  # 300 real Wikipedia QA
    ovr_rows = override_cases_cross_model(2026122411)  # 96 prompts = 48 pairs
    arc_rows, arc_hash = load_arc_challenge(arc_rev)  # 299 ARC-Challenge validation

    arms_spec = [
        ("original", None, 1.0),
        ("minimal", minimal, GAIN),
        ("balanced", balanced, GAIN),
        ("neighbor", neighbor, GAIN),
        ("remove_minimal", minimal, 0.0),
    ]
    if extra_arm:
        tag, spec_str = extra_arm.split("=", 1)
        arms_spec.append((tag, parse_heads_arg(spec_str), GAIN))

    arms = {}
    base_locker = None
    base_xquad_recs = None
    for name, heads, gain in arms_spec:
        start = perf_counter()
        ctx = nullcontext() if heads is None else scale_heads(model, heads, gain)
        with ctx as patch:
            l_res = generic_lookup_letters(model, tokenizer, locker_rows, batch_size=2)
            xq_sum, xq_recs = eval_xquad(model, tokenizer, xquad_rows, gen_per_lang=50)
            ovr_sum, _ = score_capitals_any_tokenizer(model, tokenizer, ovr_rows, cad_alpha=0.0)
            arc_sum = eval_arc_challenge(model, tokenizer, arc_rows)
            if device == "cuda":
                torch.cuda.empty_cache()
            wt_sum = eval_wikitext(model, tokenizer, blocks=32, block_size=1024)
            if device == "cuda":
                torch.cuda.empty_cache()

        l_sum = summarize(l_res)
        l_groups = {
            f"{lang}_{dist}": summarize([r for row, r in zip(locker_rows, l_res) if row["lang"] == lang and row["distance"] == dist])["both"]
            for lang in ("en", "th") for dist in ("near", "far")
        }
        arm = dict(
            edit=patch,
            seconds=perf_counter() - start,
            locker=dict(scores=l_sum, groups=l_groups),
            xquad=xq_sum,
            override=ovr_sum,
            arc=arc_sum,
            wikitext=wt_sum,
        )
        if base_locker is None:
            base_locker = l_res
            base_xquad_recs = xq_recs
        else:
            arm["locker"]["vs_original"] = compare(l_res, base_locker)["both"]
            # Paired bootstrap over 150 generated XQuAD questions for F1 delta.
            f1_a = np.array([r["f1"] for r in xq_recs if "f1" in r])
            f1_b = np.array([r["f1"] for r in base_xquad_recs if "f1" in r])
            arm["xquad"]["f1_vs_original"] = paired_gap(f1_a, f1_b)
        arms[name] = arm
        print(
            f"  {name:15s} | locker={l_sum['both']:3d}/128(th_far={l_groups['th_far']:2d}) "
            f"| xquad_f1={xq_sum['f1']*100:5.2f}%(nll={xq_sum['nll']:.3f}) "
            f"| ovr={ovr_sum['both']:2d}/48(prior={ovr_sum['prior_picks']:2d},m={ovr_sum['mean_margin']:+.2f}) "
            f"| arc={arc_sum['acc_norm']*100:5.2f}% | wt_ppl={wt_sum['ppl']:.3f} ({arm['seconds']:.1f}s)",
            flush=True,
        )

    # Also run 2-pass CAD baseline (Shi et al. 2024, alpha=0.5) on unedited model for override comparison.
    t_cad = perf_counter()
    cad_sum, _ = score_capitals_any_tokenizer(model, tokenizer, ovr_rows, cad_alpha=0.5)
    cad_sec = perf_counter() - t_cad
    cad_baseline = dict(alpha=0.5, seconds=cad_sec, override=cad_sum)
    print(
        f"  {'cad_alpha0.5':15s} | (2-pass baseline, {cad_sec:.1f}s) "
        f"ovr={cad_sum['both']:2d}/48(prior={cad_sum['prior_picks']:2d},m={cad_sum['mean_margin']:+.2f})",
        flush=True,
    )

    after = text_fingerprint(model)
    if before != after:
        raise RuntimeError("Model weights changed after rollback!")

    report = dict(
        stage="cross_model_phase2",
        model=model_id,
        revision=revision,
        device=device,
        text_before=before,
        text_after=after,
        xquad_revision=xquad_rev,
        xquad_hashes=xquad_hashes,
        arc_revision=arc_rev,
        arc_hash=arc_hash,
        algorithm1=algo1,
        arms=arms,
        cad_baseline=cad_baseline,
    )
    _write_json(output / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--xquad-revision", required=True)
    parser.add_argument("--arc-revision", required=True)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--extra-arm", default=None, help="Optional tag=L:H,L:H arm")
    args = parser.parse_args()
    run_model(
        args.model, args.revision, args.xquad_revision, args.arc_revision,
        args.output_dir, args.device, extra_arm=args.extra_arm,
    )
    print(args.output_dir / "report.json")


if __name__ == "__main__":
    main()
