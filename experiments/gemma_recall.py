"""Probe and reversibly edit Gemma 4 E2B attention on bilingual synthetic lookups."""

import argparse
from contextlib import contextmanager, nullcontext
import hashlib
import math
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import torch

from experiments.compare_vision import paired_gap
from experiments.frozen_gap import _file_sha
from experiments.vision import SEED as BOOTSTRAP_SEED, _write_json


MODEL = "google/gemma-4-E2B"
REVISION = "433813a669639fd7eaa83155828e9000ed357d53"
WEIGHTS = "76dc84a5a805a2c8b91e9ccc00b8dbf8f4a99bf0d56ab25832f6e6addd4f7f57"
LETTERS = "BCDEFGHJKLMNPQRS"
LATE = ((29, 2), (34, 7))
UPSTREAM = ((23, 0), (23, 6), (28, 6))
GAIN = 1.5
LANGUAGE = Path(__file__).resolve().parents[1] / "examples/gemma/language.tsv"


def cases(seed, tables):
    """One table, two distances, two languages and a swap of the correct value."""
    rng = random.Random(seed)
    for table in range(tables):
        tail = rng.randrange(100)
        twins = table // 16 % 2 == 1
        numbers = rng.sample(range(100), 8 if twins else 16)
        keys = [f"ZR-{n:02d}{tail:02d}" for n in numbers]
        if twins:
            keys += [f"XZ-{n:02d}{tail:02d}" for n in numbers]
            rng.shuffle(keys)
        values = rng.sample(LETTERS, 16)
        index = table % 16
        if twins:
            other = next(i for i, key in enumerate(keys) if i != index and key[3:] == keys[index][3:])
        else:
            other = (index + rng.randrange(1, 16)) % 16
        serials = " ".join(str(n) for n in rng.sample(range(100000, 999999), 80))
        for distance in ("near", "far"):
            for lang, header, note, query in (
                ("en", "Locker codes", "Archived serial numbers",
                 f"Which letter is assigned to locker {keys[index]}?\nAnswer:"),
                ("th", "ตารางรหัสตู้เก็บของ", "หมายเลขเอกสารเก่า",
                 f"ตู้ {keys[index]} ใช้รหัสตัวอักษรอะไร\nคำตอบ:"),
            ):
                for swapped in (False, True):
                    labels = values.copy()
                    if swapped:
                        labels[index], labels[other] = labels[other], labels[index]
                    lines = [header] + [f"{key} = {label}" for key, label in zip(keys, labels)]
                    if distance == "far":
                        lines.append(f"{note}: {serials}")
                    lines.append(query)
                    yield dict(table=table, twins=twins, distance=distance, lang=lang, swapped=swapped,
                               key=keys[index], answer=labels[index], prompt="\n".join(lines))


@contextmanager
def edit_heads(text, heads=LATE, gain=GAIN):
    """Scale concatenated head outputs via W_O, saving the exact original BF16 columns."""
    if not heads or len(set(heads)) != len(heads) or not math.isfinite(gain) or gain < 0:
        raise ValueError("Expected distinct heads and a finite, nonnegative gain")
    blocks = []
    for layer, head in heads:
        if not (0 <= layer < len(text.layers) and 0 <= head < text.config.num_attention_heads):
            raise ValueError("Head outside this model")
        attn = text.layers[layer].self_attn
        weight = attn.o_proj.weight
        width = attn.head_dim
        if weight.requires_grad or weight.shape[1] != text.config.num_attention_heads * width:
            raise ValueError("Expected frozen, concatenated attention outputs")
        blocks.append(weight[:, head * width:(head + 1) * width])
    total = sum(p.numel() for p in text.parameters())
    touched = sum(block.numel() for block in blocks)
    if touched * 1000 > total:
        raise ValueError("Edit exceeds 0.1% of text parameters")
    originals = [block.clone() for block in blocks]
    try:
        for block in blocks:
            block.mul_(gain)
            if not torch.isfinite(block).all():
                raise ValueError("Non-finite edited weights")
        changed = sum((block != old).sum().item() for block, old in zip(blocks, originals))
        yield dict(heads=heads, gain=gain, parameters=total, touched=touched, changed=changed)
    finally:
        for block, old in zip(blocks, originals):
            block.copy_(old)
        if not all(torch.equal(block.view(torch.uint8), old.view(torch.uint8))
                   for block, old in zip(blocks, originals)):
            raise RuntimeError("Failed to restore head columns")


def load_gemma(device):
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer, Gemma4ForConditionalGeneration

    root = Path(snapshot_download(MODEL, revision=REVISION, local_files_only=True))
    if _file_sha(root / "model.safetensors") != WEIGHTS:
        raise ValueError("Gemma checkpoint does not match the pinned revision")
    tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True, padding_side="left")
    model, info = Gemma4ForConditionalGeneration.from_pretrained(
        root, local_files_only=True, dtype=torch.bfloat16, attn_implementation="eager",
        use_safetensors=True, output_loading_info=True,
    )
    if any(info.values()):
        raise ValueError(f"Incomplete Gemma checkpoint load: {info}")
    model.eval().requires_grad_(False)
    text = model.model.language_model
    if model.lm_head.weight is not text.embed_tokens.weight:
        raise ValueError("Expected tied Gemma embeddings")
    if device == "cuda":
        # Keep the 4.7 GB per-layer lookup table on CPU and transfer only requested rows.
        for name, module in text.named_children():
            if name != "embed_tokens_per_layer":
                module.to(device)
        model.lm_head.weight = text.embed_tokens.weight
        table = text.embed_tokens_per_layer
        table.register_forward_pre_hook(lambda _, args: (args[0].cpu(),))
        table.register_forward_hook(lambda _, args, out: out.to(device))
    return model, tokenizer


def lookup(model, tokenizer, rows, batch_size=2, *, inspect=False):
    """Score the first answer token against the entire vocabulary. Never feed it to the query."""
    text = model.model.language_model
    device = text.embed_tokens.weight.device
    answers = [tokenizer.encode(" " + letter, add_special_tokens=False) for letter in LETTERS]
    if any(len(ids) != 1 for ids in answers) or len(set(ids[0] for ids in answers)) != len(LETTERS):
        raise ValueError("Each answer must have a distinct single token")
    labels = dict(zip(LETTERS, (ids[0] for ids in answers)))
    codes = torch.tensor(list(labels.values()), device=device)
    results = []
    attention = []
    for i in range(0, len(rows), batch_size):
        batch = rows[i:i + batch_size]
        data = tokenizer([row["prompt"] for row in batch], padding=True, return_tensors="pt")
        target = torch.tensor([labels[row["answer"]] for row in batch])
        match = data.input_ids == target[:, None]
        if not torch.all(match.sum(1) == 1):
            raise ValueError("Expected exactly one occurrence of each answer in its table")
        distances = match.size(1) - 1 - match.int().argmax(1)
        if any((d >= text.config.sliding_window) != (r["distance"] == "far")
               for r, d in zip(batch, distances.tolist())):
            raise ValueError("Lookup distance crossed the declared window boundary")
        hooks = []
        if inspect:
            mask = match[:, None, :].to(device)
            scores = []

            def collect(module, args, output):
                scores.append((output[1][:, :, -1] * mask).sum(-1))

            hooks = [layer.self_attn.register_forward_hook(collect) for layer in text.layers]
        try:
            logits = model(input_ids=data.input_ids.to(device), attention_mask=data.attention_mask.to(device),
                           use_cache=False, logits_to_keep=1).logits[:, -1].float()
        finally:
            for hook in hooks:
                hook.remove()
        if inspect:
            attention.append(torch.stack(scores, dim=1).float().cpu())
        if not torch.isfinite(logits).all():
            raise ValueError("Non-finite Gemma logits")
        predictions = logits.argmax(-1).tolist()
        losses = torch.nn.functional.cross_entropy(logits, target.to(device), reduction="none").tolist()
        # Keep the original letter-order tie break and record ties for sensitivity checks.
        options = logits[:, codes]
        winners = (options == options.amax(1, keepdim=True)).tolist()
        for pred, mask, gold, loss, d in zip(predictions, winners, target.tolist(), losses, distances.tolist()):
            best = [token for token, won in zip(labels.values(), mask) if won]
            result = dict(prediction=pred, target=gold, correct=pred == gold, choice=best[0],
                          nll=loss, distance=d)
            if len(best) > 1:
                result["ties"] = best
            results.append(result)
    return results, torch.cat(attention) if inspect else None


def language_scores(model, tokenizer):
    """Teacher-forced next-token loss on ordinary sentences, including the first token after BOS."""
    sentences = [line.split("\t") for line in LANGUAGE.read_text(encoding="utf-8").splitlines()]
    result = {}
    for lang, phrases in zip(("en", "th"), zip(*sentences, strict=True), strict=True):
        loss = count = correct = 0
        for phrase in phrases:
            ids = tokenizer(phrase, return_tensors="pt").input_ids.to(model.lm_head.weight.device)
            logits = model(input_ids=ids[:, :-1], use_cache=False).logits[0].float()
            targets = ids[0, 1:]
            loss += torch.nn.functional.cross_entropy(logits, targets, reduction="sum").item()
            count += targets.numel()
            correct += (logits.argmax(-1) == targets).sum().item()
        result[lang] = dict(sentences=len(phrases), tokens=count, correct=correct, nll=loss / count)
    return result


def _metrics(results):
    exact = np.array([r["prediction"] == r["target"] for r in results])
    choice = np.array([r["choice"] == r["target"] for r in results])
    return dict(exact=exact, choice=choice, both=choice.reshape(-1, 2).all(1))


def summarize(results):
    scores = _metrics(results)
    return dict(count=len(results), pairs=len(results) // 2,
                nll=sum(r["nll"] for r in results) / len(results),
                **{name: int(values.sum()) for name, values in scores.items()})


def compare(edited, original):
    if not original or len(original) % 8 or [r["target"] for r in edited] != [r["target"] for r in original]:
        raise ValueError("Expected matching complete lookup tables")
    base = _metrics(original)
    gaps = {}
    tables = len(original) // 8
    for name, after in _metrics(edited).items():
        before = base[name]
        # Resample whole tables, preserving both languages, distances and counterfactuals.
        gaps[name] = paired_gap(after.reshape(tables, -1).mean(1), before.reshape(tables, -1).mean(1))
        gaps[name].update(fixed=int((after & ~before).sum()), broken=int((before & ~after).sum()))
    return gaps


def _fingerprint(text):
    digest = hashlib.sha256()
    for tensor in text.state_dict().values():
        digest.update(tensor.detach().cpu().contiguous().view(torch.uint8).numpy())
    return digest.hexdigest()


def select(arms):
    """Use the predeclared validation criteria in docs/GEMMA-RECALL.md."""
    patch, base = arms["patch"], arms["original"]
    checks = {
        "both_improved": patch["vs_original"]["both"]["interval_pp"][0] > 0,
        "beats_neighbor": patch["scores"]["both"] > arms["neighbor"]["scores"]["both"],
        "choice_preserved": patch["scores"]["choice"] >= base["scores"]["choice"],
        "exact_preserved": patch["scores"]["exact"] >= base["scores"]["exact"],
    }
    for lang in ("en", "th"):
        checks[lang] = patch["language"][lang]["nll"] <= base["language"][lang]["nll"] + 0.02
    return dict(checks=checks, selected="patch" if all(checks.values()) else "original")


@torch.inference_mode()
def run(stage, output, device, site="late"):
    import transformers

    heads, validation_seed = {"late": (LATE, 2026122402), "upstream": (UPSTREAM, 2026122403)}[site]
    seed, tables = {"inspect": (2026122401, 16), "pilot": (2026122401, 32),
                    "validate": (validation_seed, 128)}[stage]
    output.mkdir(parents=True)
    model, tokenizer = load_gemma(device)
    text = model.model.language_model
    rows = list(cases(seed, tables))
    original = _fingerprint(text)
    arms = {}
    report = dict(stage=stage, site=site, seed=seed, tables=tables, bootstrap_seed=BOOTSTRAP_SEED,
                  model=MODEL, revision=REVISION,
                  sha256=WEIGHTS, text_before=original, device=device, torch=torch.__version__,
                  transformers=transformers.__version__, source_sha256=_file_sha(Path(__file__)),
                  language_sha256=_file_sha(LANGUAGE), arms=arms)
    _write_json(output / "cases.json", rows)
    report["cases_sha256"] = _file_sha(output / "cases.json")
    neighbors = [(layer, (head + 1) % text.config.num_attention_heads) for layer, head in heads]
    edits = {"original": nullcontext(), "patch": edit_heads(text, heads),
             "neighbor": edit_heads(text, neighbors), "remove": edit_heads(text, heads, 0)}
    for name, context in edits.items():
        start = perf_counter()
        with context as patch:
            results, attention = lookup(model, tokenizer, rows, inspect=stage == "inspect")
            language = language_scores(model, tokenizer)
        scores = summarize(results)
        arms[name] = dict(edit=patch, scores=scores, language=language, seconds=perf_counter() - start)
        arms[name]["groups"] = {
            f"{lang}_{distance}": summarize([r for row, r in zip(rows, results)
                                              if row["lang"] == lang and row["distance"] == distance])
            for lang in ("en", "th") for distance in ("near", "far")
        }
        _write_json(output / f"{name}.json", results)
        arms[name]["sha256"] = _file_sha(output / f"{name}.json")
        print(name, scores, language, flush=True)
        if attention is not None:
            _write_json(output / "attention.json", attention.tolist())
            values, heads = attention.mean(0).flatten().topk(10)
            print([(divmod(n, attention.shape[-1]), round(v, 4))
                   for n, v in zip(heads.tolist(), values.tolist())])
            break
        if name == "original":
            baseline = results
        else:
            arms[name]["vs_original"] = compare(results, baseline)
    report["text_after"] = _fingerprint(text)
    if original != report["text_after"]:
        raise RuntimeError("Gemma text state changed after rollback")
    if stage != "inspect":
        replay, _ = lookup(model, tokenizer, rows[:8])
        if replay != baseline[:8]:
            raise RuntimeError("Predictions did not repeat after restoration")
        report["replayed"] = len(replay)
    if stage == "validate":
        report["decision"] = select(arms)
        print(report["decision"])
    _write_json(output / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["inspect", "pilot", "validate"])
    parser.add_argument("--site", choices=["late", "upstream"], default="late")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    run(args.stage, args.output_dir, args.device, args.site)
    print(args.output_dir / "report.json")


if __name__ == "__main__":
    main()
