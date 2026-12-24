"""Out-of-template, cross-lingual, and long-context confirmation for frozen Gemma 4 E2B attention edits."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import random
import re
from time import perf_counter

import numpy as np
import torch

from experiments.compare_vision import paired_gap
from experiments.frozen_gap import _file_sha
from experiments.gemma_recall import (
    GAIN,
    MODEL,
    REVISION,
    UPSTREAM,
    WEIGHTS,
    _fingerprint,
    edit_heads,
    load_gemma,
)
from experiments.vision import SEED as BOOTSTRAP_SEED, _write_json


CITIES = (
    "Paris", "Tokyo", "Seoul", "Cairo", "Rome", "Lima", "Bern", "Riga",
    "Lyon", "Milan", "Vienna", "Athens", "Madrid", "Dublin", "Berlin", "Boston",
)
NAMES = (
    "Niran", "Kana", "Elena", "Tarek", "Sora", "Pim", "Mina", "Arun",
    "Lina", "Kenji", "Nadia", "Omar", "Yuki", "Dara", "Vela", "Rami",
    "Hana", "Boon", "Claire", "Farid", "Tessa", "Koji", "Sita", "Mateo",
)
TEAMS = ("ops", "lab", "map", "net", "hub", "dev", "art", "log")
LONG_CONTEXT = Path(__file__).resolve().parents[1] / "examples/gemma/long_context.jsonl"
CITY_PATTERN = re.compile(r"(?<![A-Za-z0-9])(" + "|".join(CITIES) + r")(?![A-Za-z0-9])")

FILLER = {
    "en": [
        "Building maintenance checked the rooftop vents and replaced two worn belts on Tuesday morning.",
        "The north courtyard fountain stays drained until the masonry grout cures over the weekend.",
        "Loading bay shutters will be tested for fifteen minutes before the morning parcel truck arrives.",
        "Archive boxes from the basement annex have been moved to dry steel shelving on the mezzanine.",
        "Staff bicycles parked near the service ramp should use the covered rack beside the east gate.",
        "Kitchen filters and grease traps passed routine inspection with no follow-up work required.",
        "The backup generator ran a standard twenty-minute load test without voltage drift.",
        "Printing stock in the third-floor supply closet was restocked with recycled A4 cartons.",
        "Security badges issued prior to last autumn remain valid at every turnstile and stairwell door.",
        "Window washers will work along the west facade from eight until noon whenever wind stays light.",
        "Conference room projectors received updated firmware and fresh spare cables in each drawer.",
        "Landscape crews trimmed the hedges around the south footpath and cleared fallen leaves from drains.",
        "Water coolers on every floor were sanitized early Monday before reception opened to visitors.",
        "Delivery couriers should sign the clipboard at the loading desk rather than leaving crates outside.",
        "Emergency exit lamps along the corridor passed their monthly battery check without faults.",
        "The mailroom scale was recalibrated and labeled with the next service date for autumn.",
        "Elevator inspection certificates are posted inside the glass frame opposite the lobby counter.",
        "Acoustic panels in the auditorium foyer were vacuumed and checked for loose mounting clips.",
        "Parking gate sensors were cleaned after heavy rain left grit near the optical beam.",
        "Spare folding chairs for workshops remain stacked behind the movable partition in room four.",
        "Roof gutters above the workshop wing were flushed to keep stormwater away from the brickwork.",
        "The reception desk now keeps visitor lanyards separated into returned and cleaned trays.",
        "Thermostats in empty meeting rooms automatically step back after thirty minutes of stillness.",
        "Fire extinguishers across the storage corridor had their pressure gauges verified on schedule.",
    ],
    "th": [
        "ฝ่ายอาคารได้ตรวจสอบพัดลมระบายอากาศบนดาดฟ้าและเปลี่ยนสายพานที่สึกหรอสองเส้นเรียบร้อยแล้ว",
        "บ่อน้ำพุบริเวณลานด้านทิศเหนือจะปิดปรับปรุงชั่วคราวจนกว่าปูนยาแนวจะแห้งสนิทในช่วงสุดสัปดาห์",
        "เจ้าหน้าที่จะทดสอบประตูม้วนบริเวณจุดรับส่งพัสดุเป็นเวลาสิบห้านาทีก่อนรถขนส่งรอบเช้าจะมาถึง",
        "กล่องเอกสารเก่าจากห้องเก็บของชั้นใต้ดินถูกย้ายขึ้นไปจัดเรียงบนชั้นเหล็กที่แห้งและโปร่งแล้ว",
        "จักรยานของพนักงานที่จอดใกล้ทางลาดบริการขอความร่วมมือย้ายไปจอดที่โรงจอดมีหลังคาฝั่งตะวันออก",
        "แผ่นกรองอากาศและบ่อดักไขมันในห้องครัวกลางผ่านการตรวจประจำเดือนโดยไม่พบรายการต้องแก้ไข",
        "เครื่องปั่นไฟสำรองผ่านการทดสอบจ่ายโหลดยี่สิบนาทีตามรอบปกติโดยแรงดันไฟฟ้าคงที่ตลอดเวลา",
        "กระดาษพิมพ์ในห้องพัสดุชั้นสามได้รับการเติมสต็อกด้วยกระดาษรีไซเคิลขนาดมาตรฐานครบทุกตู้แล้ว",
        "บัตรผ่านเข้าออกที่ออกก่อนฤดูฝนปีที่แล้วยังคงใช้งานได้ตามปกติที่ประตูหมุนและบันไดหนีไฟทุกจุด",
        "ทีมทำความสะอาดกระจกภายนอกจะปฏิบัติงานฝั่งตะวันตกตั้งแต่แปดโมงถึงเที่ยงหากลมไม่แรงเกินไป",
        "เครื่องฉายภาพในห้องประชุมทุกห้องได้รับการอัปเดตเฟิร์มแวร์และเตรียมสายเชื่อมต่อสำรองไว้ในลิ้นชัก",
        "เจ้าหน้าที่สวนได้ตัดแต่งพุ่มไม้ริมทางเดินฝั่งใต้และเก็บเศษใบไม้ที่อุดตันรางระบายน้ำออกหมดแล้ว",
        "ตู้กดน้ำดื่มทุกชั้นได้รับการล้างทำความสะอาดและเปลี่ยนไส้กรองตั้งแต่เช้าวันจันทร์ก่อนเปิดทำการ",
        "ผู้ส่งสินค้าควรลงชื่อในสมุดรับพัสดุที่โต๊ะจุดขนถ่ายแทนการวางลังทิ้งไว้บริเวณทางเดินภายนอก",
        "ไฟฉุกเฉินและป้ายทางออกตลอดแนวทางเดินผ่านการทดสอบแบตเตอรี่ประจำเดือนครบทุกดวงโดยไม่พบปัญหา",
        "เครื่องชั่งพัสดุในห้องไปรษณีย์ได้รับการปรับเทียบน้ำหนักใหม่พร้อมติดสติกเกอร์รอบตรวจครั้งถัดไปแล้ว",
    ],
    "ja": [
        "施設管理部は屋上の換気扇を点検し、摩耗していたベルト二本を火曜日の朝に交換しました。",
        "北側中庭の噴水は目地の補修材が完全に乾く週末まで水を抜いた状態が続きます。",
        "搬入口のシャッターは午前の宅配便が到着する前に十五分間ほど動作確認を行います。",
        "地下倉庫に保管されていた古い資料箱は乾燥した中二階のスチール棚へ移動されました。",
        "搬入スロープ付近に停められた自転車は東門横の屋根付き駐輪場をご利用ください。",
        "調理室のフィルターとグリストラップは定期検査を通過し、追加修繕は不要と判断されました。",
        "非常用発電機は二十分間の標準負荷試験を実施し、電圧の変動なく正常に完了しました。",
        "三階備品室のコピー用紙は再生紙の標準規格カートンで各棚に補充済みです。",
        "昨秋以前に発行された入館証もすべてのゲートおよび階段扉で引き続き利用できます。",
        "外装ガラスの清掃作業は風が弱い日に限り午前八時から正午まで西側壁面で実施されます。",
        "各会議室のプロジェクターは最新ファームウェアへ更新され、予備ケーブルも引き出しに補充されました。",
        "造園班は南側歩道沿いの生け垣を剪定し、排水溝に溜まった落ち葉をすべて取り除きました。",
        "各階の給水器は月曜日の開館前に内部洗浄とフィルター点検を終えています。",
        "配送業者は荷物を屋外に置かず、荷受けカウンターの受領簿へ必ず記入してください。",
        "廊下の非常灯と誘導灯は月次のバッテリー点検で全灯正常と確認されました。",
        "郵便室の計量器は校正を済ませ、次回点検日を記したラベルを側面に貼付しています。",
    ],
}


def transfer_cases(seed=2026122404, scenarios=32):
    """Build out-of-template JSON and prose city-retrieval prompts in en, th, and ja."""
    rng = random.Random(seed)
    for scenario in range(scenarios):
        names = rng.sample(NAMES, 16)
        cities = rng.sample(CITIES, 16)
        teams = [rng.choice(TEAMS) for _ in range(16)]
        index = scenario % 16
        other = (index + rng.randrange(1, 16)) % 16
        for fmt in ("json", "prose"):
            for distance in ("near", "far"):
                for lang in ("en", "th", "ja"):
                    filler_lines = FILLER[lang].copy()
                    rng.shuffle(filler_lines)
                    # Match filler budget (~670-710 tokens) across languages past the 512-token window.
                    count = {"en": 42, "th": 22, "ja": 28}[lang]
                    notes = " ".join((filler_lines * 2)[:count])
                    for swapped in (False, True):
                        assigned = cities.copy()
                        if swapped:
                            assigned[index], assigned[other] = assigned[other], assigned[index]
                        person = names[index]
                        answer = assigned[index]
                        if fmt == "json":
                            header = {
                                "en": "Directory records",
                                "th": "บันทึกข้อมูลรายชื่อ",
                                "ja": "担当者記録一覧",
                            }[lang]
                            records = [
                                json.dumps({"person": n, "team": tm, "city": c}, ensure_ascii=False)
                                for n, tm, c in zip(names, teams, assigned)
                            ]
                            query = {
                                "en": f"Which city is listed for {person}?\nCity:",
                                "th": f"จากข้อมูลด้านบน เมืองของ {person} คือเมืองอะไร\nเมือง:",
                                "ja": f"上の記録で {person} の都市はどこですか。\n都市:",
                            }[lang]
                        else:
                            header = {
                                "en": "Weekly travel notes",
                                "th": "บันทึกการเดินทางประจำสัปดาห์",
                                "ja": "週間異動メモ",
                            }[lang]
                            if lang == "en":
                                records = [
                                    f"{n} completed the {tm} briefing and is moving to {c} on Friday."
                                    for n, tm, c in zip(names, teams, assigned)
                                ]
                                query = f"Which city is {person} moving to?\nCity:"
                            elif lang == "th":
                                records = [
                                    f"{n} สรุปงานทีม {tm} เสร็จแล้วและจะย้ายไปทำงานที่ {c} ในวันศุกร์นี้"
                                    for n, tm, c in zip(names, teams, assigned)
                                ]
                                query = f"{person} จะย้ายไปทำงานที่เมืองใด\nเมือง:"
                            else:
                                records = [
                                    f"{n} は {tm} チームの報告を終え、金曜日に {c} へ異動します。"
                                    for n, tm, c in zip(names, teams, assigned)
                                ]
                                query = f"{person} が異動する都市はどこですか。\n都市:"
                        lines = [header] + records
                        if distance == "far":
                            prefix = {"en": "Facility log", "th": "บันทึกงานอาคาร", "ja": "施設日誌"}[lang]
                            lines.append(f"{prefix}: {notes}")
                        lines.append(query)
                        yield dict(
                            scenario=scenario,
                            fmt=fmt,
                            distance=distance,
                            lang=lang,
                            swapped=swapped,
                            person=person,
                            answer=answer,
                            prompt="\n".join(lines),
                        )


def city_token_map(tokenizer):
    """Map each city to its (space_token_id, bare_token_id) pair, asserting single-token invariance."""
    mapping = {}
    seen = set()
    for city in CITIES:
        s_ids = tokenizer.encode(" " + city, add_special_tokens=False)
        b_ids = tokenizer.encode(city, add_special_tokens=False)
        if len(s_ids) != 1 or len(b_ids) != 1:
            raise ValueError(f"City {city} is not single-token in both forms: {s_ids}, {b_ids}")
        if s_ids[0] in seen or b_ids[0] in seen or s_ids[0] == b_ids[0]:
            raise ValueError(f"Duplicate city token IDs for {city}")
        seen.update((s_ids[0], b_ids[0]))
        mapping[city] = (s_ids[0], b_ids[0])
    return mapping


def lookup_cities(model, tokenizer, rows, batch_size=2):
    """Score city retrieval at the final colon, combining spaced and bare single-token city variants."""
    text = model.model.language_model
    device = text.embed_tokens.weight.device
    cmap = city_token_map(tokenizer)
    space_ids = torch.tensor([cmap[c][0] for c in CITIES], device=device)
    bare_ids = torch.tensor([cmap[c][1] for c in CITIES], device=device)
    pair_ids = torch.stack([space_ids, bare_ids], dim=1)  # (16, 2)
    city_index = {c: i for i, c in enumerate(CITIES)}

    results = []
    for i in range(0, len(rows), batch_size):
        batch = rows[i:i + batch_size]
        data = tokenizer([row["prompt"] for row in batch], padding=True, return_tensors="pt")
        target_idx = [city_index[row["answer"]] for row in batch]
        s_target = torch.tensor([cmap[row["answer"]][0] for row in batch])
        b_target = torch.tensor([cmap[row["answer"]][1] for row in batch])
        match = (data.input_ids == s_target[:, None]) | (data.input_ids == b_target[:, None])
        if not torch.all(match.sum(1) == 1):
            raise ValueError("Expected exactly one occurrence of each target city in its prompt")
        distances = match.size(1) - 1 - match.int().argmax(1)
        if any((d >= text.config.sliding_window) != (r["distance"] == "far")
               for r, d in zip(batch, distances.tolist())):
            raise ValueError("Transfer lookup distance crossed the declared sliding-window boundary")

        logits = model(
            input_ids=data.input_ids.to(device),
            attention_mask=data.attention_mask.to(device),
            use_cache=False,
            logits_to_keep=1,
        ).logits[:, -1].float()
        if not torch.isfinite(logits).all():
            raise ValueError("Non-finite Gemma logits")

        log_probs = torch.log_softmax(logits, dim=-1)
        # Combined log-prob across spaced and bare single-token surface forms of each city.
        city_lp = torch.logsumexp(log_probs[:, pair_ids], dim=-1)  # (B, 16)
        space_lp = log_probs[:, space_ids]
        preds = logits.argmax(-1).tolist()
        winners = (city_lp == city_lp.amax(1, keepdim=True)).tolist()
        space_winners = space_lp.argmax(-1).tolist()

        for row_idx, (pred, win_mask, sp_win, t_idx, dist) in enumerate(
            zip(preds, winners, space_winners, target_idx, distances.tolist())
        ):
            s_id, b_id = cmap[CITIES[t_idx]]
            best = [j for j, won in enumerate(win_mask) if won]
            entry = dict(
                prediction=pred,
                exact=pred in (s_id, b_id),
                target=t_idx,
                choice=best[0],
                space_choice=sp_win,
                nll=float(-city_lp[row_idx, t_idx].item()),
                distance=dist,
            )
            if len(best) > 1:
                entry["ties"] = best
            results.append(entry)
    return results


def greedy_decode(model, tokenizer, prompts, max_new_tokens=32):
    device = model.model.language_model.embed_tokens.weight.device
    encoded = tokenizer(prompts, padding=True, return_tensors="pt")
    input_ids = encoded.input_ids.to(device)
    attention_mask = encoded.attention_mask.to(device)
    eos = tokenizer.eos_token_id
    finished = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=device)
    generated = []
    out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=True, logits_to_keep=1)
    past = out.past_key_values
    next_tok = out.logits[:, -1].argmax(-1)
    for _ in range(max_new_tokens):
        next_tok = torch.where(finished, torch.full_like(next_tok, eos), next_tok)
        generated.append(next_tok)
        finished = finished | (next_tok == eos)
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


def parse_city(text, first_line_only=False):
    target = text
    if first_line_only:
        target = next((line.strip() for line in text.splitlines() if line.strip()), "")
    match = CITY_PATTERN.search(target)
    return match.group(1) if match else None


def greedy_eval(model, tokenizer, rows, scenario_indices, batch_size=4, max_new_tokens=32):
    subset = [(i, r) for i, r in enumerate(rows) if r["scenario"] in scenario_indices]
    records = []
    for pos in range(0, len(subset), batch_size):
        chunk = subset[pos:pos + batch_size]
        decoded = greedy_decode(model, tokenizer, [r["prompt"] for _, r in chunk], max_new_tokens=max_new_tokens)
        for (idx, row), text in zip(chunk, decoded):
            records.append(dict(
                row=idx,
                scenario=row["scenario"],
                fmt=row["fmt"],
                lang=row["lang"],
                distance=row["distance"],
                answer=row["answer"],
                response=text,
                first_line=parse_city(text, first_line_only=True),
                any_match=parse_city(text, first_line_only=False),
            ))
    return records


def summarize_greedy(records):
    out = {}
    for key in ("first_line", "any_match"):
        ok = np.array([r[key] == r["answer"] for r in records])
        both = ok.reshape(-1, 2).all(1)
        by_lang = {}
        for lang in ("en", "th", "ja"):
            sub = np.array([r[key] == r["answer"] for r in records if r["lang"] == lang])
            by_lang[lang] = dict(correct=int(sub.sum()), total=len(sub),
                                 both=int(sub.reshape(-1, 2).all(1).sum()), pairs=len(sub) // 2)
        by_fmt = {}
        for fmt in ("json", "prose"):
            sub = np.array([r[key] == r["answer"] for r in records if r["fmt"] == fmt])
            by_fmt[fmt] = dict(correct=int(sub.sum()), total=len(sub),
                               both=int(sub.reshape(-1, 2).all(1).sum()), pairs=len(sub) // 2)
        out[key] = dict(
            correct=int(ok.sum()),
            total=len(records),
            both=int(both.sum()),
            pairs=len(records) // 2,
            no_city=sum(r[key] is None for r in records),
            by_lang=by_lang,
            by_fmt=by_fmt,
        )
    return out


def repeated_ngram_rate(token_ids, n=4):
    if len(token_ids) < n:
        return 0.0
    grams = [tuple(token_ids[i:i + n]) for i in range(len(token_ids) - n + 1)]
    return 1.0 - len(set(grams)) / len(grams)


def long_context_scores(model, tokenizer, passages=None, *, check_repetition=False):
    """Measure teacher-forced NLL overall, near (<512), and far (>=512), plus optional continuation repetition."""
    if passages is None:
        passages = [json.loads(line) for line in LONG_CONTEXT.read_text(encoding="utf-8").splitlines()]
    text = model.model.language_model
    window = text.config.sliding_window
    device = text.embed_tokens.weight.device
    by_lang = {}
    rep_samples = []
    for lang in ("en", "th", "ja"):
        items = [p for p in passages if p["lang"] == lang]
        all_loss = near_loss = far_loss = 0.0
        all_cnt = near_cnt = far_cnt = 0
        for idx, item in enumerate(items):
            ids = tokenizer(item["text"], return_tensors="pt").input_ids.to(device)
            if ids.shape[1] <= window + 50:
                raise ValueError(f"Passage {item['id']} too short ({ids.shape[1]} tokens) for sliding window {window}")
            logits_bf16 = model(input_ids=ids[:, :-1], use_cache=False).logits[0]
            targets = ids[0, 1:]
            # Slice float32 cross-entropy in 128-token chunks to stay within 6 GB VRAM without changing math.
            chunks = [
                torch.nn.functional.cross_entropy(
                    logits_bf16[s:s + 128].float(), targets[s:s + 128], reduction="none"
                )
                for s in range(0, targets.numel(), 128)
            ]
            del logits_bf16
            losses = torch.cat(chunks)
            # Target at index k predicts token at sequence position k+1.
            positions = torch.arange(1, ids.shape[1], device=device)
            near_mask = positions < window
            far_mask = positions >= window
            all_loss += float(losses.sum().item())
            all_cnt += int(losses.numel())
            near_loss += float(losses[near_mask].sum().item())
            near_cnt += int(near_mask.sum().item())
            far_loss += float(losses[far_mask].sum().item())
            far_cnt += int(far_mask.sum().item())

            if check_repetition and idx < 4:
                prefix_ids = ids[:, :400]
                prefix_text = tokenizer.decode(prefix_ids[0], skip_special_tokens=True)
                cont = greedy_decode(model, tokenizer, [prefix_text], max_new_tokens=64)[0]
                cont_ids = tokenizer.encode(cont, add_special_tokens=False)
                rep_samples.append(dict(
                    id=item["id"],
                    lang=lang,
                    tokens=len(cont_ids),
                    rep4=repeated_ngram_rate(cont_ids, 4),
                    continuation=cont[:240],
                ))
        by_lang[lang] = dict(
            passages=len(items),
            tokens=all_cnt,
            nll=all_loss / all_cnt,
            near_tokens=near_cnt,
            nll_near=near_loss / near_cnt,
            far_tokens=far_cnt,
            nll_far=far_loss / far_cnt,
        )
    result = dict(languages=by_lang)
    if check_repetition:
        result["repetition"] = dict(
            mean_rep4=float(np.mean([s["rep4"] for s in rep_samples])),
            by_lang={
                lang: float(np.mean([s["rep4"] for s in rep_samples if s["lang"] == lang]))
                for lang in ("en", "th", "ja")
            },
            samples=rep_samples,
        )
    return result


def _metrics(results):
    exact = np.array([bool(r["exact"]) for r in results])
    choice = np.array([r["choice"] == r["target"] for r in results])
    space = np.array([r["space_choice"] == r["target"] for r in results])
    return dict(exact=exact, choice=choice, space_choice=space, both=choice.reshape(-1, 2).all(1))


def summarize(results):
    scores = _metrics(results)
    return dict(
        count=len(results),
        pairs=len(results) // 2,
        nll=sum(r["nll"] for r in results) / len(results),
        **{name: int(values.sum()) for name, values in scores.items()},
    )


def compare_by_scenario(edited, original, scenarios):
    if not original or len(original) % scenarios or [r["target"] for r in edited] != [r["target"] for r in original]:
        raise ValueError("Expected matching complete transfer scenarios")
    base = _metrics(original)
    gaps = {}
    for name, after in _metrics(edited).items():
        before = base[name]
        gaps[name] = paired_gap(after.reshape(scenarios, -1).mean(1), before.reshape(scenarios, -1).mean(1))
        gaps[name].update(fixed=int((after & ~before).sum()), broken=int((before & ~after).sum()))
    return gaps


def subgroup_breakdown(rows, results, scenarios):
    groups = {}
    for lang in ("en", "th", "ja"):
        groups[f"lang_{lang}"] = summarize([r for row, r in zip(rows, results) if row["lang"] == lang])
    for fmt in ("json", "prose"):
        groups[f"fmt_{fmt}"] = summarize([r for row, r in zip(rows, results) if row["fmt"] == fmt])
    for dist in ("near", "far"):
        groups[f"dist_{dist}"] = summarize([r for row, r in zip(rows, results) if row["distance"] == dist])
    for lang in ("en", "th", "ja"):
        for dist in ("near", "far"):
            groups[f"{lang}_{dist}"] = summarize(
                [r for row, r in zip(rows, results) if row["lang"] == lang and row["distance"] == dist]
            )
    for fmt in ("json", "prose"):
        for lang in ("en", "th", "ja"):
            groups[f"{fmt}_{lang}"] = summarize(
                [r for row, r in zip(rows, results) if row["fmt"] == fmt and row["lang"] == lang]
            )
    return groups


def select_transfer(arms):
    """Apply the pre-declared out-of-template and long-context confirmation criteria."""
    patch, base, neighbor = arms["patch"], arms["original"], arms["neighbor"]
    checks = {
        "both_improved": patch["vs_original"]["both"]["interval_pp"][0] > 0,
        "beats_neighbor": patch["scores"]["both"] > neighbor["scores"]["both"],
        "ja_preserved": patch["groups"]["lang_ja"]["both"] >= base["groups"]["lang_ja"]["both"],
    }
    for lang in ("en", "th", "ja"):
        p_lc = patch["long_context"]["languages"][lang]
        b_lc = base["long_context"]["languages"][lang]
        checks[f"long_{lang}_all"] = p_lc["nll"] <= b_lc["nll"] + 0.02
        checks[f"long_{lang}_far"] = p_lc["nll_far"] <= b_lc["nll_far"] + 0.02
    return dict(checks=checks, passed=all(checks.values()))


@torch.inference_mode()
def run(output, device, *, seed=2026122404, scenarios=32):
    import transformers

    output.mkdir(parents=True)
    rows = list(transfer_cases(seed, scenarios))
    _write_json(output / "cases.json", rows)
    model, tokenizer = load_gemma(device)
    text = model.model.language_model
    before = _fingerprint(text)
    neighbors = [(layer, (head + 1) % text.config.num_attention_heads) for layer, head in UPSTREAM]
    greedy_scenarios = set(range(0, scenarios, max(1, scenarios // 8)))

    arms = {}
    report = dict(
        stage="transfer_confirmation",
        seed=seed,
        scenarios=scenarios,
        prompts=len(rows),
        bootstrap_seed=BOOTSTRAP_SEED,
        model=MODEL,
        revision=REVISION,
        sha256=WEIGHTS,
        text_before=before,
        device=device,
        torch=torch.__version__,
        transformers=transformers.__version__,
        source_sha256=_file_sha(Path(__file__)),
        long_context_sha256=_file_sha(LONG_CONTEXT),
        cases_sha256=_file_sha(output / "cases.json"),
        greedy_scenarios=sorted(greedy_scenarios),
        arms=arms,
    )

    edits = [
        ("original", nullcontext(), True, True),
        ("patch", edit_heads(text, UPSTREAM, GAIN), True, True),
        ("neighbor", edit_heads(text, neighbors, GAIN), True, False),
        ("remove", edit_heads(text, UPSTREAM, 0), False, False),
    ]
    baseline = None
    baseline_greedy = None
    for name, ctx, run_greedy, check_rep in edits:
        start = perf_counter()
        with ctx as patch:
            results = lookup_cities(model, tokenizer, rows, batch_size=2)
            if device == "cuda":
                torch.cuda.empty_cache()
            lc = long_context_scores(model, tokenizer, check_repetition=check_rep)
            if device == "cuda":
                torch.cuda.empty_cache()
            g_records = greedy_eval(model, tokenizer, rows, greedy_scenarios) if run_greedy else None
        scores = summarize(results)
        groups = subgroup_breakdown(rows, results, scenarios)
        arm = dict(
            edit=patch,
            scores=scores,
            groups=groups,
            long_context=lc,
            seconds=perf_counter() - start,
        )
        _write_json(output / f"{name}.json", results)
        arm["sha256"] = _file_sha(output / f"{name}.json")
        if g_records is not None:
            _write_json(output / f"{name}_greedy.json", g_records)
            arm["greedy"] = summarize_greedy(g_records)
            arm["greedy_sha256"] = _file_sha(output / f"{name}_greedy.json")
        if baseline is None:
            baseline = results
            baseline_greedy = g_records
        else:
            arm["vs_original"] = compare_by_scenario(results, baseline, scenarios)
            # Language-specific paired bootstrap intervals for en, th, ja.
            arm["vs_original_by_lang"] = {
                lang: compare_by_scenario(
                    [r for row, r in zip(rows, results) if row["lang"] == lang],
                    [r for row, r in zip(rows, baseline) if row["lang"] == lang],
                    scenarios,
                )["both"]
                for lang in ("en", "th", "ja")
            }
            if g_records is not None and baseline_greedy is not None:
                n_g = len(greedy_scenarios)
                arm["greedy_vs_original"] = {}
                for field in ("first_line", "any_match"):
                    a = np.array([r[field] == r["answer"] for r in g_records]).reshape(-1, 2).all(1)
                    b = np.array([r[field] == r["answer"] for r in baseline_greedy]).reshape(-1, 2).all(1)
                    arm["greedy_vs_original"][field] = dict(
                        **paired_gap(a.reshape(n_g, -1).mean(1), b.reshape(n_g, -1).mean(1)),
                        fixed=int((a & ~b).sum()),
                        broken=int((b & ~a).sum()),
                    )
        arms[name] = arm
        print(
            f"{name:8s} both={scores['both']:3d}/{scores['pairs']} "
            f"(en={groups['lang_en']['both']:3d} th={groups['lang_th']['both']:3d} ja={groups['lang_ja']['both']:3d}) "
            f"json={groups['fmt_json']['both']:3d} prose={groups['fmt_prose']['both']:3d} "
            f"lc_far=[en:{lc['languages']['en']['nll_far']:.3f},th:{lc['languages']['th']['nll_far']:.3f},ja:{lc['languages']['ja']['nll_far']:.3f}] "
            f"({arm['seconds']:.1f}s)",
            flush=True,
        )

    after = _fingerprint(text)
    report["text_after"] = after
    if before != after:
        raise RuntimeError("Gemma text state changed after rollback")
    replay = lookup_cities(model, tokenizer, rows[:8], batch_size=2)
    if replay != baseline[:8]:
        raise RuntimeError("Transfer predictions did not repeat after restoration")
    report["replayed"] = len(replay)
    report["decision"] = select_transfer(arms)
    print("Decision:", report["decision"], flush=True)
    _write_json(output / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=2026122404)
    parser.add_argument("--scenarios", type=int, default=32)
    args = parser.parse_args()
    run(args.output_dir, args.device, seed=args.seed, scenarios=args.scenarios)
    print(args.output_dir / "report.json")


if __name__ == "__main__":
    main()
