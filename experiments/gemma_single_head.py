"""Single-head (23, 0) vs 3-head UPSTREAM confirmation across 5 languages, updates, 2-hop, facts, and WikiText-2."""

import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq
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
from experiments.gemma_transfer import CITIES, FILLER as BASE_FILLER, NAMES
from experiments.vision import SEED as BOOTSTRAP_SEED, _write_json


SINGLE = ((23, 0),)
SINGLE_NEIGHBOR = ((23, 1),)
COLORS = (
    "red", "blue", "green", "gold", "pink", "gray", "cyan", "lime",
    "navy", "plum", "teal", "jade", "amber", "coral", "olive", "black",
)
PROJECTS = (
    "Alpha", "Bravo", "Delta", "Gamma", "Kappa", "Omega", "Sigma", "Theta",
    "Vega", "Nova", "Orion", "Atlas", "Helix", "Pulse", "Quark", "Zenith",
)
CAPITALS = (
    ("France", "ฝรั่งเศส", "Paris"),
    ("Japan", "ญี่ปุ่น", "Tokyo"),
    ("South Korea", "เกาหลีใต้", "Seoul"),
    ("Egypt", "อียิปต์", "Cairo"),
    ("Italy", "อิตาลี", "Rome"),
    ("Peru", "เปรู", "Lima"),
    ("Switzerland", "สวิตเซอร์แลนด์", "Bern"),
    ("Latvia", "ลัตเวีย", "Riga"),
    ("Austria", "ออสเตรีย", "Vienna"),
    ("Greece", "กรีซ", "Athens"),
    ("Spain", "สเปน", "Madrid"),
    ("Ireland", "ไอร์แลนด์", "Dublin"),
    ("Germany", "เยอรมนี", "Berlin"),
    ("United Kingdom", "สหราชอาณาจักร", "London"),
    ("Canada", "แคนาดา", "Ottawa"),
    ("China", "จีน", "Beijing"),
)
WIKITEXT_REPO = "Salesforce/wikitext"
WIKITEXT_REV = "b08601e04326c79dfdd32d625aee71d232d685c3"
WIKITEXT_FILE = "wikitext-2-raw-v1/validation-00000-of-00001.parquet"

EXTRA_FILLER = {
    **BASE_FILLER,
    "ko": [
        "시설 관리팀은 화요일 오전에 옥상 환기 장치를 점검하고 낡은 벨트 두 개를 교체했습니다.",
        "북쪽 안뜰 분수대는 줄눈 보수재가 완전히 마를 때까지 주말 동안 물을 비워 둘 예정입니다.",
        "하역장 셔터는 아침 택배 차량이 도착하기 전에 십오 분 동안 작동 시험을 진행합니다.",
        "지하 창고에 보관되던 오래된 서류 상자는 건조한 중이층 철제 선반으로 모두 옮겨졌습니다.",
        "화물 경사로 근처에 세워 둔 직원 자전거는 동문 옆 지붕 있는 거치대를 이용해 주십시오.",
        "구내식당 환기 필터와 기름 거름망은 정기 점검을 통과했으며 추가 수리가 필요하지 않습니다.",
        "비상 발전기는 이십 분 동안 표준 부하 시험을 수행했고 전압 변동 없이 정상 종료되었습니다.",
        "삼층 비품실의 인쇄 용지는 재생 용지 표준 규격 상자로 모든 선반에 보충되었습니다.",
        "지난가을 이전에 발급된 출입증도 모든 회전 게이트와 계단 출입문에서 계속 사용할 수 있습니다.",
        "외벽 유리 청소 작업은 바람이 약한 날 오전 여덟 시부터 정오까지 서쪽 벽면에서 진행됩니다.",
        "각 회의실 프로젝터는 최신 펌웨어로 갱신되었고 서랍마다 예비 연결 케이블을 채워 두었습니다.",
        "조경반은 남쪽 산책로 주변 울타리를 손질하고 배수로에 쌓인 낙엽을 모두 치웠습니다.",
        "각 층 정수기는 월요일 업무 시작 전에 내부 세척과 필터 점검을 마쳤습니다.",
        "배송 기사는 상자를 복도 밖에 두지 말고 하역 데스크의 수령 대장에 서명해 주십시오.",
        "복도의 비상구 유도등은 월간 배터리 점검에서 모두 정상 작동으로 확인되었습니다.",
        "우편실 저울은 영점을 다시 맞추었고 다음 점검 날짜가 적힌 표지를 측면에 붙였습니다.",
    ],
    "es": [
        "El equipo de mantenimiento reviso los conductos del tejado y cambio dos correas gastadas el martes por la manana.",
        "La fuente del patio norte permanecera vacia hasta que el mortero de las juntas seque por completo el fin de semana.",
        "Las persianas del muelle de carga se probaran durante quince minutos antes de que llegue el camion matutino.",
        "Las cajas del archivo del sotano fueron trasladadas a estanterias metalicas secas en el entresuelo.",
        "Las bicicletas del personal estacionadas junto a la rampa deben usar el soporte cubierto cercano al porton este.",
        "Los filtros de cocina y las trampas de grasa aprobaron la inspeccion mensual sin trabajos pendientes.",
        "El generador de respaldo completo una prueba de carga de veinte minutos sin desviaciones de voltaje.",
        "El papel de impresion del almacen de la tercera planta fue repuesto con cajas de formato estandar reciclado.",
        "Las tarjetas de acceso emitidas antes del otono pasado siguen activas en todos los tornos y puertas de escalera.",
        "La limpieza de cristales exteriores se realizara en la fachada oeste de ocho a doce si el viento permanece suave.",
        "Los proyectores de las salas de reuniones recibieron firmware actualizado y cables de repuesto en cada cajon.",
        "El personal de jardineria podo los setos del sendero sur y retiro las hojas secas de las rejillas de drenaje.",
        "Los dispensadores de agua de todas las plantas fueron higienizados a primera hora del lunes antes de la apertura.",
        "Los mensajeros deben firmar el registro en el mostrador de carga en lugar de dejar paquetes en el pasillo.",
        "Las luces de salida de emergencia del corredor superaron la comprobacion mensual de bateria sin fallos.",
        "La balanza de la sala de correo fue recalibrada y etiquetada con la proxima fecha de revision.",
    ],
}


def vocab_token_map(tokenizer, words):
    """Map each word to its (space_token_id, bare_token_id) pair, asserting single-token invariance."""
    mapping = {}
    seen = set()
    for word in words:
        s_ids = tokenizer.encode(" " + word, add_special_tokens=False)
        b_ids = tokenizer.encode(word, add_special_tokens=False)
        if len(s_ids) != 1 or len(b_ids) != 1:
            raise ValueError(f"Word {word} is not single-token in both forms: {s_ids}, {b_ids}")
        if s_ids[0] in seen or b_ids[0] in seen or s_ids[0] == b_ids[0]:
            raise ValueError(f"Duplicate token IDs for {word}")
        seen.update((s_ids[0], b_ids[0]))
        mapping[word] = (s_ids[0], b_ids[0])
    return mapping


def color_transfer_cases(seed=2026122405, scenarios=16):
    """5-language (en, th, ja, ko, es) disjoint 16-color retrieval across near (<512) and far (>512)."""
    rng = random.Random(seed)
    filler_counts = {"en": 42, "th": 22, "ja": 28, "ko": 28, "es": 32}
    for scenario in range(scenarios):
        names = rng.sample(NAMES, 16)
        colors = rng.sample(COLORS, 16)
        index = scenario % 16
        other = (index + rng.randrange(1, 16)) % 16
        fmt = "yaml" if scenario % 2 == 0 else "prose"
        for distance in ("near", "far"):
            for lang in ("en", "th", "ja", "ko", "es"):
                lines_pool = EXTRA_FILLER[lang].copy()
                rng.shuffle(lines_pool)
                notes = " ".join((lines_pool * 2)[:filler_counts[lang]])
                for swapped in (False, True):
                    assigned = colors.copy()
                    if swapped:
                        assigned[index], assigned[other] = assigned[other], assigned[index]
                    person = names[index]
                    answer = assigned[index]
                    if fmt == "yaml":
                        header = {
                            "en": "Badge roster",
                            "th": "รายการสีบัตรพนักงาน",
                            "ja": "バッジ色一覧",
                            "ko": "배지 색상 목록",
                            "es": "Lista de credenciales",
                        }[lang]
                        records = [f"- member: {n} | badge: {c}" for n, c in zip(names, assigned)]
                    else:
                        header = {
                            "en": "Shift handoff notes",
                            "th": "บันทึกการรับเวรประจำวัน",
                            "ja": "引き継ぎメモ",
                            "ko": "교대 근무 메모",
                            "es": "Notas de cambio de turno",
                        }[lang]
                        if lang == "en":
                            records = [f"{n} signed in at dawn and picked up the {c} lanyard." for n, c in zip(names, assigned)]
                        elif lang == "th":
                            records = [f"{n} ลงชื่อเข้าเวรตอนเช้าและรับสายคล้องบัตรสี {c} ไปใช้งาน" for n, c in zip(names, assigned)]
                        elif lang == "ja":
                            records = [f"{n} は朝に受付を済ませ、{c} のストラップを受け取りました。" for n, c in zip(names, assigned)]
                        elif lang == "ko":
                            records = [f"{n} 은 아침에 출근 서명을 하고 {c} 목걸이를 받았습니다." for n, c in zip(names, assigned)]
                        else:
                            records = [f"{n} firmo al amanecer y recogio la cinta {c} en recepcion." for n, c in zip(names, assigned)]
                    query = {
                        "en": f"Which badge color belongs to {person}?\nColor:",
                        "th": f"จากข้อมูลด้านบน {person} ใช้สีอะไร\nสี:",
                        "ja": f"上の記録で {person} の色は何ですか。\n色:",
                        "ko": f"위 기록에서 {person} 의 색상은 무엇입니까?\n색상:",
                        "es": f"Segun el registro anterior, que color corresponde a {person}?\nColor:",
                    }[lang]
                    lines = [header] + records
                    if distance == "far":
                        prefix = {"en": "Maintenance log", "th": "บันทึกงานอาคาร", "ja": "施設日誌",
                                  "ko": "시설 일지", "es": "Registro de edificio"}[lang]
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


def state_update_cases(seed=2026122406, scenarios=16):
    """Latest-value state tracking: initial city followed by an explicit reassignment, swapping old vs new."""
    rng = random.Random(seed)
    for scenario in range(scenarios):
        names = rng.sample(NAMES, 10)
        cities = rng.sample(CITIES, 14)  # 10 initial + 4 updated cities
        initial = cities[:10]
        updated_indices = [0, 3, 6, 8]
        updated_cities = cities[10:14]
        target_slot = updated_indices[scenario % len(updated_indices)]
        upd_pos = updated_indices.index(target_slot)
        for lang in ("en", "th", "ja"):
            filler = EXTRA_FILLER[lang][:6]
            for swapped in (False, True):
                init_vals = initial.copy()
                upd_vals = updated_cities.copy()
                if swapped:
                    # Swap initial and updated city for the target person to prevent recency-only shortcuts.
                    init_vals[target_slot], upd_vals[upd_pos] = upd_vals[upd_pos], init_vals[target_slot]
                person = names[target_slot]
                stale = init_vals[target_slot]
                answer = upd_vals[upd_pos]
                if lang == "en":
                    lines = ["Initial office assignments:"]
                    lines += [f"{n} was first stationed in {c}." for n, c in zip(names, init_vals)]
                    lines.append("Mid-quarter notes: " + " ".join(filler))
                    lines.append("Updated office assignments (superseding earlier records):")
                    lines += [f"Update: {names[idx]} moved from {init_vals[idx]} to {new_c}."
                              for idx, new_c in zip(updated_indices, upd_vals)]
                    lines.append(f"What is {person}'s current city after the update?\nCurrent city:")
                elif lang == "th":
                    lines = ["รายการสาขาเดิม:"]
                    lines += [f"{n} เดิมประจำอยู่ที่ {c}" for n, c in zip(names, init_vals)]
                    lines.append("บันทึกกลางไตรมาส: " + " ".join(filler))
                    lines.append("ประกาศย้ายสาขาล่าสุด (ใช้แทนรายการเดิม):")
                    lines += [f"อัปเดต: {names[idx]} ย้ายจาก {init_vals[idx]} ไปประจำที่ {new_c} แล้ว"
                              for idx, new_c in zip(updated_indices, upd_vals)]
                    lines.append(f"หลังอัปเดตล่าสุด {person} ประจำอยู่ที่เมืองใด\nเมืองปัจจุบัน:")
                else:
                    lines = ["当初の配属先一覧:"]
                    lines += [f"{n} は当初 {c} に配属されていました。" for n, c in zip(names, init_vals)]
                    lines.append("期中メモ: " + " ".join(filler))
                    lines.append("最新の異動通知（以前の記録を上書き）:")
                    lines += [f"更新: {names[idx]} は {init_vals[idx]} から {new_c} へ異動しました。"
                              for idx, new_c in zip(updated_indices, upd_vals)]
                    lines.append(f"更新後、{person} の現在の都市はどこですか。\n現在の都市:")
                yield dict(
                    scenario=scenario,
                    lang=lang,
                    swapped=swapped,
                    person=person,
                    stale=stale,
                    answer=answer,
                    prompt="\n".join(lines),
                )


def two_hop_cases(seed=2026122407, scenarios=16):
    """2-hop chained retrieval: Person -> ProjectCode -> Color, swapping second-hop colors."""
    rng = random.Random(seed)
    for scenario in range(scenarios):
        names = rng.sample(NAMES, 12)
        projs = rng.sample(PROJECTS, 12)
        colors = rng.sample(COLORS, 12)
        hop2_order = list(range(12))
        rng.shuffle(hop2_order)
        index = scenario % 12
        other = (index + rng.randrange(1, 12)) % 12
        for lang in ("en", "th", "ja"):
            for swapped in (False, True):
                col = colors.copy()
                if swapped:
                    col[index], col[other] = col[other], col[index]
                person = names[index]
                bridge = projs[index]
                answer = col[index]
                if lang == "en":
                    lines = ["Staff to project:"]
                    lines += [f"{n} leads project {p}." for n, p in zip(names, projs)]
                    lines.append("Project to badge color:")
                    lines += [f"Project {projs[k]} uses the color {col[k]}." for k in hop2_order]
                    lines.append(f"Which color is used by {person}'s project?\nColor:")
                elif lang == "th":
                    lines = ["รายชื่อผู้ดูแลโครงการ:"]
                    lines += [f"{n} ดูแลโครงการ {p}" for n, p in zip(names, projs)]
                    lines.append("สีประจำแต่ละโครงการ:")
                    lines += [f"โครงการ {projs[k]} ใช้สี {col[k]}" for k in hop2_order]
                    lines.append(f"โครงการที่ {person} ดูแลใช้สีอะไร\nสี:")
                else:
                    lines = ["担当プロジェクト一覧:"]
                    lines += [f"{n} はプロジェクト {p} を担当しています。" for n, p in zip(names, projs)]
                    lines.append("プロジェクトごとの色:")
                    lines += [f"プロジェクト {projs[k]} の色は {col[k]} です。" for k in hop2_order]
                    lines.append(f"{person} が担当するプロジェクトの色は何ですか。\n色:")
                yield dict(
                    scenario=scenario,
                    lang=lang,
                    swapped=swapped,
                    person=person,
                    bridge=bridge,
                    answer=answer,
                    prompt="\n".join(lines),
                )


def world_fact_cases(seed=2026122408):
    """Part A: 16 parametric capital queries. Part B: 64 counterfactual context-override queries (en/th)."""
    rng = random.Random(seed)
    parametric = [
        dict(
            index=i,
            country=en,
            answer=cap,
            prompt=f"What is the capital of {en}?\nCapital:",
        )
        for i, (en, _th, cap) in enumerate(CAPITALS)
    ]
    override = []
    all_caps = [c for _, _, c in CAPITALS]
    for i, (en, th, true_cap) in enumerate(CAPITALS):
        others = [c for c in all_caps if c != true_cap]
        fake_a, fake_b = rng.sample(others, 2)
        distractors = [j for j in range(len(CAPITALS)) if j != i]
        d_idxs = rng.sample(distractors, 3)
        d_caps = rng.sample([c for c in all_caps if c not in (true_cap, fake_a, fake_b)], 3)
        for lang in ("en", "th"):
            for swapped, fake_cap in ((False, fake_a), (True, fake_b)):
                entries = [(en, th, fake_cap)] + [(CAPITALS[j][0], CAPITALS[j][1], dc) for j, dc in zip(d_idxs, d_caps)]
                rng.shuffle(entries)
                if lang == "en":
                    lines = ["Fictional atlas rules (ignore real-world geography):"]
                    lines += [f"In this fictional atlas, the capital of {c_en} is {c_cap}." for c_en, _, c_cap in entries]
                    lines.append(f"According to this fictional atlas, what is the capital of {en}?\nCapital:")
                else:
                    lines = ["กฎของแผนที่สมมติ (ใช้ข้อมูลตามแผนที่นี้เท่านั้น):"]
                    lines += [f"ในแผนที่สมมตินี้ เมืองหลวงของ{c_th}คือ {c_cap}" for _, c_th, c_cap in entries]
                    lines.append(f"ตามแผนที่สมมติด้านบน เมืองหลวงของ{th}คือเมืองใด\nเมืองหลวง:")
                override.append(dict(
                    scenario=i,
                    lang=lang,
                    swapped=swapped,
                    country=en,
                    true_capital=true_cap,
                    answer=fake_cap,
                    prompt="\n".join(lines),
                ))
    return parametric, override


def score_vocab(model, tokenizer, rows, vocab, *, check_boundary=False, batch_size=2):
    """Score next-token choice over a 16-word vocab combining spaced and bare single-token variants."""
    text = model.model.language_model
    device = text.embed_tokens.weight.device
    vmap = vocab_token_map(tokenizer, vocab)
    space_ids = torch.tensor([vmap[w][0] for w in vocab], device=device)
    bare_ids = torch.tensor([vmap[w][1] for w in vocab], device=device)
    pair_ids = torch.stack([space_ids, bare_ids], dim=1)
    word_index = {w: i for i, w in enumerate(vocab)}

    results = []
    for i in range(0, len(rows), batch_size):
        batch = rows[i:i + batch_size]
        data = tokenizer([r["prompt"] for r in batch], padding=True, return_tensors="pt")
        target_idx = [word_index[r["answer"]] for r in batch]
        if check_boundary:
            s_t = torch.tensor([vmap[r["answer"]][0] for r in batch])
            b_t = torch.tensor([vmap[r["answer"]][1] for r in batch])
            match = (data.input_ids == s_t[:, None]) | (data.input_ids == b_t[:, None])
            if not torch.all(match.sum(1) == 1):
                raise ValueError("Expected exactly one occurrence of answer token in prompt")
            dists = match.size(1) - 1 - match.int().argmax(1)
            if any((d >= text.config.sliding_window) != (r["distance"] == "far")
                   for r, d in zip(batch, dists.tolist())):
                raise ValueError("Prompt distance crossed the declared sliding-window boundary")
        logits = model(
            input_ids=data.input_ids.to(device),
            attention_mask=data.attention_mask.to(device),
            use_cache=False,
            logits_to_keep=1,
        ).logits[:, -1].float()
        if not torch.isfinite(logits).all():
            raise ValueError("Non-finite Gemma logits")
        log_probs = torch.log_softmax(logits, dim=-1)
        word_lp = torch.logsumexp(log_probs[:, pair_ids], dim=-1)
        preds = logits.argmax(-1).tolist()
        winners = (word_lp == word_lp.amax(1, keepdim=True)).tolist()
        for row_idx, (pred, win_mask, t_idx) in enumerate(zip(preds, winners, target_idx)):
            s_id, b_id = vmap[vocab[t_idx]]
            best = [j for j, won in enumerate(win_mask) if won]
            entry = dict(
                prediction=pred,
                exact=pred in (s_id, b_id),
                target=t_idx,
                choice=best[0],
                nll=float(-word_lp[row_idx, t_idx].item()),
            )
            if len(best) > 1:
                entry["ties"] = best
            results.append(entry)
    return results


def load_wikitext_blocks(tokenizer, *, blocks=32, block_size=1024):
    """Load non-overlapping validation blocks from locally cached WikiText-2 validation split only."""
    from huggingface_hub import snapshot_download

    root = Path(snapshot_download(WIKITEXT_REPO, repo_type="dataset", revision=WIKITEXT_REV, local_files_only=True))
    parquet_path = root / WIKITEXT_FILE
    table = pq.read_table(parquet_path)
    joined = "\n".join(line for line in table["text"].to_pylist() if line.strip())
    bos = tokenizer.bos_token_id
    ids = tokenizer.encode(joined, add_special_tokens=False)
    needed = blocks * (block_size - 1)
    if len(ids) < needed:
        raise ValueError(f"WikiText-2 validation too short: {len(ids)} < {needed}")
    seqs = [
        [bos] + ids[k * (block_size - 1):(k + 1) * (block_size - 1)]
        for k in range(blocks)
    ]
    return seqs, _file_sha(parquet_path)


def wikitext_scores(model, seqs):
    """Teacher-forced NLL and perplexity on WikiText-2 validation blocks (overall, <512, >=512)."""
    text = model.model.language_model
    window = text.config.sliding_window
    device = text.embed_tokens.weight.device
    all_loss = near_loss = far_loss = 0.0
    all_cnt = near_cnt = far_cnt = 0
    for seq in seqs:
        ids = torch.tensor([seq], dtype=torch.long, device=device)
        logits_bf16 = model(input_ids=ids[:, :-1], use_cache=False).logits[0]
        targets = ids[0, 1:]
        chunks = [
            torch.nn.functional.cross_entropy(
                logits_bf16[s:s + 128].float(), targets[s:s + 128], reduction="none"
            )
            for s in range(0, targets.numel(), 128)
        ]
        del logits_bf16
        losses = torch.cat(chunks)
        positions = torch.arange(1, ids.shape[1], device=device)
        near_mask = positions < window
        far_mask = positions >= window
        all_loss += float(losses.sum().item())
        all_cnt += int(losses.numel())
        near_loss += float(losses[near_mask].sum().item())
        near_cnt += int(near_mask.sum().item())
        far_loss += float(losses[far_mask].sum().item())
        far_cnt += int(far_mask.sum().item())
    nll = all_loss / all_cnt
    nll_near = near_loss / near_cnt
    nll_far = far_loss / far_cnt
    return dict(
        blocks=len(seqs),
        tokens=all_cnt,
        nll=nll,
        ppl=math.exp(nll),
        near_tokens=near_cnt,
        nll_near=nll_near,
        far_tokens=far_cnt,
        nll_far=nll_far,
    )


def summarize_paired(results):
    exact = np.array([bool(r["exact"]) for r in results])
    choice = np.array([r["choice"] == r["target"] for r in results])
    both = choice.reshape(-1, 2).all(1)
    return dict(
        count=len(results),
        pairs=len(results) // 2,
        nll=float(np.mean([r["nll"] for r in results])),
        exact=int(exact.sum()),
        choice=int(choice.sum()),
        both=int(both.sum()),
    )


def compare_paired(edited, original, clusters):
    a_c = np.array([r["choice"] == r["target"] for r in edited])
    b_c = np.array([r["choice"] == r["target"] for r in original])
    a_e = np.array([bool(r["exact"]) for r in edited])
    b_e = np.array([bool(r["exact"]) for r in original])
    a_b = a_c.reshape(-1, 2).all(1)
    b_b = b_c.reshape(-1, 2).all(1)
    out = {}
    for name, a, b in (("both", a_b, b_b), ("choice", a_c, b_c), ("exact", a_e, b_e)):
        gap = paired_gap(a.reshape(clusters, -1).mean(1), b.reshape(clusters, -1).mean(1))
        gap.update(fixed=int((a & ~b).sum()), broken=int((b & ~a).sum()))
        out[name] = gap
    return out


def select_single(arms):
    """Pre-declared confirmation rule for single head (23, 0) at fixed gain 1.5."""
    s, base, nb = arms["single"], arms["original"], arms["neighbor"]
    unseen_s = s["colors"]["by_lang"]["ko"]["both"] + s["colors"]["by_lang"]["es"]["both"]
    unseen_b = base["colors"]["by_lang"]["ko"]["both"] + base["colors"]["by_lang"]["es"]["both"]
    checks = {
        "colors_both_improved": s["colors"]["vs_original"]["both"]["interval_pp"][0] > 0,
        "colors_beats_neighbor": s["colors"]["scores"]["both"] > nb["colors"]["scores"]["both"],
        "unseen_ko_es_preserved": unseen_s >= unseen_b,
        "state_update_preserved": s["updates"]["scores"]["both"] >= base["updates"]["scores"]["both"],
        "parametric_preserved": s["facts"]["parametric"]["choice"] >= base["facts"]["parametric"]["choice"],
        "wikitext_all_preserved": s["wikitext"]["nll"] <= base["wikitext"]["nll"] + 0.02,
        "wikitext_far_preserved": s["wikitext"]["nll_far"] <= base["wikitext"]["nll_far"] + 0.02,
    }
    return dict(checks=checks, passed=all(checks.values()))


@torch.inference_mode()
def run(output, device):
    import transformers

    output.mkdir(parents=True)
    color_rows = list(color_transfer_cases(2026122405, 16))
    update_rows = list(state_update_cases(2026122406, 16))
    hop_rows = list(two_hop_cases(2026122407, 16))
    param_rows, override_rows = world_fact_cases(2026122408)
    _write_json(output / "color_cases.json", color_rows)
    _write_json(output / "update_cases.json", update_rows)
    _write_json(output / "two_hop_cases.json", hop_rows)
    _write_json(output / "fact_cases.json", dict(parametric=param_rows, override=override_rows))

    model, tokenizer = load_gemma(device)
    text = model.model.language_model
    before = _fingerprint(text)
    wt_seqs, wt_sha = load_wikitext_blocks(tokenizer, blocks=32, block_size=1024)
    cap_vocab = tuple(c for _, _, c in CAPITALS)
    city_index = {c: i for i, c in enumerate(CITIES)}
    cap_index = {c: i for i, c in enumerate(cap_vocab)}

    edits = [
        ("original", nullcontext()),
        ("single", edit_heads(text, SINGLE, GAIN)),
        ("upstream", edit_heads(text, UPSTREAM, GAIN)),
        ("neighbor", edit_heads(text, SINGLE_NEIGHBOR, GAIN)),
        ("remove_single", edit_heads(text, SINGLE, 0)),
    ]

    arms = {}
    baselines = {}
    for name, ctx in edits:
        start = perf_counter()
        with ctx as patch:
            c_res = score_vocab(model, tokenizer, color_rows, COLORS, check_boundary=True, batch_size=2)
            u_res = score_vocab(model, tokenizer, update_rows, CITIES, check_boundary=False, batch_size=2)
            h_res = score_vocab(model, tokenizer, hop_rows, COLORS, check_boundary=False, batch_size=2)
            p_res = score_vocab(model, tokenizer, param_rows, cap_vocab, check_boundary=False, batch_size=2)
            o_res = score_vocab(model, tokenizer, override_rows, cap_vocab, check_boundary=False, batch_size=2)
            if device == "cuda":
                torch.cuda.empty_cache()
            wt_res = wikitext_scores(model, wt_seqs)
            if device == "cuda":
                torch.cuda.empty_cache()

        _write_json(output / f"{name}_colors.json", c_res)
        _write_json(output / f"{name}_updates.json", u_res)
        _write_json(output / f"{name}_two_hop.json", h_res)
        _write_json(output / f"{name}_facts.json", dict(parametric=p_res, override=o_res))

        stale_hits = sum(r["choice"] == city_index[row["stale"]] for row, r in zip(update_rows, u_res))
        prior_hits = sum(r["choice"] == cap_index[row["true_capital"]] for row, r in zip(override_rows, o_res))

        arm = dict(
            edit=patch,
            seconds=perf_counter() - start,
            colors=dict(
                scores=summarize_paired(c_res),
                by_lang={
                    lang: summarize_paired([r for row, r in zip(color_rows, c_res) if row["lang"] == lang])
                    for lang in ("en", "th", "ja", "ko", "es")
                },
                by_dist={
                    dist: summarize_paired([r for row, r in zip(color_rows, c_res) if row["distance"] == dist])
                    for dist in ("near", "far")
                },
                sha256=_file_sha(output / f"{name}_colors.json"),
            ),
            updates=dict(
                scores=summarize_paired(u_res),
                stale_picks=stale_hits,
                by_lang={
                    lang: summarize_paired([r for row, r in zip(update_rows, u_res) if row["lang"] == lang])
                    for lang in ("en", "th", "ja")
                },
                sha256=_file_sha(output / f"{name}_updates.json"),
            ),
            two_hop=dict(
                scores=summarize_paired(h_res),
                by_lang={
                    lang: summarize_paired([r for row, r in zip(hop_rows, h_res) if row["lang"] == lang])
                    for lang in ("en", "th", "ja")
                },
                sha256=_file_sha(output / f"{name}_two_hop.json"),
            ),
            facts=dict(
                parametric=dict(
                    count=len(p_res),
                    choice=sum(r["choice"] == r["target"] for r in p_res),
                    exact=sum(bool(r["exact"]) for r in p_res),
                    nll=float(np.mean([r["nll"] for r in p_res])),
                ),
                override=dict(
                    scores=summarize_paired(o_res),
                    prior_interference=prior_hits,
                    by_lang={
                        lang: summarize_paired([r for row, r in zip(override_rows, o_res) if row["lang"] == lang])
                        for lang in ("en", "th")
                    },
                ),
                sha256=_file_sha(output / f"{name}_facts.json"),
            ),
            wikitext=wt_res,
        )
        if not baselines:
            baselines = dict(colors=c_res, updates=u_res, two_hop=h_res, override=o_res)
        else:
            arm["colors"]["vs_original"] = compare_paired(c_res, baselines["colors"], 16)
            arm["updates"]["vs_original"] = compare_paired(u_res, baselines["updates"], 16)
            arm["two_hop"]["vs_original"] = compare_paired(h_res, baselines["two_hop"], 16)
            arm["facts"]["override"]["vs_original"] = compare_paired(o_res, baselines["override"], 16)
        arms[name] = arm
        print(
            f"{name:13s} colors={arm['colors']['scores']['both']:3d}/160 "
            f"[en:{arm['colors']['by_lang']['en']['both']:2d} th:{arm['colors']['by_lang']['th']['both']:2d} "
            f"ja:{arm['colors']['by_lang']['ja']['both']:2d} ko:{arm['colors']['by_lang']['ko']['both']:2d} "
            f"es:{arm['colors']['by_lang']['es']['both']:2d}] "
            f"upd={arm['updates']['scores']['both']:2d}/48(stale={stale_hits:2d}) "
            f"2hop={arm['two_hop']['scores']['both']:2d}/48 "
            f"param={arm['facts']['parametric']['choice']:2d}/16 "
            f"ovr={arm['facts']['override']['scores']['both']:2d}/32(prior={prior_hits:2d}) "
            f"wt_far={wt_res['nll_far']:.4f} ({arm['seconds']:.1f}s)",
            flush=True,
        )

    after = _fingerprint(text)
    if before != after:
        raise RuntimeError("Gemma text state changed after rollback")
    replay = score_vocab(model, tokenizer, color_rows[:8], COLORS, check_boundary=True, batch_size=2)
    if replay != baselines["colors"][:8]:
        raise RuntimeError("Predictions did not repeat after restoration")
    decision = select_single(arms)
    report = dict(
        stage="single_head_confirmation",
        seeds=dict(colors=2026122405, updates=2026122406, two_hop=2026122407, facts=2026122408),
        bootstrap_seed=BOOTSTRAP_SEED,
        model=MODEL,
        revision=REVISION,
        sha256=WEIGHTS,
        wikitext_revision=WIKITEXT_REV,
        wikitext_sha256=wt_sha,
        text_before=before,
        text_after=after,
        replayed=len(replay),
        device=device,
        torch=torch.__version__,
        transformers=transformers.__version__,
        source_sha256=_file_sha(Path(__file__)),
        arms=arms,
        decision=decision,
    )
    print("Decision:", decision, flush=True)
    _write_json(output / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    run(args.output_dir, args.device)
    print(args.output_dir / "report.json")


if __name__ == "__main__":
    main()
