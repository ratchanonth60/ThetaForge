"""Write the weights of a small byte transformer by hand: addition and text in one model."""

import argparse
import bz2
import json
import lzma
import subprocess
import tempfile
import zlib
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from experiments.hand_transformer import Layer, Transformer
from experiments.hand_words import words

CONTEXT = 4096
BOS, SILENT = 256, 257  # silent token 257 + digit + 10 * carry holds one column of a sum
VOCAB = SILENT + 20
SHARP = 40.0  # score gap between neighbouring positions; e^-40 leaks nothing visible

# Text circuit. A past position scores the sum of these for each of the last bytes that match.
# One more matching byte leaves about 5x fewer candidates (1.6 in log), and should still win
# clearly, so each step is worth 2 to 4. The last byte is worth most: without it nothing fits.
MATCH = (8.0, 4.0, 3.0, 3.0, 2.0, 2.0)
# "Nothing useful seen" ties with one 4-byte match (8+4+3+3). In a page of 4,096 bytes a repeated
# 4-byte context is about as often chance as real repetition, so it gets even odds. Longer
# matches win, shorter ones mostly lose.
UNKNOWN = 18.0
RECENT = 2.0  # extra score from the start to the end of the context: recent text is a better guide
MIX = 0.25  # share always given to the typed beliefs. Costs at most 0.42 bits on a sure copy,
# and caps a wrong copy at about 2 bits above the beliefs, instead of 5.6.


def beliefs():
    """Typed guesses for the next byte after each kind of byte. Coarse tiers, not counts."""
    common, middle, rare = b"etaoinsr", b"dhlucmfgypwb", b"vkjxqz"
    lower = {c: w for group, w in ((common, 6), (middle, 2.5), (rare, 0.5)) for c in group}
    upper = {c - 32: 1 for c in lower}
    digits = {c: 1 for c in b"0123456789"}
    close = {c: w for group, w in ((b",.]", 4), (b"'-)|:;", 1)) for c in group}
    opening = {c: w for group, w in ((b"[", 4), (b"(&'", 1)) for c in group}
    line = {c: w for group, w in ((b"\n", 4), (b" *[=|<{:", 1)) for c in group}
    high = {c: 1 for c in range(128, 192)}
    # First letters of the commonest function words (the of and a to in is was for with by on as
    # at it he his), then other consonants, then the rest.
    first = {c: w for group, w in ((b"toaiwfbh", 6), (b"scpmdrlgen", 2.5), (b"uvykjqxz", 0.5)) for c in group}
    every = {c: 1 for c in range(256)}
    space, newline = {32: 1}, {10: 1}
    kinds = {
        "lower": (range(97, 123), [(lower, 0.74), (space, 0.16), (close, 0.08), (newline, 0.01)]),
        "upper": (range(65, 91), [(lower, 0.75), (upper, 0.12), (space, 0.06), (close, 0.06)]),
        "digit": (range(48, 58), [(digits, 0.55), (space, 0.15), (close, 0.25), (newline, 0.03)]),
        "space": ([32], [(first, 0.68), (upper, 0.14), (digits, 0.06), (opening, 0.08), (space, 0.03)]),
        "newline": ([10], [(line, 0.55), (upper, 0.25), (space, 0.15), (lower, 0.04)]),
        # Marks that say a lot about the next byte in English prose and wiki markup.
        "comma": ([44], [(space, 0.88), (digits, 0.05), (newline, 0.02)]),
        "stop": ([46], [(space, 0.6), (newline, 0.15), (lower, 0.1), (digits, 0.05), (opening, 0.03)]),
        "open": ([91], [({91: 1}, 0.6), (upper, 0.1), (lower, 0.25)]),
        "shut": ([93], [({93: 1}, 0.55), (space, 0.2), (close, 0.12), (newline, 0.08)]),
        "quote": ([39], [({39: 1}, 0.5), ({115: 1}, 0.15), (space, 0.12), (upper, 0.1), (lower, 0.05)]),
        "equals": ([61], [({61: 1}, 0.45), (space, 0.15), (newline, 0.1), (upper, 0.08), (digits, 0.08)]),
        "entity": ([38], [({c: 1 for c in b"qlga"}, 0.85), (lower, 0.08), (space, 0.05)]),
        "high": (range(128, 256), [(high, 0.75), (space, 0.08), (close, 0.08), (lower, 0.04)]),
    }
    used = {c for members, _ in kinds.values() for c in members}
    rest = [(lower, 0.3), (upper, 0.15), (space, 0.2), (close, 0.15), (opening, 0.08), (digits, 0.05), (newline, 0.06)]
    kinds["mark"] = ([c for c in range(256) if c not in used] + [BOS], rest)
    table = {}
    for name, (members, parts) in kinds.items():
        p = np.zeros(256)
        for group, mass in [*parts, (every, 1 - sum(m for _, m in parts))]:
            for c, weight in group.items():
                p[c] += mass * weight / sum(group.values())
        table[name] = (list(members), p)
    return table


# Share given to the typed words once this many letters are known. Few unlisted words fit a long prefix.
TRUST = {1: 0.5, 2: 0.6, 3: 0.7}
LONG_TRUST = 0.8
AFTER_WORD = {32: 0.78, 44: 0.07, 46: 0.05, 93: 0.05, 10: 0.02, 115: 0.03}


def word_steps():
    """What follows each prefix: {letters typed so far, at most the last 7: {next byte: weight}}."""
    steps = {}
    for word, weight in words().items():
        text = word.encode()
        whole = text[-1:].isalpha()
        for n in range(1, len(text) + whole):
            if not text[:n].isalpha():
                break  # only letters can lead here
            after = {text[n]: 1.0} if n < len(text) else AFTER_WORD
            node = steps.setdefault((text[max(0, n - 7):n], n < 7), {})
            for c, share in after.items():
                node[c] = node.get(c, 0) + weight * share
    return steps


class Builder:
    """Names parts of the residual stream and turns wiring lists into plain matrices."""

    def __init__(self, sizes):
        self.at, self.width = {}, 0
        for name, size in sizes.items():
            self.at[name] = range(self.width, self.width + size)
            self.width += size

    def __call__(self, name, i=0):
        return self.at[name][i]

    def head(self, query, key, copies):
        """query and key: one {register: weight} per channel. copies: (from, to, weight)."""
        q, k = (np.zeros((self.width, len(rows))) for rows in (query, key))
        for matrix, rows in ((q, query), (k, key)):
            for channel, row in enumerate(rows):
                for register, weight in row.items():
                    matrix[register, channel] += weight
        sources = sorted({s for s, *_ in copies})
        channel = {s: i for i, s in enumerate(sources)}
        value, output = np.zeros((self.width, len(sources))), np.zeros((len(sources), self.width))
        for source, target, weight in copies:
            value[source, channel[source]] = 1
            output[channel[source], target] += weight
        return q, k, value, output

    def mlp(self, neurons):
        """neurons: (inputs {register: weight}, bias, outputs {register: weight})."""
        weights, output = np.zeros((self.width, len(neurons))), np.zeros((len(neurons), self.width))
        bias = np.zeros(len(neurons))
        for i, (reads, b, writes) in enumerate(neurons):
            for register, w in reads.items():
                weights[register, i] += w
            for register, w in writes.items():
                output[i, register] += w
            bias[i] = b
        return weights, bias, output


def build(solver=True):
    order = len(MATCH)
    b = Builder(
        {"token": VOCAB, "one": 1, "pos": 1, "pos2": 1, "back1": VOCAB}
        | {f"back{i}": 256 for i in range(2, order + 1)}
        | {"p": 256, "unknown": 1, "logit": VOCAB, "seen": 20}
        | {k: 1 for k in ("eq", "plus", "start", "nd_plus", "nd_silent", "a_start", "a_ends", "a", "b",
                          "in_a", "in_b", "begin", "answer", "col_a", "col_b", "any", "more", "done")}
    )
    one, pos, pos2 = b("one"), b("pos"), b("pos2")
    token = lambda c: b("token", c)
    digits = range(48, 58)
    tokens, positions = np.zeros((VOCAB, b.width)), np.zeros((CONTEXT, b.width))
    tokens[range(VOCAB), list(b.at["token"])] = 1
    steps = np.arange(CONTEXT)
    positions[:, one], positions[:, pos], positions[:, pos2] = 1, steps, steps**2

    def fetch(target, copies):
        """Attend to one position. target: that position as a linear mix of registers."""
        # -(j - t)^2 = 2tj - j^2 - t^2, and the last term is the same for every j.
        query = [{r: 2 * SHARP * w for r, w in target.items()}, {one: -SHARP}]
        return b.head(query, [{pos: 1}, {pos2: 1}], copies)

    def latest(flag, copies):
        """Attend to the last position where flag is 1."""
        return b.head([{one: SHARP}], [{pos: 1} | {r: CONTEXT for r in flag}], copies)

    copy_back = [
        fetch({pos: 1, one: -i}, [(token(c), b(f"back{i}", c), 1) for c in range(VOCAB if i == 1 else 256)])
        for i in range(1, order + 1)
    ]
    # Find past places that followed the same bytes, and average what came next.
    names = ["token", *(f"back{i}" for i in range(1, order + 1))]
    query = [{b(names[i], c): MATCH[i]} for i in range(order) for c in range(256)]
    key = [{b(names[i + 1], c): 1} for i in range(order) for c in range(256)]
    remember = b.head(
        [*query, {one: 1}],
        [*key, {token(BOS): UNKNOWN, pos: RECENT / CONTEXT}],
        [(token(c), b("p", c), 1 - MIX) for c in range(256)] + [(token(BOS), b("unknown"), 1)],
    )
    fill, to_log = [], []
    for members, p in beliefs().values():
        kind = {token(c): 1 for c in members}
        share = {b("p", c): v for c, v in enumerate(p)}
        fill.append((kind | {b("unknown"): 1}, -1, share))
        fill.append((kind, 0, {r: MIX * v for r, v in share.items()}))
    # One neuron per word prefix. It fires, by the share left to beliefs, only when every letter
    # matches, and moves part of that share from the byte-kind belief to the listed words.
    kind_of = {c: p for members, p in beliefs().values() for c in members}
    other = [c for c in range(VOCAB) if not (c < 128 and chr(c).isalpha())]
    for (prefix, whole), after in word_steps().items():
        n = len(prefix)
        trust, total = TRUST.get(n, LONG_TRUST), sum(after.values())
        for last in {prefix[-1], prefix[-1] - 32} if n == 1 else {prefix[-1]}:
            reads = {token(last): 2, b("unknown"): 1}
            for back in range(1, n):
                letter = prefix[-1 - back]
                reads[b(f"back{back}", letter)] = 2
                if back == n - 1:
                    reads[b(f"back{back}", letter - 32)] = 2  # a capital may start the word
            if whole:  # the byte before the word is not a letter
                reads |= {b(f"back{n}", c): 2 for c in other if n == 1 or c < 256}
            shift = -trust * kind_of[last]
            for c, weight in after.items():
                shift[c] += trust * weight / total
            fill.append((reads, MIX - 2 * (n + whole), {b("p", c): v for c, v in enumerate(shift)}))
    # ln(p) as straight lines between powers of two from 2^-18 to 1.
    knots = 2.0 ** np.arange(-18, 1)
    slopes = np.diff(np.log(knots)) / np.diff(knots)
    for c in range(256):
        for knot, bend in zip(knots[:-1], np.diff(slopes, prepend=0)):
            to_log.append(({b("p", c): 1}, -knot, {b("logit", c): bend}))

    layers = [Layer(copy_back), Layer([remember]), Layer([], fill), Layer([], to_log)]
    if solver:
        add_solver(b, layers, fetch, latest, token, digits)
    for layer in layers:
        if layer.mlp:
            layer.mlp = b.mlp(layer.mlp)
    unembed = np.zeros((b.width, VOCAB))
    unembed[list(b.at["logit"]), range(VOCAB)] = 1
    unembed[one, BOS:] = -40  # start and silent tokens never appear in text
    return Transformer(tokens, positions, layers, unembed)


def add_solver(b, layers, fetch, latest, token, digits):
    """Long addition. After 'A+B=' write one silent token per column, then read them backwards."""
    one, pos = b("one"), b("pos")
    silent = [token(SILENT + i) for i in range(20)]
    carry = {silent[i]: 1 for i in range(10, 20)}
    is_digit = {token(c): 1 for c in digits}
    before = lambda c: b("back1", c)
    before_digit = {before(c): 1 for c in digits}
    value = lambda target: [(token(c), target, c - 48) for c in digits]

    layers[0].heads += [
        latest([token(61)], [(pos, b("eq"), 1)]),
        latest([token(43)], [(pos, b("plus"), 1)]),
        latest(silent, [(pos, b("start"), 1)]),  # last silent token: where the answer begins
    ]
    # The last position whose previous token is not a digit is where the current number starts.
    layers[1].heads.append(latest(
        [before(c) for c in range(VOCAB) if c not in digits],
        [(pos, b("a_start"), 1), (before(43), b("nd_plus"), 1)]
        + [(before(SILENT + i), b("nd_silent"), 1) for i in range(20)],
    ))
    number_start = b("a_start")
    # Column k is k places left of '+' and '='. k is the number of silent tokens so far.
    column_a = {b("plus"): 1, b("eq"): 1, pos: -1, one: -1}
    column_b = {b("eq"): 2, pos: -1, one: -1}
    first_a = b("a_ends")
    layers[2].heads += [
        fetch({b("plus"): 1}, [(number_start, first_a, 1)] + [(before(c), b("any"), 1) for c in digits]),
        fetch(column_a, value(b("a"))),
        fetch(column_b, value(b("b"))),
        fetch({b("start"): 2, pos: -1}, [(s, b("seen", i), 1) for i, s in enumerate(silent)]),
    ]
    plus_after_digit = b("any")

    def at_least_zero(x, bias, target, gate=None):
        """1 when the integer x + bias >= 0."""
        return [(x, bias + 1, {target: 1}), (x, bias, {target: -1})]

    inside_a = column_a | {first_a: -1}
    inside_b = {b("eq"): 2, pos: -1, one: -2, b("plus"): -1}
    layers[2].mlp += [
        *at_least_zero(inside_a, 0, b("in_a")),
        *at_least_zero(inside_b, 0, b("in_b")),
        ({token(61): 1, b("nd_plus"): 1, plus_after_digit: 1} | before_digit, -3, {b("begin"): 1}),
        (is_digit | {b("nd_silent"): 1}, -1, {b("answer"): 1}),
    ]
    layers[3].mlp += [
        ({b("a"): 1, b("in_a"): 10}, -10, {b("col_a"): 1}),
        ({b("b"): 1, b("in_b"): 10}, -10, {b("col_b"): 1}),
    ]
    working = {s: 1 for s in silent} | {b("begin"): 1}
    left = {b("in_a"): 1, b("in_b"): 1} | carry
    gated = dict(left)
    for r, w in working.items():
        gated[r] = gated.get(r, 0) + 10 * w
    layers.append(Layer([], [
        (gated, -10, {b("more"): 1}),
        (gated, -11, {b("more"): -1}),
        ({s: 1 for s in silent[:10]} | {b("in_a"): -1, b("in_b"): -1}, 0, {b("done"): 1}),
    ]))
    total = {b("col_a"): 1, b("col_b"): 1, b("more"): 100} | carry
    win = 60  # beats every text logit (at most 0) and caps a false start near 30 bits
    write = []
    for k in range(20):
        for shift, w in ((1, 1), (0, -2), (-1, 1)):  # a bump that is 1 only when total == k
            write.append((total, shift - k - 100, {b("logit", SILENT + k): w * win}))
        digit = b("logit", 48 + k % 10)
        write.append(({b("done"): 1, silent[k]: 1}, -1, {digit: win}))
        write.append(({b("answer"): 1, b("seen", k): 1}, -1, {digit: win}))
    write.append(({b("answer"): 1} | {b("seen", k): -1 for k in range(20)}, 0, {b("logit", 10): win}))
    layers.append(Layer([], write))


def expected_sum(x, y):
    """Prompt and the full token sequence the circuit should produce for x + y."""
    prompt = [BOS, *f"{x}+{y}=".encode()]
    columns, carry = [], 0
    for k in range(max(len(str(x)), len(str(y)))):
        total = x // 10**k % 10 + y // 10**k % 10 + carry
        carry = total // 10
        columns.append(SILENT + total)
    if carry:
        columns.append(SILENT + 1)
    return prompt, [*prompt, *columns, *f"{x + y}\n".encode()]


def adds(model, x, y):
    """True when greedy decoding gives exactly the expected tokens. One pass is enough: the model
    is causal, so if every argmax matches the sequence, decoding step by step produces it."""
    prompt, full = expected_sum(x, y)
    guess = model.logits(full[:-1]).argmax(axis=1)
    return bool((guess[len(prompt) - 1:] == full[len(prompt):]).all())


def spans(split, count):
    low, high = {"practice": (0, 90_000_000), "validation": (90_000_000, 95_000_000)}[split]
    starts = range(low, high, CONTEXT - 1)
    if count and count < len(starts):
        starts = [starts[i * len(starts) // count] for i in range(count)]
    return [(s, min(high, s + CONTEXT - 1)) for s in starts]


_model = None


def chunk_bits(job):
    path, low, high = job
    with open(path, "rb") as f:
        f.seek(low)
        text = f.read(high - low)
    scores = _model.log_probs([BOS, *text][:-1])
    return -float(scores[np.arange(len(text)), list(text)].sum()) / np.log(2)


def ppmd_bytes(pieces):
    """Packed size of each piece compressed alone by 7-Zip's PPMd, order 16, 256 MiB."""
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        for i, piece in enumerate(pieces):
            (root / f"{i:05}").write_bytes(piece)
        subprocess.run(["7z", "a", "-bd", "-m0=PPMd:o=16:mem=256m", "-ms=off", "x.7z", "0*"],
                       cwd=root, check=True, capture_output=True)
        listing = subprocess.run(["7z", "l", "-slt", "x.7z"], cwd=root, check=True, capture_output=True, text=True)
    packed = {}
    for block in listing.stdout.split("\n\n"):
        fields = dict(line.split(" = ", 1) for line in block.splitlines() if " = " in line)
        if fields.get("Path", "").isdigit():
            packed[int(fields["Path"])] = int(fields["Packed Size"])
    return [packed[i] for i in range(len(pieces))]


def score_text(path, split, count, workers, solver=True):
    global _model
    _model = build(solver)
    jobs = [(str(path), *s) for s in spans(split, count)]
    with get_context("fork").Pool(workers) as pool:
        bits = pool.map(chunk_bits, jobs, chunksize=1)
    sizes = [high - low for _, low, high in jobs]
    pieces = []
    with open(path, "rb") as f:
        for _, low, high in jobs:
            f.seek(low)
            pieces.append(f.read(high - low))
    sizes = np.array(sizes)
    restarted = {"gzip": [len(zlib.compress(t, 9)) for t in pieces], "bzip2": [len(bz2.compress(t, 9)) for t in pieces],
                 "xz": [len(lzma.compress(t, lzma.FORMAT_ALONE, preset=9)) for t in pieces], "ppmd": ppmd_bytes(pieces)}
    rates = np.array(bits) / sizes
    paired = {}
    for name, packed in restarted.items():
        gap = rates - 8 * np.array(packed) / sizes  # negative: the model needs fewer bits
        paired[name] = {"mean": float(gap.mean()), "standard_error": float(gap.std(ddof=1) / len(gap) ** 0.5),
                        "model_better": int((gap < 0).sum())}
    return {"split": split, "chunks": len(jobs), "bytes": int(sizes.sum()), "solver": solver,
            "bits_per_byte": sum(bits) / sizes.sum(),
            "restarted": {k: 8 * sum(v) / sizes.sum() for k, v in restarted.items()},
            "paired_gap": paired, "chunk_bits": bits}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    ask = commands.add_parser("complete", help="continue a prompt, for example 12+34=")
    ask.add_argument("prompt")
    ask.add_argument("--limit", type=int, default=400)
    text = commands.add_parser("score", help="bits per byte on enwik8")
    text.add_argument("split", choices=("practice", "validation"))
    text.add_argument("--data", type=Path, default=Path("data/enwik8/enwik8"))
    text.add_argument("--chunks", type=int, default=0, help="evenly spaced chunks; 0 means all")
    text.add_argument("--workers", type=int, default=6)
    text.add_argument("--without-solver", action="store_true")
    text.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.command == "complete":
        prompt = [BOS, *args.prompt.encode()]
        out = build().generate(prompt, 10, args.limit)[len(prompt):]
        print(bytes(c for c in out if c < 256).decode(errors="replace").rstrip("\n"))
        return
    if args.split == "validation" and not args.output:
        parser.error("Validation needs --output, so that it runs once")
    if args.output and args.output.exists():
        parser.error(f"Already scored: {args.output}")
    report = score_text(args.data, args.split, args.chunks, args.workers, not args.without_solver)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "chunk_bits"}, indent=2))


if __name__ == "__main__":
    main()
