"""Write the weights of a small byte transformer by hand: addition and text in one model."""

import argparse
import bz2
import gzip
import json
import lzma
import subprocess
import tempfile
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from experiments.hand_transformer import Layer, Transformer
from experiments.hand_words import GLUE, PAIRS, SPELLING, words

CONTEXT = 4096
BOS, SILENT = 256, 257  # silent token 257 + digit + 10 * carry holds one column of a sum
VOCAB = SILENT + 20
SHARP = 40.0  # score gap between neighbouring positions; e^-40 leaks nothing visible

MIX = 0.25  # minimum weight of the English prior, even on a match
WINDOW = 8  # four direct lookups, then double the reach in each of two layers


def beliefs():
    """Typed guesses for the next byte after each kind of byte. Coarse tiers, not counts."""
    common, middle, rare = b"etaoinsr", b"dhlucmfgypwb", b"vkjxqz"
    lower = {c: w for group, w in ((common, 6), (middle, 2.5), (rare, 0.5)) for c in group}
    upper = {c - 32: 1 for c in lower}
    digits = {c: 1 for c in b"0123456789"}
    close = {c: w for group, w in ((b",.]", 5), (b"'-)|:;}&", 1), (b"([/\"!?<=>", 0.3)) for c in group}
    opening = {c: w for group, w in ((b"[", 6), (b"(&'", 1), (b"{-*<", 0.25)) for c in group}
    line = {c: w for group, w in ((b"\n", 4), (b" *[=|<{:", 1)) for c in group}
    high = {c: 1 for c in range(128, 192)}
    # First letters of the commonest function words (the of and a to in is was for with by on as
    # at it he his), then other consonants, then the rest.
    first = {c: w for group, w in ((b"t", 15), (b"oai", 9), (b"wfhspcb", 4),
                                    (b"mdrlgenu", 2), (b"vykjqxz", 0.5)) for c in group}
    every = {c: 1 for c in range(256)}
    space, newline = {32: 1}, {10: 1}
    kinds = {
        "digit": (range(48, 58), [(digits, 0.5), (space, 0.15), (close, 0.25), (lower, 0.05), (newline, 0.03)]),
        "space": ([32], [(first, 0.65), (upper, 0.14), (digits, 0.05), (opening, 0.13), (space, 0.02)]),
        "newline": ([10], [(line, 0.55), (upper, 0.25), (space, 0.15), (lower, 0.04)]),
        # Marks that say a lot about the next byte in English prose and wiki markup.
        "comma": ([44], [(space, 0.88), (digits, 0.05), (newline, 0.02)]),
        "stop": ([46], [(space, 0.6), (newline, 0.15), (lower, 0.1), (digits, 0.05), (opening, 0.03)]),
        "open": ([91], [({91: 1}, 0.6), (upper, 0.1), (lower, 0.25)]),
        "shut": ([93], [({93: 1}, 0.55), (space, 0.2), (close, 0.12), (newline, 0.08)]),
        "quote": ([39], [({39: 1}, 0.5), ({115: 1}, 0.15), (space, 0.12), (upper, 0.1), (lower, 0.05)]),
        "equals": ([61], [({61: 1}, 0.45), (space, 0.15), (newline, 0.1), (upper, 0.08), (digits, 0.08)]),
        "entity": ([38], [({c: 1 for c in b"qlga#"}, 0.85), (lower, 0.08), (space, 0.05)]),
        "colon": ([58], [(space, 0.28), (upper, 0.25), (lower, 0.14), ({47: 1}, 0.12), (digits, 0.08), (opening, 0.08)]),
        "dash": ([45], [(lower, 0.37), (upper, 0.18), (digits, 0.2), (space, 0.15), ({45: 1}, 0.05)]),
        "left": ([40], [(digits, 0.33), (upper, 0.22), (lower, 0.23), (opening, 0.18)]),
        "right": ([41], [(space, 0.52), (close, 0.32), (newline, 0.08), (opening, 0.04)]),
        "bullet": ([42], [(space, 0.4), (opening, 0.35), (upper, 0.14), ({42: 1}, 0.06)]),
        "brace": ([123], [({123: 1}, 0.65), (upper, 0.07), (lower, 0.2), ({124: 1}, 0.04)]),
        "end_brace": ([125], [({125: 1}, 0.65), (newline, 0.17), (space, 0.1), (close, 0.05)]),
        "tag": ([60], [({47: 1}, 0.5), (lower, 0.46)]),
        "utf8_lead": (range(192, 256), [(high, 0.999)]),
        "utf8_more": (range(128, 192), [(high, 0.22), ({c: 1 for c in range(194, 245)}, 0.44),
                                          (space, 0.08), (close, 0.12), (lower, 0.1)]),
    }
    # Even an unknown name tends to alternate consonants and vowels. Keep some mass for exceptions.
    likely = {
        "a": "nrltmsidc", "b": "aerilou", "c": "ohateiukr", "d": "eiaour",
        "e": "rnsdltmc", "f": "oieafru", "g": "eariohlu", "h": "eaoiur",
        "i": "nstrcloem", "j": "oauie", "k": "eiaslyo", "l": "eialoytu",
        "m": "eaipoub", "n": "dgtesica", "o": "nrfuomlst", "p": "reloaihu",
        "q": "u", "r": "eaionstyd", "s": "teiahosuc", "t": "hieoartus",
        "u": "nslrtcm", "v": "eiao", "w": "ahieon", "x": "tpiea",
        "y": "sniea", "z": "aeiou",
    }
    for letter, following in likely.items():
        favoured = {c: 1 for c in following.encode()}
        if letter == "h":  # th + e/a, sh + e and ch + a
            favoured.update({ord("e"): 5, ord("a"): 3})
        mass = 0.70 if letter == "q" else 0.50
        continuation = [(favoured, mass), (lower, 0.74 - mass)]
        kinds[letter] = ([ord(letter)], continuation + [(space, 0.15), (close, 0.09), (newline, 0.01)])
        kinds[letter.upper()] = ([ord(letter.upper())], continuation + [(upper, 0.13), (space, 0.05), (close, 0.06)])
    used = {c for members, _ in kinds.values() for c in members}
    rest = [(lower, 0.3), (upper, 0.15), (space, 0.2), (close, 0.15), (opening, 0.08), (digits, 0.05), (newline, 0.06)]
    kinds["mark"] = ([c for c in range(256) if c not in used] + [BOS], rest)

    def distribution(parts):
        p = np.zeros(256)
        for group, mass in [*parts, (every, 1 - sum(m for _, m in parts))]:
            for c, weight in group.items():
                p[c] += mass * weight / sum(group.values())
        return p

    # Each of these disjoint contexts replaces the corresponding one-byte prior.
    noun = {c: w for group, w in ((b"sc", 6), (b"pmbdf", 4), (b"arwlhgte", 3),
                                   (b"uoinvk", 2), (b"jyqxz", 0.5)) for c in group}
    pairs = {
        b"the ": [(noun, 0.6), (upper, 0.19), (digits, 0.06), (opening, 0.14)],
        b"a ": [({c: w for c, w in noun.items() if c not in b"aeiou"}, 0.78), (upper, 0.07), (opening, 0.12)],
        b"an ": [({c: 1 for c in b"aeiou"}, 0.75), (upper, 0.10), (opening, 0.13)],
        b"[[": [(upper, 0.43), (first, 0.33), (digits, 0.15), ({67: 2, 73: 1}, 0.06)],
        b"]]": [(space, 0.49), (close, 0.2), (newline, 0.15), (lower, 0.08), (opening, 0.06)],
        b"{{": [(lower, 0.65), (upper, 0.26), (space, 0.05)],
        b"}}": [(newline, 0.55), (space, 0.23), (close, 0.1), (opening, 0.09)],
        b"==": [(space, 0.4), (newline, 0.27), ({61: 1}, 0.14), (upper, 0.15)],
        b"''": [({39: 1}, 0.29), (space, 0.18), (upper, 0.18), (lower, 0.14), (opening, 0.1), (close, 0.09)],
        b". ": [(upper, 0.55), ({84: 4, 73: 2, 65: 1, 72: 1}, 0.22), (opening, 0.12), (space, 0.05)],
        b"\n\n": [(upper, 0.37), (line, 0.28), (opening, 0.23), (lower, 0.08)],
        b"[[1": [(digits, 0.92), (close, 0.05)],
    }
    table = [(members, distribution(parts)) for members, parts in kinds.values()]
    by_byte = {c: p for members, p in table for c in members}
    return table, {s: distribution(parts) - by_byte[s[-1]] for s, parts in pairs.items()}


# Share given to the typed words once this many letters are known. Few unlisted words fit a long prefix.
TRUST = {1: 0.65, 2: 0.75}
LONG_TRUST = 0.85
AFTER_WORD = {32: 0.78, 44: 0.07, 46: 0.05, 93: 0.05, 10: 0.02, 115: 0.03}
AFTER_GLUE = {32: 0.97, 44: 0.01, 46: 0.01, 10: 0.01}


def word_steps():
    """What follows each prefix: {letters typed so far, at most the last 7: {next byte: weight}}."""
    steps = {}
    glue = set(GLUE.split())
    for word, weight in words().items():
        text = word.encode()
        whole = text[-1:].isalpha()
        ending = AFTER_GLUE if word in glue else AFTER_WORD
        for n in range(1, len(text) + whole):
            if not text[:n].isalpha():
                break  # only letters can lead here
            after = {text[n]: 1.0} if n < len(text) else ending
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
        # Combine bytes with a shared destination before attention, e.g. all ten digits.
        targets = sorted({t for _, t, _ in copies})
        channel = {t: i for i, t in enumerate(targets)}
        value, output = np.zeros((self.width, len(targets))), np.zeros((len(targets), self.width))
        for source, target, weight in copies:
            value[source, channel[target]] += weight
            output[channel[target], target] = 1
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


def word_prefixes(b):
    """Keep contiguous letters only, both here and just before each candidate."""
    neurons = []
    for start, name in enumerate(("here", "past")):
        letters = {}
        for i in range(WINDOW):
            j = i + start
            letters[b("letter", j)] = 1
            # A single missing letter subtracts more than the largest byte or square.
            for source, limit in (("code", 257), ("square", 257**2)):
                gate = {r: limit for r in letters}
                neurons.append((gate | {b(source, j): 1}, -limit * (i + 1), {b(name + source, i): 1}))
            # Log weight of "no match" drops from 40 to 3, 0, -2 after 2, 3, 4 letters.
            if start == 0 and i in (1, 2, 3):
                neurons.append((dict(letters), -i, {b("escape"): (3 - SHARP, -3, -2)[i - 1]}))
    return neurons


def shape(c):
    """Letters and numbers vary inside markup. Punctuation usually stays the same."""
    if (c < 32 and c != 10) or c == 127:
        return 0
    for low, high in ((65, 90), (97, 122), (48, 57), (128, 191), (192, 223), (224, 239), (240, 255)):
        if low <= c <= high:
            return low
    return c


SHAPES = sorted({shape(c) for c in range(256)})


def recall(b, length, strength, kind="byte"):
    """Attend to the byte after a matching suffix, or to BOS if the suffix is unfamiliar."""
    one, bos = b("one"), b("token", BOS)
    word = kind == "word"
    # -SHARP * sum((x-y)^2) for each earlier position. Omit the distance term on BOS.
    query = [{one: -SHARP}, {}, {one: SHARP, b("escape"): 1} if word else {}]
    key = [{}, {one: 1, bos: -1}, {bos: 1}]
    prefix = "shape" if kind == "shape" else ""
    x, y = ("here", "past") if word else (prefix, prefix)
    for i in range(length):
        j = i if word else i + 1
        key[0][b(y + "square", j)] = 1
        query[1][b(x + "square", i)] = -SHARP
        query.append({b(x + "code", i): 2 * SHARP})
        key.append({b(y + "code", j): 1})
        if kind == "byte":
            query[1][b("upper", i)] = -SHARP
            query.append({b("upper", i): 2 * SHARP, one: -SHARP})
            key.append({b("upper", j): 1})
    if kind == "shape":
        copies = [(b("token", c), b("pattern", SHAPES.index(shape(c))), strength) for c in range(256)]
    else:
        copies = [(b("token", c), b("logit", c), strength) for c in range(256)]
    if kind == "byte" and length == 4:  # one exact 4-byte match ties with the English prior
        copies.append((bos, b("unknown"), 1))
    return b.head(query, key, copies)


def prefix_gate(b, prefix, boundary):
    """MIX + unused copy weight on a literal match. A single mismatch subtracts at least 2."""
    reads = {b("unknown"): 1}
    bias = MIX
    for i, c in enumerate(reversed(prefix)):
        code = bytes([c]).lower()[0] + 1
        reads[b("code", i)] = 4 * code
        reads[b("square", i)] = -2
        bias -= 2 * code**2
        if c != code - 1:
            reads[b("upper", i)] = 2
            bias -= 2
        elif i != len(prefix) - 1:  # allow a capital at the start
            reads[b("upper", i)] = -2
    if boundary:
        reads[b("letter", len(prefix))] = -2
    return reads, bias


def dictionary(b):
    neurons = []
    for (prefix, whole), after in word_steps().items():
        trust, total = TRUST.get(len(prefix), LONG_TRUST), sum(after.values())
        reads, bias = prefix_gate(b, prefix, whole)
        writes = {b("logit", c): trust * weight / total for c, weight in after.items()}
        # Subtract the fallback share once in the next MLP instead of 256 writes per prefix.
        writes[b("discount")] = trust
        neurons.append((reads, bias, writes))
    return neurons


def phrase_steps():
    """Additional evidence for a continuation, capped as more of it is supplied."""
    steps = {}

    def suggest(context, tail, weight):
        for i, c in enumerate(tail):
            node = steps.setdefault(context + tail[:i], {})
            node[c] = node.get(c, 0) + weight * 4**i

    for left, right, weight in PAIRS:
        choices = right.encode().split()
        for first in left.encode().split():
            for second in choices:
                suggest(first + b" ", second + b" ", weight / len(choices))
    for lead, rest in (
        (b"http:", b"//"), (b"https:", b"//"), (b"www", b"."),
        (b"&q", b"uot;"), (b"&a", b"mp;"), (b"&l", b"t;"), (b"&g", b"t;"),
        (b"[[Ca", b"tegory:"), (b"[[Im", b"age:"),
        (b"<ti", b"tle>"), (b"</ti", b"tle>"), (b"<id", b">"), (b"</id", b">"),
    ):
        suggest(lead, rest, 3)
    return steps


def build(solver=True, *, word_memory=True):
    features = ("code", "square", "letter", "upper", "shapecode", "shapesquare")
    b = Builder(
        {"token": VOCAB, "one": 1, "pos": 1, "pos2": 1, "previous": 4}
        | {name: 2 * WINDOW + 1 for name in features}
        | {prefix + name: WINDOW for prefix in ("here", "past") for name in ("code", "square")}
        | {"escape": 1, "unknown": 1, "discount": 1, "link": 1, "pattern": len(SHAPES), "logit": VOCAB, "seen": 20}
        | {k: 1 for k in ("eq", "plus", "start", "nd_plus", "nd_silent", "a_start", "a_ends", "a", "b",
                          "in_a", "in_b", "begin", "answer", "col_a", "col_b", "any", "more", "done")}
    )
    one, pos, pos2 = b("one"), b("pos"), b("pos2")
    token = lambda c: b("token", c)
    digits = range(48, 58)

    tokens, positions = np.zeros((VOCAB, b.width)), np.zeros((CONTEXT, b.width))
    tokens[range(VOCAB), list(b.at["token"])] = 1
    for c in range(256):
        byte = bytes([c])
        code = byte.lower()[0] + 1  # zero is reserved for a missing byte
        form = shape(c) + 1
        tokens[c, [b(name) for name in features]] = code, code**2, byte.isalpha(), byte.isupper(), form, form**2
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

    def look_back(distance, indices):
        copies = [(b(name, i), b(name, i + distance), 1) for name in features for i in indices]
        if distance == 1:
            for c in range(VOCAB):
                kind = 0 if c in digits else 1 if c == 43 else 2 if c >= SILENT else 3
                copies.append((token(c), b("previous", kind), 1))
        return fetch({pos: 1, one: -distance}, copies)

    # Repeated longer strings deserve more weight than common three-byte endings.
    copy_back = [look_back(i, [0]) for i in range(1, WINDOW // 2 + 1)]
    copy_back.append(latest([token(91), token(93)], [(token(91), b("link"), 1)]))
    short = [look_back(WINDOW // 2, range(1, WINDOW // 2 + 1)), recall(b, 3, 0.25), recall(b, 4, 1)]
    long = [look_back(WINDOW, range(1, WINDOW + 1)), recall(b, WINDOW, 2),
            recall(b, 4, 0.5, "shape"), recall(b, WINDOW, 0.5, "shape")]
    words_mlp = dictionary(b)
    if word_memory:
        # A single three-letter mention gets half the attention. Let it match a full prior vote.
        long.append(recall(b, WINDOW, 2 * (1 + MIX), "word"))
        words_mlp.extend(word_prefixes(b))
    fill, to_log = [], []
    table, replacements = beliefs()
    for members, p in table:
        reads = {token(c): 2 for c in members} | {b("unknown"): 1, b("discount"): -1}
        fill.append((reads, MIX - 2, {b("logit", c): v for c, v in enumerate(p)}))
    for context, delta in replacements.items():
        reads, bias = prefix_gate(b, context, context[:1].isalpha())
        fill.append((reads, bias, {b("logit", c): v for c, v in enumerate(delta)}))
    for context, after in phrase_steps().items():
        reads, bias = prefix_gate(b, context, context[:1].isalpha())
        scale = max(1, sum(after.values()) / 3)
        fill.append((reads, bias, {b("logit", c): v / scale for c, v in after.items()}))
    for endings, following, strength in SPELLING:
        for ending in endings.encode().split():
            reads, bias = prefix_gate(b, ending, False)
            reads[b("discount")] = -1
            if following == " ":  # Word-final suffixes need a stem, e.g. -ing in walking.
                reads[b("letter", len(ending))] = 2
                bias -= 2
            writes = {b("logit", c): strength / len(following) for c in following.encode()}
            fill.append((reads, bias, writes))
    # Reward a surprising type recurring after the same pattern, e.g. ':' after '[[aa'.
    for i, form in enumerate(SHAPES):
        prior = {97: 0.6, 32: 0.15, 65: 0.05, 48: 0.05}.get(form, 0.02)
        gain = -np.log(prior)
        writes = {b("logit", c): gain for c in range(256) if shape(c) == form}
        to_log.append(({b("pattern", i): 1}, -prior, writes))
        if len(writes) == 1 and form != 32:
            fill.append(({b("pattern", i): 1}, -0.125, {b("logit", form): 0.5}))
    # Convert the summed evidence in place. The residual already supplies slope 1.
    knots = 2.0 ** np.arange(-18, 5)
    slopes = np.diff(np.log(knots)) / np.diff(knots)
    for c in range(256):
        for knot, bend in zip(knots[:-1], np.diff(slopes, prepend=1)):
            to_log.append(({b("logit", c): 1}, -knot, {b("logit", c): bend}))

    layers = [Layer(copy_back), Layer(short, words_mlp), Layer(long, fill),
              Layer([recall(b, 2 * WINDOW, 3)], to_log)]
    if solver:
        add_solver(b, layers, fetch, latest, token, digits)
    for layer in layers:
        if layer.mlp:
            layer.mlp = b.mlp(layer.mlp)
    unembed = np.zeros((b.width, VOCAB))
    unembed[list(b.at["logit"]), range(VOCAB)] = 1
    # A closing bracket is plausible inside a link or immediately after another closing bracket.
    unembed[one, 93], unembed[b("link"), 93], unembed[token(93), 93] = -2, 3.5, 2
    unembed[b("link"), 124] = 2
    unembed[one, BOS:] = -40  # start and silent tokens never appear in text
    return Transformer(tokens, positions, layers, unembed)


def add_solver(b, layers, fetch, latest, token, digits):
    """Long addition. After 'A+B=' write one silent token per column, then read them backwards."""
    one, pos = b("one"), b("pos")
    silent = [token(SILENT + i) for i in range(20)]
    carry = {silent[i]: 1 for i in range(10, 20)}
    is_digit = {token(c): 1 for c in digits}
    prev_digit, prev_plus, prev_silent, prev_other = b.at["previous"]
    value = lambda target: [(token(c), target, c - 48) for c in digits]

    layers[0].heads += [
        latest([token(61)], [(pos, b("eq"), 1)]),
        latest([token(43)], [(pos, b("plus"), 1)]),
        latest(silent, [(pos, b("start"), 1)]),  # last silent token: where the answer begins
    ]
    # The last position whose previous token is not a digit is where the current number starts.
    layers[1].heads.append(latest(
        [prev_plus, prev_silent, prev_other],
        [(pos, b("a_start"), 1), (prev_plus, b("nd_plus"), 1), (prev_silent, b("nd_silent"), 1)],
    ))
    number_start = b("a_start")
    # Column k is k places left of '+' and '='. k is the number of silent tokens so far.
    column_a = {b("plus"): 1, b("eq"): 1, pos: -1, one: -1}
    column_b = {b("eq"): 2, pos: -1, one: -1}
    first_a = b("a_ends")
    layers[2].heads += [
        fetch({b("plus"): 1}, [(number_start, first_a, 1), (prev_digit, b("any"), 1)]),
        fetch(column_a, value(b("a"))),
        fetch(column_b, value(b("b"))),
        fetch({b("start"): 2, pos: -1}, [(s, b("seen", i), 1) for i, s in enumerate(silent)]),
    ]
    plus_after_digit = b("any")

    def at_least_zero(x, bias, target):
        """1 when the integer x + bias >= 0."""
        return [(x, bias + 1, {target: 1}), (x, bias, {target: -1})]

    inside_a = column_a | {first_a: -1}
    inside_b = {b("eq"): 2, pos: -1, one: -2, b("plus"): -1}
    layers[2].mlp += [
        *at_least_zero(inside_a, 0, b("in_a")),
        *at_least_zero(inside_b, 0, b("in_b")),
        ({token(61): 1, b("nd_plus"): 1, plus_after_digit: 1, prev_digit: 1}, -3, {b("begin"): 1}),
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
    win = 64  # 24 after the silent-token penalty, above log evidence plus pattern and link bonuses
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


def chunk_bits(text):
    scores = _model.log_probs([BOS, *text[:-1]])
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


def score_text(path, split, count, workers, solver=True, *, word_memory=True):
    global _model
    if count < 0 or workers < 1:
        raise ValueError("Need nonnegative chunks and at least one worker")
    pieces = []
    with open(path, "rb") as f:
        for low, high in spans(split, count):
            f.seek(low)
            piece = f.read(high - low)
            if len(piece) != high - low:
                raise ValueError(f"Truncated enwik8 chunk at byte {low}")
            pieces.append(piece)
    _model = build(solver, word_memory=word_memory)
    with get_context("fork").Pool(workers) as pool:
        bits = pool.map(chunk_bits, pieces, chunksize=1)
    sizes = np.array([len(t) for t in pieces])
    restarted = {"gzip": [len(gzip.compress(t, compresslevel=9, mtime=0)) for t in pieces],
                 "bzip2": [len(bz2.compress(t, 9)) for t in pieces],
                 "xz": [len(lzma.compress(t, preset=9)) for t in pieces], "ppmd": ppmd_bytes(pieces)}
    rates = np.array(bits) / sizes
    paired = {}
    for name, packed in restarted.items():
        gap = rates - 8 * np.array(packed) / sizes  # negative: the model needs fewer bits
        se = float(gap.std(ddof=1) / len(gap) ** 0.5) if len(gap) > 1 else None
        paired[name] = {"mean": float(gap.mean()), "standard_error": se,
                        "model_better": int((gap < 0).sum())}
    total, nonzero = _model.parameters()
    return {"split": split, "chunks": len(pieces), "bytes": int(sizes.sum()), "solver": solver,
            "word_memory": word_memory, "parameters": total, "nonzero": nonzero,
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
    text.add_argument("--without-word-memory", action="store_true", help="disconnect the case-insensitive prefix head")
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
    report = score_text(args.data, args.split, args.chunks, args.workers, not args.without_solver,
                        word_memory=not args.without_word_memory)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "chunk_bits"}, indent=2))


if __name__ == "__main__":
    main()
