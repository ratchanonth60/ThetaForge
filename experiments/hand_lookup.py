"""A two-layer transformer with 240 literal weights. Give two pairs and a key, e.g. 'AC BD A'."""

import argparse

import numpy as np

from experiments.hand_transformer import Layer, Transformer

SYMBOLS = "#ABCD"  # # starts the sequence


def lookup_model():
    # Columns: 1, position, position², symbol, symbol², previous, previous², answer.
    tokens = np.array([
        [1, 0, 0, 0,  0, 0, 0, 0],
        [1, 0, 0, 1,  1, 0, 0, 0],
        [1, 0, 0, 2,  4, 0, 0, 0],
        [1, 0, 0, 3,  9, 0, 0, 0],
        [1, 0, 0, 4, 16, 0, 0, 0],
    ], float)
    positions = np.array([
        [0, 0,  0, 0, 0, 0, 0, 0],
        [0, 1,  1, 0, 0, 0, 0, 0],
        [0, 2,  4, 0, 0, 0, 0, 0],
        [0, 3,  9, 0, 0, 0, 0, 0],
        [0, 4, 16, 0, 0, 0, 0, 0],
        [0, 5, 25, 0, 0, 0, 0, 0],
    ], float)

    # At position i the score 80(i-1)j - 40j² peaks at j = i-1.
    q1 = np.array([[-80, 80, 0, 0, 0, 0, 0, 0], [-40, 0, 0, 0, 0, 0, 0, 0]], float).T
    k1 = np.array([[0, 1, 0, 0, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0, 0, 0]], float).T
    v1 = np.array([[0, 0, 0, 1, 0, 0, 0, 0], [0, 0, 0, 0, 1, 0, 0, 0]], float).T
    o1 = np.array([[0, 0, 0, 0, 0, 1, 0, 0], [0, 0, 0, 0, 0, 0, 1, 0]], float)

    # For query symbol x, favour the position whose previous symbol y equals x.
    q2 = np.array([[0, 0, 0, 80, 0, 0, 0, 0], [-40, 0, 0, 0, 0, 0, 0, 0]], float).T
    k2 = np.array([[0, 0, 0, 0, 0, 1, 0, 0], [0, 0, 0, 0, 0, 0, 1, 0]], float).T
    v2 = np.array([[0, 0, 0, 1, 0, 0, 0, 0]], float).T
    o2 = np.array([[0, 0, 0, 0, 0, 0, 0, 1]], float)

    # Nearest symbol to the copied value r maximises 2rc - c².
    unembed = np.array([
        [0, -1, -4, -9, -16],
        [0,  0,  0,  0,   0],
        [0,  0,  0,  0,   0],
        [0,  0,  0,  0,   0],
        [0,  0,  0,  0,   0],
        [0,  0,  0,  0,   0],
        [0,  0,  0,  0,   0],
        [0,  2,  4,  6,   8],
    ], float)
    layers = [Layer([(q1, k1, v1, o1)]), Layer([(q2, k2, v2, o2)])]
    return Transformer(tokens, positions, layers, unembed)


def lookup(model, prompt):
    text = prompt.replace(" ", "")
    if len(text) != 5 or set(text[:4]) != set("ABCD") or text[4] not in text[:4:2]:
        raise ValueError("Use A, B, C and D once in the pairs, then repeat either key")
    ids = [SYMBOLS.index(c) for c in "#" + text]
    return SYMBOLS[model.logits(ids)[-1].argmax()]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    try:
        print(lookup(lookup_model(), parser.parse_args().prompt))
    except ValueError as error:
        parser.error(str(error))
