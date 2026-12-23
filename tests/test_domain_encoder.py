import unittest

import numpy as np
import torch

from experiments.domain_encoder import CLASSES, class_labels, normalize

QUESTIONS = {
    "smooth-or-featured": ("smooth", "featured-or-disk", "problem"),
    "merging": ("none", "minor-disturbance", "major-disturbance", "merger"),
    "how-rounded": ("round", "in-between", "cigar-shaped"),
    "disk-edge-on": ("yes", "no"),
    "has-spiral-arms": ("yes", "no"),
}


def votes(**answers):
    """One galaxy per call; answers maps 'question:answer' to a vote count."""
    out = {}
    for question, options in QUESTIONS.items():
        counts = [answers.get(f"{question}:{option}", 0) for option in options]
        for option, count in zip(options, counts):
            out[f"{question}-euclid_{option}"] = np.array([float(count)])
        out[f"{question}-euclid_total-votes"] = np.array([float(sum(counts))])
    return out


def stack(*galaxies):
    return {key: np.concatenate([g[key] for g in galaxies]) for key in galaxies[0]}


class ClassRuleTest(unittest.TestCase):
    def test_each_class_rule_and_vote_floor(self):
        cases = [
            (votes(**{"smooth-or-featured:problem": 4}), "problem"),
            (votes(**{"smooth-or-featured:smooth": 4, "merging:merger": 2, "merging:major-disturbance": 2}), "merger"),
            (votes(**{"smooth-or-featured:smooth": 4, "how-rounded:round": 3, "merging:none": 4}), "round"),
            (votes(**{"smooth-or-featured:smooth": 4, "how-rounded:cigar-shaped": 3}), "cigar"),
            (votes(**{"smooth-or-featured:featured-or-disk": 5, "disk-edge-on:yes": 4}), "edge-on"),
            (votes(**{"smooth-or-featured:featured-or-disk": 5, "disk-edge-on:no": 4,
                      "has-spiral-arms:yes": 3}), "spiral"),
        ]
        labels, multiple = class_labels(stack(*(g for g, _ in cases)))
        self.assertEqual([CLASSES[i] for i in labels], [name for _, name in cases])
        self.assertEqual(multiple, 0)
        # Two votes on the shape question are below the floor of three.
        self.assertEqual(class_labels(votes(**{"smooth-or-featured:smooth": 4, "how-rounded:round": 2}))[0][0], -1)
        # A smooth round merger matches two rules and is dropped.
        both = votes(**{"smooth-or-featured:smooth": 4, "how-rounded:round": 3, "merging:merger": 3})
        labels, multiple = class_labels(both)
        self.assertEqual((labels[0], multiple), (-1, 1))

    def test_normalization_schemes(self):
        white = torch.full((1, 224, 224, 3), 255, dtype=torch.uint8)
        torch.testing.assert_close(normalize(white, torch.device("cpu"), "unit"), torch.ones(1, 3, 224, 224))
        imagenet = normalize(white, torch.device("cpu"), "imagenet")[0, :, 0, 0]
        torch.testing.assert_close(imagenet, (1 - torch.tensor([0.485, 0.456, 0.406])) / torch.tensor([0.229, 0.224, 0.225]))


if __name__ == "__main__":
    unittest.main()
