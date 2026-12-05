import math
import tempfile
import unittest
from pathlib import Path

import torch

from src.data import prepare_corpus
from src.model import CharacterAwareLM
from src.train import build_dataloaders, evaluate


class NextWordPairsTest(unittest.TestCase):
    def test_adjacent_targets_respect_sentence_boundaries(self):
        with tempfile.TemporaryDirectory() as directory:
            corpus = Path(directory) / "corpus.txt"
            corpus.write_text("red blue green\nsolo\nred blue\n", encoding="utf-8")
            words, _, chars, _, inputs, targets = prepare_corpus(
                str(corpus), max_chars=4, min_word_freq=2
            )

        red = [chars[c] for c in "red"] + [0]
        blue = [chars[c] for c in "blue"]
        self.assertEqual(inputs, [red, blue, red])
        self.assertEqual(targets, [words["blue"], words["<unk>"], words["blue"]])

    def test_validation_uses_training_ids_and_scores_unknown_targets(self):
        with tempfile.TemporaryDirectory() as directory:
            train = Path(directory) / "train.txt"
            valid = Path(directory) / "valid.txt"
            train.write_text("red blue\n", encoding="utf-8")
            valid.write_text("ñ blue\nred moon\n", encoding="utf-8")
            _, loader, dataset = build_dataloaders(str(train), str(valid), batch_size=1, max_chars=3)

        (known, known_target), (red, unknown_target) = list(loader)
        self.assertEqual(known.tolist(), [[dataset.char_to_idx["<unk>"], 0, 0]])
        self.assertEqual(known_target.tolist(), [dataset.word_to_idx["blue"]])
        self.assertEqual(red.tolist(), [[dataset.char_to_idx[char] for char in "red"]])
        self.assertEqual(unknown_target.tolist(), [dataset.word_to_idx["<unk>"]])

        model = CharacterAwareLM(len(dataset.char_to_idx), vocab_size=len(dataset.word_to_idx))
        loss, ppl = evaluate(model, loader, torch.device("cpu"))
        self.assertTrue(math.isfinite(loss))
        self.assertAlmostEqual(ppl, math.exp(loss))
