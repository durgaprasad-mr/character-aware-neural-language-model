import tempfile
import unittest
from pathlib import Path

from src.data import prepare_corpus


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
