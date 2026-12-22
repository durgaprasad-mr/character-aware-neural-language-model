import math
import tempfile
import unittest
from pathlib import Path

from benchmarks.run_benchmark import (
    evenly_spaced,
    generate,
    parse_conllu,
    render_svg,
    unigram_baseline,
)
from src.model import CharacterAwareLM


class BenchmarkHelpersTest(unittest.TestCase):
    def test_parse_conllu_skips_comments_and_multiword_ranges(self):
        text = (
            "# sent_id = 1\n"
            "1-2\tcannot\t_\t_\t_\t_\t_\t_\t_\t_\n"
            "1\tcan\tcan\tAUX\t_\t_\t0\troot\t_\t_\n"
            "2\tnot\tnot\tPART\t_\t_\t1\tadvmod\t_\t_\n"
            "\n"
            "1\tHi\thi\tINTJ\t_\t_\t0\troot\t_\t_\n"
        )
        self.assertEqual(parse_conllu(text), [["can", "not"], ["Hi"]])

    def test_evenly_spaced_is_deterministic(self):
        self.assertEqual(evenly_spaced(list(range(10)), 4), [0, 2, 5, 7])
        self.assertEqual(evenly_spaced([1, 2], 5), [1, 2])

    def test_unigram_baseline_add1(self):
        # train counts: 0->2, 1->1, vocab 2 => p(0)=3/5, p(1)=2/5
        loss, ppl = unigram_baseline([0, 0, 1], [0, 1], vocab_size=2)
        expected = -(math.log(3 / 5) + math.log(2 / 5)) / 2
        self.assertAlmostEqual(loss, expected)
        self.assertAlmostEqual(ppl, math.exp(expected))

    def test_generate_masks_unk(self):
        char_to_idx = {"<unk>": 0, "t": 1, "h": 2, "e": 3}
        idx_to_word = {0: "<unk>", 1: "the", 2: "cat"}
        model = CharacterAwareLM(len(char_to_idx), vocab_size=len(idx_to_word))
        text = generate(model, "the", char_to_idx, idx_to_word, max_chars=4,
                        steps=5, unk_word_id=0)
        self.assertNotIn("<unk>", text)
        self.assertEqual(len(text.split()), 6)

    def test_render_svg_contains_curve_and_baseline(self):
        history = [
            {"epoch": 1, "valid_ppl": 500.0},
            {"epoch": 2, "valid_ppl": 300.0},
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "chart.svg"
            render_svg(history, 800.0, path)
            svg = path.read_text(encoding="utf-8")
        self.assertIn("<polyline", svg)
        self.assertIn("unigram baseline 800.0", svg)
        self.assertIn("300.0", svg)


if __name__ == "__main__":
    unittest.main()
