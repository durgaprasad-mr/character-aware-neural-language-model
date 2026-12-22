# Character-Aware Neural Language Model

A compact PyTorch implementation of a character-aware neural language model inspired by the character-to-word modeling approach used in modern neural language modeling research. The project is designed to work with the UD EWT corpus and includes a training pipeline, data utilities, and evaluation for perplexity-based benchmarking.

## Highlights

- Character-level token encoding
- Convolutional character encoder
- Highway network refinement
- Word-level LM prediction head
- UD EWT compatible preprocessing
- PyTorch implementation with evaluation loop

## Repository structure

- `src/model.py`: character-aware model definition
- `src/data.py`: tokenization and dataset loading utilities
- `src/train.py`: training and validation pipeline
- `benchmarks/run_benchmark.py`: measured CPU benchmark (see Results)
- `benchmarks/results.json`: raw numbers from the recorded run
- `docs/benchmark-run.svg`: recorded-run output panel shown under Results
- `docs/benchmark-results.svg`: validation perplexity chart shown under Results
- `README.md`: usage and project notes

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Training

Prepare UTF-8 training and validation files with one sentence per line and whitespace between words. To use UD English-EWT, export the training and validation splits as `data/ewt_train.txt` and `data/ewt_valid.txt`.

```bash
python src/train.py \
  --train-file data/ewt_train.txt \
  --valid-file data/ewt_valid.txt \
  --save-dir runs/char_lm \
  --epochs 10 \
  --batch-size 32 \
  --learning-rate 1e-3
```

To try training and validation without downloading a corpus:

```bash
mkdir -p data
printf 'the red fox jumps\nthe blue fox runs\n' > data/toy-train.txt
printf 'the red fox runs\nñandú moves\n' > data/toy-valid.txt
python src/train.py --train-file data/toy-train.txt --valid-file data/toy-valid.txt --epochs 1
```

The command prints training and validation perplexity and saves a checkpoint in `runs/char_lm` by default. Validation uses the training vocabulary and scores unseen target words as a shared `<unk>` class.

## Model notes

This implementation follows the common research pattern:

1. Character embeddings are produced for each token.
2. A convolution block extracts local character patterns.
3. A highway layer refines the representation.
4. A final projection predicts the next word from the learned character-conditioned representation.

This design is especially useful when modeling rare and out-of-vocabulary words, which is a key motivation for character-aware language modeling.

## Recommended corpus

Use the UD English-EWT dataset or another sentence-tokenized English corpus. The parser in `src/data.py` can be adapted to the UD EWT directory layout if you have a full annotated treebank available.

## Results

Measured on 2026-12-22 with `python benchmarks/run_benchmark.py` (single run, seed 42). The script downloads UD English-EWT, trains on an evenly spaced subset of 4,000 of the 12,544 training sentences (61,068 next-word pairs), and evaluates on the full dev split (2,001 sentences, 23,147 pairs). Raw numbers are in [`benchmarks/results.json`](benchmarks/results.json).

**Read the caveat first:** this model predicts the next word from the characters of the single previous word only, so this is a bigram-style task. Its perplexity is **not** comparable to full-context language-model perplexities reported in the literature.

![Terminal output from the recorded benchmark run: per-epoch train and validation perplexity, best epoch 4 at 173.78](docs/benchmark-run.svg)

*Recorded run output (2026-12-22), epoch 4 highlighted; the same values are in [`benchmarks/results.json`](benchmarks/results.json).*

| Metric (dev split) | Value |
| --- | --- |
| Best validation perplexity (epoch 4 of 8) | 173.78 |
| Final validation perplexity (epoch 8, loss 5.2872) | 197.79 |
| Add-1 unigram baseline perplexity | 294.66 |
| Uniform baseline perplexity (= vocab size) | 4,129 |
| Parameters | 576,353 |
| Word / character vocabulary | 4,129 / 76 |
| Dev targets scored as `<unk>` | 3,337 of 23,147 (14.4%) |
| Training throughput | 3,696 pairs/s mean (149.3 s total) |
| Evaluation throughput | 12,684 pairs/s (full dev in 1.83 s) |
| Batch-1 latency | 0.25 ms median, 0.40 ms p95 |

![Validation next-word perplexity by epoch, against the unigram baseline](docs/benchmark-results.svg)

Configuration: char embedding 16, conv channels 64, hidden 128, max 20 chars/word, words with train frequency < 2 mapped to `<unk>`, AdamW at lr 3e-3, batch size 256, 8 epochs. Validation perplexity bottomed out at epoch 4 and rose afterwards, so the later epochs overfit this subset; the final-epoch number is reported alongside the best rather than instead of it.

Hardware: CPU only, AMD EPYC 9D25 (4 logical CPUs visible, 4 PyTorch threads) in a shared VM, Python 3.12.3, PyTorch 2.16.0+cpu. Throughput and latency are from that shared machine and will differ elsewhere; this is one run, so no run-to-run variance is claimed.

Generation from the final-epoch model, chaining next-word predictions from `the` with `<unk>` masked out during decoding (greedy decoding loops, as expected from a bigram model):

```text
greedy:  the same thing . " the same thing . " the same thing . " the same thing . " the
sampled (temperature 0.8, top-k 10): the same thing . " < http://www.euci.com/pdf/trans_expn.pdf > ) ? ) . ” for you have been to discuss that you
```

To reproduce: `pip install -r requirements.txt && python benchmarks/run_benchmark.py`. The corpus is downloaded to `benchmarks/data/` (gitignored, not committed) from the UD English-EWT repository; the chart and `results.json` are regenerated from the run.

## License

MIT. See [LICENSE](LICENSE).
