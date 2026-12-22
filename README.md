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

No benchmark perplexity is published for this repo yet. The training command above prints training and validation perplexity for the corpus and settings you run it with; a number is only meaningful alongside that corpus, split, and configuration, so none is quoted here until a run on UD English-EWT is recorded with those details.

## License

MIT. See [LICENSE](LICENSE).
