# Contributing

Thanks for your interest in this character-aware neural language model.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Before opening a pull request

1. Run the test suite:

   ```bash
   python -m pytest tests/ -q
   ```

2. For changes to training or data handling, also run the toy example from the README (two short train/valid files, one epoch) and confirm training and validation perplexity print without errors.
3. Keep changes focused: one fix or feature per pull request, with a short description of what changed and how you verified it.
4. If you change reported numbers, regenerate them with `python benchmarks/run_benchmark.py` and update `benchmarks/results.json` and the README table together. Note the caveat in the README: this model predicts the next word from the single previous word, so its perplexity is not comparable to full-context language models.

## Reporting issues

Include the command you ran, the full error output, your Python and PyTorch versions, and a minimal input file that reproduces the problem if data handling is involved.
