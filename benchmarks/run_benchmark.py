"""Small, reproducible CPU benchmark for the character-aware LM.

Downloads the UD English-EWT train/dev CoNLL-U files (not committed to this
repo), trains the model in ``src/model.py`` on an evenly spaced subset of the
training sentences, and reports next-word loss/perplexity on the full dev
split, throughput, parameter count, and greedy/sampled generation.

Important: this model predicts the next word from the characters of the
single previous word only (a bigram-style task), so its perplexity is not
comparable to full-context language-model perplexities.

Usage:
    python benchmarks/run_benchmark.py

Writes ``benchmarks/results.json`` and ``docs/benchmark-results.svg``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import statistics
import sys
import time
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from torch.utils.data import DataLoader, TensorDataset  # noqa: E402

from src.data import prepare_corpus  # noqa: E402
from src.model import CharacterAwareLM, perplexity  # noqa: E402

EWT_BASE = "https://raw.githubusercontent.com/UniversalDependencies/UD_English-EWT/master"
EWT_FILES = {"train": "en_ewt-ud-train.conllu", "dev": "en_ewt-ud-dev.conllu"}


def parse_conllu(text: str) -> list[list[str]]:
    """Extract token forms (FORM column), one list per sentence."""
    sentences: list[list[str]] = []
    current: list[str] = []
    for line in text.splitlines():
        if not line.strip():
            if current:
                sentences.append(current)
                current = []
            continue
        if line.startswith("#"):
            continue
        fields = line.split("\t")
        if len(fields) < 2 or "-" in fields[0] or "." in fields[0]:
            continue  # multiword-token ranges / empty nodes
        current.append(fields[1])
    if current:
        sentences.append(current)
    return sentences


def evenly_spaced(items: list, count: int) -> list:
    """Deterministically pick ``count`` items spread across ``items``."""
    if count >= len(items):
        return list(items)
    step = len(items) / count
    return [items[int(i * step)] for i in range(count)]


def fetch_ewt(data_dir: Path) -> dict[str, list[list[str]]]:
    data_dir.mkdir(parents=True, exist_ok=True)
    splits = {}
    for split, filename in EWT_FILES.items():
        path = data_dir / filename
        if not path.exists():
            url = f"{EWT_BASE}/{filename}"
            print(f"Downloading {url}")
            urllib.request.urlretrieve(url, path)
        splits[split] = parse_conllu(path.read_text(encoding="utf-8"))
    return splits


def write_plain(sentences: list[list[str]], path: Path) -> None:
    path.write_text(
        "\n".join(" ".join(tokens) for tokens in sentences) + "\n", encoding="utf-8"
    )


def unigram_baseline(train_labels: list[int], valid_labels: list[int], vocab_size: int):
    """Add-1 smoothed unigram next-word loss/perplexity on validation labels."""
    counts = Counter(train_labels)
    total = len(train_labels) + vocab_size
    loss = -sum(
        math.log((counts.get(label, 0) + 1) / total) for label in valid_labels
    ) / len(valid_labels)
    return loss, perplexity(loss)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    total_loss, total = 0.0, 0
    for chars, labels in loader:
        logits = model(chars.to(device))
        total_loss += criterion(logits, labels.to(device)).item()
        total += labels.size(0)
    avg = total_loss / total
    return avg, perplexity(avg)


def encode_word(word: str, char_to_idx: dict, max_chars: int) -> torch.Tensor:
    unk = char_to_idx["<unk>"]
    ids = [char_to_idx.get(ch, unk) for ch in word[:max_chars]]
    ids += [0] * (max_chars - len(ids))
    return torch.tensor([ids], dtype=torch.long)


@torch.no_grad()
def generate(model, seed_word, char_to_idx, idx_to_word, max_chars, steps,
             temperature=0.0, top_k=10, generator=None, unk_word_id=None):
    """Chain next-word predictions; ``<unk>`` is masked out when decoding
    because it is a shared class for rare words, not a real word."""
    model.eval()
    words = [seed_word]
    current = seed_word
    for _ in range(steps):
        logits = model(encode_word(current, char_to_idx, max_chars))[0].clone()
        if unk_word_id is not None:
            logits[unk_word_id] = float("-inf")
        if temperature <= 0:
            nxt = int(torch.argmax(logits))
        else:
            scaled = logits / temperature
            top_values, top_idx = torch.topk(scaled, k=min(top_k, scaled.numel()))
            probs = torch.softmax(top_values, dim=-1)
            choice = int(torch.multinomial(probs, 1, generator=generator))
            nxt = int(top_idx[choice])
        current = idx_to_word[nxt]
        words.append(current)
    return " ".join(words)


def cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def render_svg(history: list[dict], baseline_ppl: float, path: Path) -> None:
    """Light, neutral line chart of validation perplexity per epoch."""
    width, height = 720, 420
    left, right, top, bottom = 70, 24, 48, 56
    plot_w, plot_h = width - left - right, height - top - bottom
    values = [row["valid_ppl"] for row in history] + [baseline_ppl]
    y_max = max(values) * 1.08
    y_min = 0.0
    epochs = [row["epoch"] for row in history]
    x_min, x_max = min(epochs), max(epochs)

    def x(epoch):
        if x_max == x_min:
            return left + plot_w / 2
        return left + (epoch - x_min) / (x_max - x_min) * plot_w

    def y(value):
        return top + (1 - (value - y_min) / (y_max - y_min)) * plot_h

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="system-ui, sans-serif">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="{left}" y="28" font-size="16" font-weight="600" fill="#111827">'
        "Validation next-word perplexity by epoch</text>",
        f'<text x="{left}" y="46" font-size="11" fill="#6b7280">'
        "UD English-EWT dev split, bigram task (previous word only)</text>",
    ]
    for i in range(5):
        tick = y_min + (y_max - y_min) * i / 4
        ty = y(tick)
        parts.append(
            f'<line x1="{left}" y1="{ty:.1f}" x2="{left + plot_w}" y2="{ty:.1f}" '
            'stroke="#e5e7eb" stroke-width="1"/>'
            f'<text x="{left - 8}" y="{ty + 4:.1f}" font-size="11" fill="#6b7280" '
            f'text-anchor="end">{tick:.0f}</text>'
        )
    for epoch in epochs:
        parts.append(
            f'<text x="{x(epoch):.1f}" y="{top + plot_h + 20}" font-size="11" '
            f'fill="#6b7280" text-anchor="middle">{epoch}</text>'
        )
    parts.append(
        f'<text x="{left + plot_w / 2:.0f}" y="{height - 12}" font-size="12" '
        'fill="#374151" text-anchor="middle">Epoch</text>'
    )
    by = y(baseline_ppl)
    parts.append(
        f'<line x1="{left}" y1="{by:.1f}" x2="{left + plot_w}" y2="{by:.1f}" '
        'stroke="#9ca3af" stroke-width="1.5" stroke-dasharray="5 4"/>'
        f'<text x="{left + plot_w}" y="{by - 6:.1f}" font-size="11" fill="#6b7280" '
        f'text-anchor="end">unigram baseline {baseline_ppl:.1f}</text>'
    )
    points = " ".join(f"{x(r['epoch']):.1f},{y(r['valid_ppl']):.1f}" for r in history)
    parts.append(
        f'<polyline points="{points}" fill="none" stroke="#0f766e" stroke-width="2.5"/>'
    )
    for row in history:
        parts.append(
            f'<circle cx="{x(row["epoch"]):.1f}" cy="{y(row["valid_ppl"]):.1f}" r="3.5" '
            'fill="#0f766e"/>'
        )
    last = history[-1]
    parts.append(
        f'<text x="{x(last["epoch"]):.1f}" y="{y(last["valid_ppl"]) - 10:.1f}" '
        f'font-size="12" font-weight="600" fill="#0f766e" text-anchor="end">'
        f'{last["valid_ppl"]:.1f}</text>'
    )
    parts.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "benchmarks" / "data")
    parser.add_argument("--max-train-sentences", type=int, default=4000)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=3e-3)
    parser.add_argument("--char-embed-dim", type=int, default=16)
    parser.add_argument("--conv-channels", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--max-chars", type=int, default=20)
    parser.add_argument("--min-word-freq", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cpu")

    splits = fetch_ewt(args.data_dir)
    train_sentences = evenly_spaced(splits["train"], args.max_train_sentences)
    valid_sentences = splits["dev"]
    train_path = args.data_dir / "ewt_train_subset.txt"
    valid_path = args.data_dir / "ewt_dev.txt"
    write_plain(train_sentences, train_path)
    write_plain(valid_sentences, valid_path)

    word_to_idx, idx_to_word, char_to_idx, _, train_chars, train_labels = prepare_corpus(
        str(train_path), max_chars=args.max_chars, min_word_freq=args.min_word_freq
    )
    _, _, _, _, valid_chars, valid_labels = prepare_corpus(
        str(valid_path), max_chars=args.max_chars,
        word_to_idx=word_to_idx, char_to_idx=char_to_idx,
    )
    unk_targets = sum(1 for label in valid_labels if label == word_to_idx["<unk>"])

    train_ds = TensorDataset(
        torch.tensor(train_chars, dtype=torch.long),
        torch.tensor(train_labels, dtype=torch.long),
    )
    valid_ds = TensorDataset(
        torch.tensor(valid_chars, dtype=torch.long),
        torch.tensor(valid_labels, dtype=torch.long),
    )
    valid_loader = DataLoader(valid_ds, batch_size=args.batch_size, shuffle=False)

    model = CharacterAwareLM(
        char_vocab_size=len(char_to_idx),
        char_embed_dim=args.char_embed_dim,
        conv_channels=args.conv_channels,
        hidden_dim=args.hidden_dim,
        vocab_size=len(word_to_idx),
        max_chars=args.max_chars,
    ).to(device)
    params = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    uni_loss, uni_ppl = unigram_baseline(train_labels, valid_labels, len(word_to_idx))
    print(f"train sentences {len(train_sentences)} pairs {len(train_labels)} | "
          f"dev sentences {len(valid_sentences)} pairs {len(valid_labels)} | "
          f"word vocab {len(word_to_idx)} char vocab {len(char_to_idx)} | params {params:,}")
    print(f"baselines: uniform ppl {len(word_to_idx):.1f} | unigram ppl {uni_ppl:.2f}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    criterion = nn.CrossEntropyLoss()
    history = []
    train_start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        generator = torch.Generator().manual_seed(args.seed + epoch)
        train_loader = DataLoader(
            train_ds, batch_size=args.batch_size, shuffle=True, generator=generator
        )
        model.train()
        epoch_start = time.perf_counter()
        total_loss, total = 0.0, 0
        for chars, labels in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(chars), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * labels.size(0)
            total += labels.size(0)
        epoch_seconds = time.perf_counter() - epoch_start
        train_loss = total_loss / total
        valid_loss, valid_ppl = evaluate(model, valid_loader, device)
        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "train_ppl": round(perplexity(train_loss), 2),
            "valid_loss": round(valid_loss, 4),
            "valid_ppl": round(valid_ppl, 2),
            "epoch_seconds": round(epoch_seconds, 2),
            "train_pairs_per_second": round(total / epoch_seconds, 1),
        }
        history.append(row)
        print(f"epoch {epoch}/{args.epochs} train_ppl {row['train_ppl']:.2f} "
              f"valid_ppl {valid_ppl:.2f} ({epoch_seconds:.1f}s, "
              f"{row['train_pairs_per_second']:.0f} pairs/s)")
    train_seconds = time.perf_counter() - train_start

    eval_start = time.perf_counter()
    final_loss, final_ppl = evaluate(model, valid_loader, device)
    eval_seconds = time.perf_counter() - eval_start

    sample = encode_word("the", char_to_idx, args.max_chars)
    with torch.no_grad():
        for _ in range(20):
            model(sample)
        latencies = []
        for _ in range(200):
            start = time.perf_counter()
            model(sample)
            latencies.append((time.perf_counter() - start) * 1000)

    greedy = generate(model, "the", char_to_idx, idx_to_word, args.max_chars, steps=20,
                      unk_word_id=word_to_idx["<unk>"])
    sampled = generate(
        model, "the", char_to_idx, idx_to_word, args.max_chars, steps=20,
        temperature=0.8, top_k=10,
        generator=torch.Generator().manual_seed(args.seed),
        unk_word_id=word_to_idx["<unk>"],
    )
    best = min(history, key=lambda row: row["valid_ppl"])

    results = {
        "date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "task": "next-word prediction from the characters of the single previous "
                "word (bigram-style); perplexity is not comparable to "
                "full-context LM perplexity",
        "corpus": {
            "name": "UD English-EWT",
            "source": EWT_BASE,
            "train_sentences_available": len(splits["train"]),
            "train_sentences_used": len(train_sentences),
            "train_selection": "evenly spaced across the train file",
            "valid_split": "full dev split",
            "valid_sentences": len(valid_sentences),
            "train_pairs": len(train_labels),
            "valid_pairs": len(valid_labels),
            "valid_unk_targets": unk_targets,
            "valid_unk_target_rate": round(unk_targets / len(valid_labels), 4),
            "word_vocab_size": len(word_to_idx),
            "char_vocab_size": len(char_to_idx),
            "min_word_freq": args.min_word_freq,
        },
        "config": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "optimizer": "AdamW",
            "char_embed_dim": args.char_embed_dim,
            "conv_channels": args.conv_channels,
            "hidden_dim": args.hidden_dim,
            "max_chars": args.max_chars,
            "seed": args.seed,
            "runs": 1,
        },
        "hardware": {
            "device": "cpu",
            "cpu_model": cpu_model(),
            "logical_cpus": os.cpu_count(),
            "torch_threads": torch.get_num_threads(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "platform": platform.platform(),
        },
        "parameters": {"total": params, "trainable": trainable},
        "baselines_valid": {
            "uniform_ppl": float(len(word_to_idx)),
            "unigram_add1_loss": round(uni_loss, 4),
            "unigram_add1_ppl": round(uni_ppl, 2),
        },
        "history": history,
        "final_valid_loss": round(final_loss, 4),
        "final_valid_ppl": round(final_ppl, 2),
        "best_epoch": best["epoch"],
        "best_valid_ppl": best["valid_ppl"],
        "timing": {
            "train_seconds_total": round(train_seconds, 2),
            "train_pairs_per_second_mean": round(
                statistics.mean(r["train_pairs_per_second"] for r in history), 1
            ),
            "eval_seconds_full_dev": round(eval_seconds, 3),
            "eval_pairs_per_second": round(len(valid_labels) / eval_seconds, 1),
            "batch1_latency_ms_median": round(statistics.median(latencies), 3),
            "batch1_latency_ms_p95": round(
                sorted(latencies)[int(0.95 * len(latencies)) - 1], 3
            ),
        },
        "generation_from_the": {
            "note": "<unk> masked out during decoding; final-epoch model",
            "greedy_20_steps": greedy,
            "sampled_t0.8_top10_20_steps": sampled,
        },
    }

    results_path = REPO_ROOT / "benchmarks" / "results.json"
    results_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    chart_path = REPO_ROOT / "docs" / "benchmark-results.svg"
    render_svg(history, uni_ppl, chart_path)
    print(f"\nfinal valid ppl {final_ppl:.2f} (best epoch {best['epoch']}: "
          f"{best['valid_ppl']:.2f}) | eval {results['timing']['eval_pairs_per_second']:.0f} pairs/s "
          f"| batch-1 median {results['timing']['batch1_latency_ms_median']:.2f} ms")
    print(f"greedy:  {greedy}")
    print(f"sampled: {sampled}")
    print(f"wrote {results_path.relative_to(REPO_ROOT)} and {chart_path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
