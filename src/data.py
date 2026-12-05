from __future__ import annotations

import os
from collections import Counter
from typing import List, Tuple


def tokenize_text(text: str) -> List[str]:
    """Basic tokenization for corpus preprocessing."""
    return text.lower().replace("\n", " ").split()


def iter_sentences(path: str) -> List[List[str]]:
    """Read a text corpus and split into sentences."""
    sentences: List[List[str]] = []
    if not os.path.exists(path):
        return sentences

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            tokens = tokenize_text(line)
            if tokens:
                sentences.append(tokens)
    return sentences


def build_word_vocab(sentences: List[List[str]], min_freq: int = 1, unk_token: str = "<unk>") -> Tuple[dict, dict]:
    wc = Counter(tok for sent in sentences for tok in sent)

    filtered = sorted(token for token, count in wc.items() if count >= min_freq and token != unk_token)
    word_to_idx = {token: idx + 1 for idx, token in enumerate(filtered)}
    word_to_idx[unk_token] = 0
    idx_to_word = {idx: token for token, idx in word_to_idx.items()}
    return word_to_idx, idx_to_word


def build_char_vocab(sentences: List[List[str]], unk_token: str = "<unk>") -> Tuple[dict, dict]:
    chars = set()
    for sent in sentences:
        for token in sent:
            chars.update(token)
    chars = sorted(chars)
    char_to_idx = {ch: idx + 1 for idx, ch in enumerate(chars)}
    char_to_idx[unk_token] = 0
    idx_to_char = {idx: ch for ch, idx in char_to_idx.items()}
    return char_to_idx, idx_to_char


def prepare_corpus(
    path: str,
    max_chars: int = 20,
    min_word_freq: int = 1,
    *,
    word_to_idx: dict | None = None,
    char_to_idx: dict | None = None,
) -> Tuple[dict, dict, dict, dict, List[List[int]], List[int]]:
    """Encode adjacent word pairs, reusing supplied training vocabularies."""
    if max_chars < 1:
        raise ValueError("max_chars must be positive")
    sentences = iter_sentences(path)
    if not sentences:
        raise FileNotFoundError(f"No corpus data found at {path}")

    if word_to_idx is None:
        word_to_idx, idx_to_word = build_word_vocab(sentences, min_freq=min_word_freq)
    else:
        idx_to_word = {idx: word for word, idx in word_to_idx.items()}
    if char_to_idx is None:
        char_to_idx, idx_to_char = build_char_vocab(sentences)
    else:
        idx_to_char = {idx: char for char, idx in char_to_idx.items()}

    unknown_word = word_to_idx["<unk>"]
    unknown_char = char_to_idx["<unk>"]
    char_matrix: List[List[int]] = []
    labels: List[int] = []
    for sentence in sentences:
        for word, next_word in zip(sentence, sentence[1:]):
            chars = [char_to_idx.get(ch, unknown_char) for ch in word[:max_chars]]
            chars.extend([0] * (max_chars - len(chars)))
            char_matrix.append(chars)
            labels.append(word_to_idx.get(next_word, unknown_word))

    return word_to_idx, idx_to_word, char_to_idx, idx_to_char, char_matrix, labels


def load_ud_ewt(path: str, max_chars: int = 20, min_word_freq: int = 1):
    """Helper wrapper for UD EWT or any text corpus with one sentence per line."""
    return prepare_corpus(path, max_chars=max_chars, min_word_freq=min_word_freq)
