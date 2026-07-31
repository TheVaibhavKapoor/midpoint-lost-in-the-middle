"""Synthetic key-value retrieval in the style of Liu et al. (TACL 2024), sized for GPT-2's 1,024-token window.

A context lists K lines "key: value" (keys are common English words that are single GPT-2 tokens, values are 3-digit numbers that GPT-2
tokenises as one token). The prompt ends by repeating one key, and the model must produce its value.
To measure position effects the same K pairs are kept in the same relative order and only the gold
pair is moved to slot 0, 1, ..., K-1 (Liu et al.'s design), so the slots differ only in where the answer is.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

HEADER = "Below is a list of codes. Each line gives a word and its code.\n\n"
WORDS = (Path(__file__).with_name("words.txt")).read_text().split()   # built by scripts/make_wordlist.py


def single_token_numbers(tok) -> list[int]:
    """3-digit numbers whose ' NNN' form is exactly one GPT-2 token."""
    return [x for x in range(100, 1000) if len(tok.encode(f" {x}").ids) == 1]


def make_example(rng: np.random.Generator, tok, K: int):
    """Return (keys, values, gold index into keys) for one base example."""
    words, nums = WORDS, single_token_numbers(tok)
    keys = list(rng.choice(words, size=K, replace=False))
    values = [int(v) for v in rng.choice(nums, size=K, replace=False)]
    return keys, values, int(rng.integers(K))


def prompt(keys, values, gold: int, slot: int, query_first: bool = False) -> tuple[str, str]:
    """Text with the gold pair moved to `slot`; returns (prompt, answer) where answer is ' NNN'."""
    order = [i for i in range(len(keys)) if i != gold]
    order.insert(slot, gold)
    lines = "".join(f"{keys[i]}: {values[i]}\n" for i in order)
    q = keys[gold]
    head = HEADER + (f"We will ask for the code of {q}.\n\n" if query_first else "")
    return f"{head}{lines}\nThe code for {q} is listed above.\n{q}:", f" {values[gold]}"
