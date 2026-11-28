"""First-token checks for tool names, in context.

Action names must start with distinct tokens *after* the prefix the model
writes before a name ('{"action": "'). BPE tokenizers may merge the quote
with the following word, so names are tokenized in context, not alone.
"""
from __future__ import annotations

from .rules import FORCE_PREFIX as PREFIX


def first_tokens(tokenizer, names, prefix: str = PREFIX) -> dict[str, dict]:
    base = tokenizer.encode(prefix, add_special_tokens=False)
    out = {}
    for n in names:
        ids = tokenizer.encode(prefix + n, add_special_tokens=False)
        merged = ids[: len(base)] != base  # the quote merged with the name
        tail = ids[len(base):] if not merged else ids[len(base) - 1:]
        out[n] = {
            "first_id": tail[0],
            "first_token": tokenizer.decode([tail[0]]),
            "n_tokens": len(tail),
            "quote_merged": merged,
        }
    return out


def check_distinct(tokenizer, names, prefix: str = PREFIX) -> tuple[bool, dict]:
    info = first_tokens(tokenizer, names, prefix)
    ids = [v["first_id"] for v in info.values()]
    ok = len(set(ids)) == len(ids) and not any(v["quote_merged"] for v in info.values())
    return ok, info
