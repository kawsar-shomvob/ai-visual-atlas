#!/usr/bin/env python3
"""Save real GPT-2 small attention maps for the "Real GPT-2 heads" segment of the attention lab.

Run it in a scratch environment that is NOT part of the repo (the repo has no Python deps):

    uv venv --python 3.11 .venv
    uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu
    uv pip install --python .venv/bin/python transformers numpy
    .venv/bin/python scripts/attention-gpt2.py

Output: public/data/attention/gpt2-heads.json

What it does
- Loads `gpt2` (GPT-2 small, 124M parameters, 12 layers x 12 heads) with the eager attention
  implementation, so `output_attentions=True` returns the real post-softmax weights.
- Runs each preset prompt as plain text. No <|endoftext|> token is prepended.
- Keeps the causal (lower-triangle) part of every layer/head map, as integers in thousandths.
  Each row sums to exactly 1000 (largest-remainder rounding).
- Computes three per-head statistics from the same run, used by the page to point at notable heads:
    previous-token : mean weight a token puts on the token right before it
    first-token    : mean weight a token puts on the first token of the prompt
    induction      : on the repeated-phrase prompt, mean weight from a repeated token to the token
                     that followed its earlier copy
"""
from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "public" / "data" / "attention" / "gpt2-heads.json"

PROMPTS = [
    {"id": "animal", "label": "Animal and street", "text": "The animal did not cross the street because it was too tired"},
    {"id": "repeat", "label": "Repeated phrase", "text": "The cat sat on the mat. The cat sat on the"},
    {"id": "capitals", "label": "Capitals", "text": "The capital of France is Paris, and the capital of Italy is Rome"},
    {"id": "story", "label": "Story opening", "text": "Once upon a time, there was a little girl who lived in a village"},
]
INDUCTION_PROMPT = "repeat"


def to_thousandths(row: np.ndarray) -> list[int]:
    """Round a probability row to integers that sum to exactly 1000."""
    scaled = row.astype(np.float64) * 1000.0
    floor = np.floor(scaled).astype(np.int64)
    missing = int(1000 - floor.sum())
    order = np.argsort(-(scaled - floor), kind="stable")
    for k in range(missing):
        floor[order[k]] += 1
    assert floor.sum() == 1000 and (floor >= 0).all()
    return [int(v) for v in floor]


def main() -> None:
    torch.manual_seed(0)
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    model = GPT2LMHeadModel.from_pretrained("gpt2", attn_implementation="eager")
    model.eval()
    n_layers, n_heads = model.config.n_layer, model.config.n_head
    assert (n_layers, n_heads) == (12, 12), (n_layers, n_heads)

    prompts_out = []
    prev_sum = np.zeros((n_layers, n_heads))
    first_sum = np.zeros((n_layers, n_heads))
    prev_n = 0
    induction = np.zeros((n_layers, n_heads))
    induction_pairs: list[tuple[str, str]] = []

    for p in PROMPTS:
        enc = tok(p["text"], return_tensors="pt")
        ids = enc["input_ids"][0].tolist()
        tokens = [tok.decode([i]) for i in ids]
        n = len(ids)
        with torch.no_grad():
            out = model(**enc, output_attentions=True)
        # tuple of n_layers tensors, each [1, heads, n, n]
        att = torch.stack(out.attentions).squeeze(1).double().numpy()  # [L, H, n, n]
        assert att.shape == (n_layers, n_heads, n, n)
        # Causal check: nothing above the diagonal.
        assert np.abs(np.triu(att[0, 0], k=1)).max() < 1e-6

        flat_layers = []
        for layer in range(n_layers):
            flat_heads = []
            for head in range(n_heads):
                m = att[layer, head]
                flat: list[int] = []
                for i in range(n):
                    flat.extend(to_thousandths(m[i, : i + 1]))
                flat_heads.append(flat)
            flat_layers.append(flat_heads)

        # Per-head statistics from this prompt.
        for i in range(1, n):
            prev_sum += att[:, :, i, i - 1]
            first_sum += att[:, :, i, 0]
        prev_n += n - 1

        if p["id"] == INDUCTION_PROMPT:
            targets = []
            for i in range(n):
                js = [j for j in range(i) if ids[j] == ids[i]]
                if js and js[-1] + 1 <= i:
                    targets.append((i, js[-1] + 1))
            assert targets, "induction prompt has no repeated tokens"
            induction = np.mean([att[:, :, i, t] for i, t in targets], axis=0)
            induction_pairs = [(tokens[i], tokens[t]) for i, t in targets]

        prompts_out.append({
            "id": p["id"],
            "label": p["label"],
            "text": p["text"],
            "tokens": tokens,
            "token_ids": ids,
            "attn": flat_layers,
        })
        print(f"{p['id']}: {n} tokens", file=sys.stderr)

    prev_score = prev_sum / prev_n
    first_score = first_sum / prev_n

    def top(score: np.ndarray, k: int = 3) -> list[dict]:
        order = np.dstack(np.unravel_index(np.argsort(-score, axis=None), score.shape))[0][:k]
        return [{"layer": int(l), "head": int(h), "score": round(float(score[l, h]), 3)} for l, h in order]

    highlights = [
        {
            "kind": "previous-token",
            "label": "Previous token",
            "about": "Mean weight each token puts on the token right before it, over all four prompts.",
            "heads": top(prev_score),
        },
        {
            "kind": "first-token",
            "label": "First token",
            "about": "Mean weight each token puts on the first token of the prompt, over all four prompts.",
            "heads": top(first_score),
        },
        {
            "kind": "induction",
            "label": "Induction",
            "about": "On the repeated-phrase prompt: mean weight from a repeated token to the token that followed its earlier copy.",
            "prompt": INDUCTION_PROMPT,
            "pairs": [list(p) for p in induction_pairs],
            "heads": top(induction),
        },
    ]

    data = {
        "meta": {
            "model": "GPT-2 small",
            "checkpoint": "gpt2",
            "layers": n_layers,
            "heads": n_heads,
            "script": "scripts/attention-gpt2.py",
            "generated": dt.date.today().isoformat(),
            "versions": {"torch": torch.__version__.split("+")[0], "transformers": transformers.__version__},
            "method": "Eager attention with output_attentions=True on plain prompts. No <|endoftext|> prepended.",
            "encoding": "attn[layer][head] is the causal lower triangle, row by row (row i has i+1 values for keys 0..i), "
                        "in thousandths. Every row sums to 1000.",
        },
        "highlights": highlights,
        "prompts": prompts_out,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    size_kb = OUT.stat().st_size / 1024
    print(f"wrote {OUT.relative_to(ROOT)} ({size_kb:.0f} KB)", file=sys.stderr)
    for h in highlights:
        print(h["kind"], h["heads"], file=sys.stderr)
    assert size_kb < 400, "data file must stay under 400 KB"


if __name__ == "__main__":
    main()
