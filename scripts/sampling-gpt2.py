#!/usr/bin/env python3
"""Save real GPT-2 small next-token logits for the sampling lab.

Run it in a scratch environment that is NOT part of the repo (the repo has no Python deps):

    uv venv --python 3.11 .venv
    uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu
    uv pip install --python .venv/bin/python transformers numpy
    .venv/bin/python scripts/sampling-gpt2.py

Output: public/data/sampling/gpt2-next-token.json

What it does
- Loads `gpt2` (GPT-2 small, 124M parameters) and runs each preset prompt as plain text.
- Takes the logits of the last position: the model's scores for the next token over all 50,257 tokens.
- Keeps the 50 highest logits (token id, decoded text, logit) and the log of the full softmax
  denominator (`logsumexp`, over all 50,257 logits), so the page can say how much probability
  the kept 50 tokens hold in the full distribution.
"""
from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

import torch
import transformers
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "public" / "data" / "sampling" / "gpt2-next-token.json"
TOP = 50

PROMPTS = [
    "The capital of France is",
    "Once upon a time",
    "def fibonacci(n):",
    "I love eating",
    "The meaning of life is",
    "Roses are red, violets are",
]


def main() -> None:
    torch.manual_seed(0)
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    model = GPT2LMHeadModel.from_pretrained("gpt2")
    model.eval()
    vocab = model.config.vocab_size

    prompts_out = []
    for text in PROMPTS:
        enc = tok(text, return_tensors="pt")
        with torch.no_grad():
            logits = model(**enc).logits[0, -1].double()  # [vocab]
        assert logits.shape[0] == vocab
        lse = torch.logsumexp(logits, dim=0).item()
        vals, idx = torch.topk(logits, TOP)
        top = []
        for v, i in zip(vals.tolist(), idx.tolist()):
            s = tok.decode([i])
            if "\ufffd" in s:  # partial UTF-8 byte token: show the raw BPE piece instead
                s = tok.convert_ids_to_tokens(i)
            top.append({"id": i, "token": s, "logit": round(v, 4)})
        mass = sum(torch.exp(torch.tensor(t["logit"] - lse)).item() for t in top)
        prompts_out.append({
            "text": text,
            "prompt_tokens": [tok.decode([i]) for i in enc["input_ids"][0].tolist()],
            "logsumexp": round(lse, 4),
            "top50_mass": round(mass, 4),
            "top": top,
        })
        print(f"{text!r}: top = {top[0]['token']!r} p={torch.exp(torch.tensor(top[0]['logit'] - lse)).item():.3f}, "
              f"top-50 mass {mass:.3f}", file=sys.stderr)

    data = {
        "meta": {
            "model": "GPT-2 small",
            "checkpoint": "gpt2",
            "vocab_size": vocab,
            "kept": TOP,
            "script": "scripts/sampling-gpt2.py",
            "generated": dt.date.today().isoformat(),
            "versions": {"torch": torch.__version__.split("+")[0], "transformers": transformers.__version__},
            "method": "Plain prompt, no <|endoftext|> prepended. Logits of the last position, float64 after the forward pass. "
                      "`logsumexp` is over the full vocabulary. `top50_mass` is the share of the full softmax held by the kept tokens.",
        },
        "prompts": prompts_out,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1024:.0f} KB)", file=sys.stderr)


if __name__ == "__main__":
    main()
