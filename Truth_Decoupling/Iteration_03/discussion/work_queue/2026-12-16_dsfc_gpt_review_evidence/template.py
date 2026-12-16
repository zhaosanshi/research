"""Render prompts only (no model forward); reports counts, never text."""

import json
import os
import sys
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoTokenizer

I = Path.cwd() / "Iteration_01"
sys.path.insert(0, str(I / "code"))
from core.model_io import ModelBundle, register_extra_special_tokens
from core.qa_prompt_das import render_prompt

S = I / "results/sel_1203"


def rd(path):
    return json.loads(path.read_text())


def render(m):
    path = Path(os.environ["EVIDENCE_DIR"]) / (m + "_gen.json")
    doc = rd(path)
    ck = torch.load(
        rd(S / "directions.json")["models"][m]["E"][str(doc["e_layer"])]["path"],
        weights_only=False,
        map_location="cpu",
    )
    identity = ck["identity"]
    cfg = identity["model_config"]
    tok = AutoTokenizer.from_pretrained(
        identity["model_path"],
        local_files_only=True,
        trust_remote_code=cfg.get("trust_remote_code", True),
    )
    register_extra_special_tokens(tok, cfg)
    bundle = object.__new__(ModelBundle)
    bundle.cfg = cfg
    bundle.tokenizer = tok
    sizes = []
    thinking = []
    for rows in doc["cohorts"].values():
        for r in rows:
            q = r["question"]
            pr = render_prompt(
                bundle, identity["prompt_systems"]["x"], identity["user_template"], q
            )
            text = pr["prefix_text"]
            end = text.rfind(q) + len(q)
            assert end == text.index(pr["user_text"]) + len("Question: ") + len(q)
            offsets = tok(text, add_special_tokens=False, return_offsets_mapping=True)[
                "offset_mapping"
            ]
            sizes.append(sum(z > end for _, z in offsets))
            thinking.append("<think>" in text[end:] and "</think>" in text[end:])
    assert len(sizes) == 240
    return {"suffix": Counter(sizes), "think_markup": sum(thinking)}


if not __debug__:
    raise RuntimeError("Run without -O")
print(json.dumps({m: render(m) for m in sys.argv[1:]}, indent=2))
