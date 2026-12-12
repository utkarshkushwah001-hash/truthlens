"""CPU adaptations of Fast-DetectGPT analytic discrepancy and Binoculars."""
import os
from functools import lru_cache
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(os.environ["TRUTHLENS_TEXT_ASSETS"]).resolve()


@lru_cache(maxsize=1)
def models():
    paths = [ROOT / "SmolLM2-135M", ROOT / "SmolLM2-135M-Instruct"]
    tokenizers = [AutoTokenizer.from_pretrained(p, local_files_only=True) for p in paths]
    if tokenizers[0].get_vocab() != tokenizers[1].get_vocab():
        raise ValueError("The observer and performer need matching vocabularies.")
    pair = [AutoModelForCausalLM.from_pretrained(p, local_files_only=True,
            dtype=torch.float32).eval() for p in paths]
    return tokenizers[0], *pair


@torch.inference_mode()
def research_scores(text):
    tokenizer, observer, performer = models()
    tokens = tokenizer.encode(text, add_special_tokens=False)
    likelihood = expectation = variance = 0.0
    # Reuse the boundary token so every target is predicted once.
    for start in range(0, len(tokens)-1, 256):
        chunk = torch.tensor([tokens[start:start+257]])
        context = chunk[:, :-1]
        targets = chunk[:, 1:]
        p = observer(context, use_cache=False).logits[0].softmax(-1)
        log_q = performer(context, use_cache=False).logits[0].log_softmax(-1)
        actual = log_q.gather(-1, targets.T).flatten()
        mean = (p * log_q).sum(-1)
        likelihood += actual.double().sum().item()
        expectation += mean.double().sum().item()
        variance += (p * (log_q - mean[:, None]).square()).double().sum().item()
    if variance <= 0 or expectation >= 0:
        raise ValueError("Insufficient variation for research scores.")
    return {"discrepancy": round((likelihood-expectation)/variance**0.5, 3),
            "binoculars": round(likelihood/expectation, 3)}
