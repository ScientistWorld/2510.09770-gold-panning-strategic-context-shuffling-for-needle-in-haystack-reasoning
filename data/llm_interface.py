"""Shared local-LLM prompting utilities for MDQA citation experiments."""

from __future__ import annotations

import re
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def build_prompt(question: str, documents: tuple[str, ...]) -> str:
    docs = "\n".join(f"[DOC_{idx:03d}] {doc}" for idx, doc in enumerate(documents))
    return (
        "You are solving one-hop evidence retrieval. "
        "Exactly one document directly answers or supports the question; all other documents are distractors. "
        "Select the single document whose facts best establish the answer. "
        "Do not cite multiple documents and do not explain. "
        "Return JSON only in this exact schema: {\"cited_ids\": [\"DOC_000\"]}.\n\n"
        f"Question: {question}\n\nDocuments:\n{docs}\n\nJSON:"
    )


def parse_citations(text: str, n_documents: int) -> list[int]:
    citations: list[int] = []
    for match in re.findall(r"DOC[_ -]?(\d{1,4})|\b(\d{1,4})\b", text):
        raw = match[0] or match[1]
        value = int(raw)
        if 0 <= value < n_documents and value not in citations:
            citations.append(value)
    return citations


class LocalLLM:
    def __init__(self, model_path: Path, max_new_tokens: int, max_citations: int = 1) -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=dtype, local_files_only=True)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()
        self.max_new_tokens = max_new_tokens
        self.max_citations = max_citations
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    @torch.inference_mode()
    def cite(self, question: str, documents: tuple[str, ...]) -> tuple[list[int], str]:
        prompt = build_prompt(question, documents)
        messages = [{"role": "user", "content": prompt}]
        if hasattr(self.tokenizer, "apply_chat_template") and self.tokenizer.chat_template:
            text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            text = prompt
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=30000).to(self.device)
        output_ids = self.model.generate(
            **inputs,
            do_sample=False,
            max_new_tokens=self.max_new_tokens,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        generated = output_ids[0, inputs["input_ids"].shape[1] :]
        decoded = self.tokenizer.decode(generated, skip_special_tokens=True)
        return parse_citations(decoded, len(documents))[: self.max_citations], decoded
