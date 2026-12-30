"""Reproducible natural-language sampling with explicitly technical-only checks."""

from __future__ import annotations

import json
import re
import string
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from .corpus import load_corpus, load_legacy_corpus
from .training import load_model_from_checkpoint

ORIGINAL_PROMPTS = [
    "Once upon a time",
    "The little girl opened the door and",
    "The old man looked at the sea and said,",
    "In the middle of the forest, there was",
    "The children ran into the garden to",
    "When the sun rose, the travellers",
]
NEW_PROMPTS = [
    "The lighthouse keeper climbed the stairs because",
    "Before the letter arrived, Maria had already",
    "If the bridge is closed tomorrow, we will",
    "The scientist opened the notebook and discovered",
    "After years abroad, Daniel returned to",
    "Please tell me where the nearest",
]
PROMPTS = ORIGINAL_PROMPTS + NEW_PROMPTS
ALLOWED = set(string.ascii_letters + string.digits + string.whitespace + ".,!?;:'\"()-[]{}“”‘’—–…/")
SENTENCE_END = re.compile(r"[.!?][\"'”’)\]]*(?=\s|$)")


def metrics(text: str) -> dict[str, Any]:
    words = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", text)
    lower = [word.lower() for word in words]
    grams = [tuple(lower[index:index + 4]) for index in range(max(0, len(lower) - 3))]
    unique_ratio = len(set(grams)) / len(grams) if grams else 0.0
    english_ratio = sum(char in ALLOWED for char in text) / max(1, len(text))
    controls = [ord(char) for char in text if ord(char) < 32 and char not in "\n\t\r"]
    return {
        "nonempty": bool(text.strip()),
        "word_count": len(words),
        "english_char_ratio": english_ratio,
        "unique_word_4gram_ratio": unique_ratio,
        "control_chars": controls,
        "basic_technical_pass": bool(text.strip()) and len(words) >= 15 and english_ratio >= 0.95 and unique_ratio >= 0.25 and not controls,
    }


def complete_sentence_prefix(text: str) -> str:
    matches = list(SENTENCE_END.finditer(text))
    if not matches:
        return ""
    return text[:matches[-1].end()].rstrip()


def run_language_test(
    checkpoints: Sequence[tuple[str, str]],
    output_prefix: str | Path,
    cache_dir: str | Path,
    corpus_mode: str,
    device: str,
    max_new: int = 220,
) -> dict[str, Any]:
    output_prefix = Path(output_prefix)
    json_path = output_prefix.with_suffix(".json")
    text_path = output_prefix.with_suffix(".txt")
    for path in (json_path, text_path):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite language-test output: {path}")
    if corpus_mode == "legacy":
        corpus, corpus_sha256 = load_legacy_corpus(cache_dir)
    else:
        corpus, corpus_sha256 = load_corpus(cache_dir)
    prompt_counts = {prompt: corpus.count(prompt) for prompt in PROMPTS}
    del corpus
    results = []
    for label, path in checkpoints:
        model, blob = load_model_from_checkpoint(path, 256, device)
        chars = blob["chars"]
        stoi = {char: index for index, char in enumerate(chars)}
        model.eval()
        for prompt_index, prompt in enumerate(PROMPTS):
            missing = sorted(set(prompt) - set(stoi))
            if missing:
                raise RuntimeError(f"Out-of-vocabulary prompt characters: {missing}")
            seed_value = 9100 + prompt_index
            torch.manual_seed(seed_value)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed_value)
            seed = torch.tensor([[stoi[char] for char in prompt]], dtype=torch.long, device=device)
            with torch.no_grad():
                output = model.generate(seed, max_new, temperature=0.8, top_k=40)
            text = "".join(chars[int(index)] for index in output[0])
            continuation = text[len(prompt):]
            trimmed = complete_sentence_prefix(continuation)
            sentence_ends = list(SENTENCE_END.finditer(continuation))
            results.append({
                "model": label,
                "checkpoint": path,
                "total_steps": blob.get("total_steps"),
                "prompt_index": prompt_index,
                "prompt_group": "original" if prompt_index < len(ORIGINAL_PROMPTS) else "new",
                "prompt_exact_corpus_occurrences": prompt_counts[prompt],
                "seed": seed_value,
                "temperature": 0.8,
                "top_k": 40,
                "new_chars": max_new,
                "prompt": prompt,
                "continuation": continuation,
                "full_text": text,
                "sentence_trimmed_continuation": trimmed,
                "sentence_trimmed_full_text": prompt + trimmed,
                "complete_sentence_count": len(sentence_ends),
                "raw_ended_at_sentence_boundary": bool(sentence_ends) and not continuation[sentence_ends[-1].end():].strip(),
                "trailing_truncated_chars": len(continuation) - len(trimmed),
                "metrics_raw": metrics(continuation),
                "metrics_sentence_trimmed": metrics(trimmed),
            })
            print(f"LANGUAGE_SAMPLE model={label} prompt={prompt_index} metrics={json.dumps(results[-1]['metrics_raw'])}", flush=True)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    summaries = []
    for label, _ in checkpoints:
        subset = [item for item in results if item["model"] == label]
        summaries.append({
            "model": label,
            "samples": len(subset),
            "raw_basic_technical_pass": sum(item["metrics_raw"]["basic_technical_pass"] for item in subset),
            "sentence_trimmed_basic_technical_pass": sum(item["metrics_sentence_trimmed"]["basic_technical_pass"] for item in subset),
        })
    output = {
        "device": device,
        "corpus_sha256": corpus_sha256,
        "checkpoints": list(checkpoints),
        "prompt_exact_corpus_occurrences": prompt_counts,
        "summaries": summaries,
        "interpretation": "Technical checks do not establish grammar, factual coherence or semantic quality; inspect raw samples.",
        "results": results,
    }
    with json_path.open("x", encoding="utf-8") as handle:
        json.dump(output, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    with text_path.open("x", encoding="utf-8") as handle:
        for item in results:
            handle.write(f"=== {item['model']} | prompt {item['prompt_index']} | {item['prompt_group']} | seed {item['seed']} ===\n")
            handle.write("PROMPT:\n" + item["prompt"] + "\n\nRAW FULL TEXT:\n" + item["full_text"] + "\n\n")
            handle.write("COMPLETE-SENTENCE VERSION:\n" + item["sentence_trimmed_full_text"] + "\n\n")
    print("LANGUAGE_DONE " + json.dumps(summaries), flush=True)
    return output
