"""Console entry points for data, training, diagnostics and evaluation."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path


def write_json(path: str | Path, payload: dict) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def labeled_checkpoint(value: str) -> tuple[str, str]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("expected LABEL=CHECKPOINT")
    label, path = value.split("=", 1)
    if not label or not path:
        raise argparse.ArgumentTypeError("expected LABEL=CHECKPOINT")
    return label, path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="npc-tinygpt")
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo-data", help="write deterministic fictional NPC JSONL files")
    demo.add_argument("--out-dir", default="data/npc_demo")

    train = sub.add_parser("train", help="run controlled continuation from a JSON config")
    train.add_argument("--config", required=True)
    train.add_argument("--smoke", action="store_true", help="force two steps and write no artifacts")

    evaluate = sub.add_parser("evaluate-npc", help="generate and validate one NPC JSONL dataset")
    evaluate.add_argument("--checkpoint", required=True)
    evaluate.add_argument("--data", required=True)
    evaluate.add_argument("--output", required=True)
    evaluate.add_argument("--max-new", type=int, default=176)
    evaluate.add_argument("--device", default="cuda")
    evaluate.add_argument("--region-label", help="optional human label; regions are always derived from data")

    diagnose = sub.add_parser("diagnose", help="measure expected first-token rank and probability")
    diagnose.add_argument("--checkpoint", action="append", type=labeled_checkpoint, required=True)
    diagnose.add_argument("--data", required=True)
    diagnose.add_argument("--output", required=True)
    diagnose.add_argument("--device", default="cuda")

    general = sub.add_parser("evaluate-general", help="compare two checkpoints on corrected full validation NLL")
    general.add_argument("--baseline", required=True)
    general.add_argument("--candidate", required=True)
    general.add_argument("--output", required=True)
    general.add_argument("--cache-dir", default="data")
    general.add_argument("--corpus-mode", choices=["unified", "legacy"], default="legacy")
    general.add_argument("--seq", type=int, default=256)
    general.add_argument("--eval-batch", type=int, default=32)
    general.add_argument("--bootstrap", type=int, default=1000)
    general.add_argument("--device", default="cuda")

    language = sub.add_parser("language", help="sample natural-language prompts and run technical checks")
    language.add_argument("--checkpoint", action="append", type=labeled_checkpoint, required=True)
    language.add_argument("--output-prefix", required=True)
    language.add_argument("--cache-dir", default="data")
    language.add_argument("--corpus-mode", choices=["unified", "legacy"], default="legacy")
    language.add_argument("--device", default="cuda")
    language.add_argument("--max-new", type=int, default=220)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "demo-data":
        from .data import write_demo_dataset

        print(json.dumps(write_demo_dataset(args.out_dir), ensure_ascii=False), flush=True)
        return
    if args.command == "train":
        from .training import TrainConfig, train_npc

        values = json.loads(Path(args.config).read_text(encoding="utf-8"))
        if args.smoke:
            values["smoke"] = True
        train_npc(TrainConfig.from_dict(values))
        return
    if args.command == "evaluate-npc":
        from .data import read_jsonl
        from .evaluation import evaluate_npc_dataset
        from .training import load_model_from_checkpoint

        model, blob = load_model_from_checkpoint(args.checkpoint, 256, args.device)
        output = evaluate_npc_dataset(
            model, read_jsonl(args.data), blob["chars"], args.device, args.max_new, args.region_label
        )
        output["checkpoint"] = args.checkpoint
        write_json(args.output, output)
        print("NPC_EVAL_SUMMARY " + json.dumps(output["summary"], ensure_ascii=False), flush=True)
        return
    if args.command == "diagnose":
        import torch

        from .data import read_jsonl
        from .diagnostics import first_token_metrics
        from .training import load_model_from_checkpoint

        tasks = read_jsonl(args.data)
        results = {}
        for label, path in args.checkpoint:
            model, blob = load_model_from_checkpoint(path, 256, args.device)
            results[label] = {"checkpoint": path, **first_token_metrics(model, tasks, blob["chars"], args.device)}
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        write_json(args.output, {"test_samples": len(tasks), "models": results})
        print("DIAGNOSE_DONE " + json.dumps(results), flush=True)
        return
    if args.command == "evaluate-general":
        import torch

        from .corpus import load_corpus, load_legacy_corpus, make_ids
        from .evaluation import evaluate_corrected, paired_bootstrap
        from .training import load_model_from_checkpoint, set_deterministic

        set_deterministic(2030)
        baseline_model, baseline_blob = load_model_from_checkpoint(args.baseline, args.seq, args.device)
        chars = baseline_blob["chars"]
        del baseline_model
        stoi = {char: index for index, char in enumerate(chars)}
        if args.corpus_mode == "legacy":
            corpus, corpus_sha256 = load_legacy_corpus(args.cache_dir)
        else:
            corpus, corpus_sha256 = load_corpus(args.cache_dir)
        ids = make_ids(corpus, stoi)
        n_val = max(1, len(ids) // 40)
        val_ids = ids[-n_val:]
        results = {}
        for label, path in (("baseline", args.baseline), ("candidate", args.candidate)):
            model, blob = load_model_from_checkpoint(path, args.seq, args.device)
            if blob["chars"] != chars:
                raise ValueError(f"Character vocabulary differs: {path}")
            corrected = evaluate_corrected(model, val_ids, args.seq, args.device, args.eval_batch)
            results[label] = {"checkpoint": path, "total_steps": int(blob.get("total_steps", 0)), "corrected": corrected}
            print(f"GENERAL_MODEL {label} corrected_ppl={corrected['ppl']:.9f} tokens={corrected['token_count']}", flush=True)
            del model, blob
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        comparison = paired_bootstrap(results["baseline"]["corrected"], results["candidate"]["corrected"], args.bootstrap)
        write_json(args.output, {
            "corpus_mode": args.corpus_mode,
            "corpus_sha256": corpus_sha256,
            "validation_ids": len(val_ids),
            "seq": args.seq,
            "models": results,
            "paired_bootstrap": comparison,
        })
        print("GENERAL_COMPARE " + json.dumps(comparison), flush=True)
        return
    if args.command == "language":
        from .language import run_language_test

        run_language_test(
            args.checkpoint, args.output_prefix, args.cache_dir, args.corpus_mode, args.device, args.max_new
        )
        return
    raise RuntimeError("unreachable")


if __name__ == "__main__":
    main()
