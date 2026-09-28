#!/usr/bin/env python3
"""Compare SCALE and released baselines on the same long IMDb reviews.

Use iFlip's 512/256 majority vote, MiniLM similarity and GPT-2 perplexity,
plus full-document token edit distance to audit the prefix-based metrics.
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import math
import sys
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any, Sequence


ROOT = Path(__file__).resolve().parent
EXPERIMENT_NAME = "long_imdb"
CONFIG_SECTIONS = ("classifier", "generation", "post_processing")
PAIRED_BOOTSTRAP_REPLICATES = 10_000
EXPECTED_CLASSIFIER = "textattack/bert-base-uncased-imdb"
EXPECTED_CLASSIFIER_REVISION = "c70b9f391af2067f7eff69a03940218bba9b8d39"
CLASSIFIER_BATCH_SIZE = 32
EMBEDDING_BATCH_SIZE = 64
WINDOW_SIZE = 512
WINDOW_STEP = 256
INVALID_TEXTS = frozenset(("", "-1", "-1.0", "nan", "none", "null"))

BASELINE_COLUMNS = (
    ("iFlip-NL (Llama-3.3-70B)", "iflip_nl"),
    ("FIZLE (Llama-3.3-70B)", "fizle_llama"),
    ("Causal What-Ifs (Llama-3.3-70B)", "causal_what_ifs_llama"),
)


@dataclass(frozen=True)
class SourceRow:
    doc_id: int
    iflip_row: int
    orig_text: str
    dataset_label: int
    bert_tokens: int
    baseline_outputs: dict[str, str]


def valid_text(value: str) -> bool:
    return value.strip().lower() not in INVALID_TEXTS


def read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return payload


def load_experiment_config(path: Path) -> dict[str, Any]:
    root = read_json(path)
    profiles = root.get("experiments")
    profile = profiles.get(EXPERIMENT_NAME) if isinstance(profiles, dict) else None
    if not isinstance(profile, dict):
        raise ValueError(f"config has no experiments.{EXPERIMENT_NAME} profile")
    resolved: dict[str, Any] = {}
    for name in CONFIG_SECTIONS:
        common = root.get(name)
        override = profile.get(name, {})
        if not isinstance(common, dict) or not isinstance(override, dict):
            raise ValueError(f"config section {name!r} must be an object")
        resolved[name] = {**common, **override}
    return resolved


def read_csv(path: Path, required: set[str], description: str) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{description} is missing columns: {sorted(missing)}")
        return list(reader)


def load_source(path: Path) -> tuple[SourceRow, ...]:
    required = {
        "doc_id",
        "iflip_row",
        "orig_text",
        "dataset_label",
        "bert_tokens",
        *(column for _, column in BASELINE_COLUMNS),
    }
    rows = []
    for raw in read_csv(path, required, "source CSV"):
        doc_id = int(raw["doc_id"])
        if doc_id != len(rows):
            raise ValueError("source doc_id must be contiguous and ordered from 0")
        original = raw["orig_text"]
        if not valid_text(original):
            raise ValueError(f"empty original at doc_id={doc_id}")
        bert_tokens = int(raw["bert_tokens"])
        if bert_tokens <= 512:
            raise ValueError(f"doc_id={doc_id} is not long under the pinned tokenizer")
        label = int(raw["dataset_label"])
        if label not in (0, 1):
            raise ValueError(f"invalid IMDb label at doc_id={doc_id}")
        baselines = {column: raw[column] for _, column in BASELINE_COLUMNS}
        for column, text in baselines.items():
            if not valid_text(text):
                raise ValueError(f"invalid {column} output at doc_id={doc_id}")
        rows.append(SourceRow(
            doc_id, int(raw["iflip_row"]), original, label, bert_tokens, baselines
        ))
    if len({row.iflip_row for row in rows}) != len(rows):
        raise ValueError("iflip_row values must be unique")
    return tuple(rows)


def load_scale_results(path: Path, source: Sequence[SourceRow]) -> list[str]:
    rows = read_csv(path, {"orig_text", "gen_text"}, "SCALE results")
    if len(rows) != len(source):
        raise ValueError(
            f"SCALE results have {len(rows)} rows; expected {len(source)}"
        )
    outputs = []
    for expected, result in zip(source, rows):
        if result["orig_text"] != expected.orig_text:
            raise ValueError(f"SCALE/source row mismatch at doc_id={expected.doc_id}")
        generated = result["gen_text"]
        if not valid_text(generated):
            raise ValueError(f"invalid SCALE output at doc_id={expected.doc_id}")
        outputs.append(generated)
    return outputs


def validate_rq2_protocol(settings: dict[str, Any]) -> None:
    """Enforce the model and window settings shared by RQ2 search and evaluation."""

    classifier = settings.get("classifier")
    if not isinstance(classifier, dict):
        raise ValueError("config requires a classifier object")
    expected = {
        "model_name": EXPECTED_CLASSIFIER,
        "model_revision": EXPECTED_CLASSIFIER_REVISION,
        "max_length": WINDOW_SIZE,
        "long_context_window_step": WINDOW_STEP,
    }
    mismatches = {
        key: (classifier.get(key), value)
        for key, value in expected.items()
        if classifier.get(key) != value
    }
    if mismatches:
        raise ValueError(
            "RQ2 requires search/evaluator parity for 512-token, 256-step "
            f"majority voting; mismatched config values: {mismatches}"
        )


def choose_device(torch: Any) -> str:
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


class IFlipMajorityClassifier:
    """Batched implementation of iFlip's 512/256 majority-vote evaluator."""

    def __init__(self, *, model_name: str, revision: str, device: str) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, revision=revision, use_fast=True
        )
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name, revision=revision,
        ).to(device)
        self.model.eval()
        if not self.tokenizer.is_fast or int(self.model.config.num_labels) != 2:
            raise RuntimeError("RQ2 evaluation requires a fast tokenizer and two labels")
        resolved = getattr(self.model.config, "_commit_hash", None)
        if resolved != revision:
            raise RuntimeError(
                "resolved classifier revision differs from requested pin: "
                f"{resolved} != {revision}"
            )

    def _windows(self, text: str) -> list[str]:
        token_ids = self.tokenizer.encode(
            text, add_special_tokens=True, verbose=False,
        )
        if len(token_ids) <= WINDOW_SIZE:
            return [text]
        windows = []
        for start in range(0, len(token_ids), WINDOW_STEP):
            end = min(start + WINDOW_SIZE, len(token_ids))
            windows.append(
                self.tokenizer.decode(token_ids[start:end], skip_special_tokens=True)
            )
            if end == len(token_ids):
                break
        return windows

    def predict(self, texts: Sequence[str]) -> tuple[list[int], int]:
        flat_windows = []
        owners = []
        for owner, value in enumerate(texts):
            windows = self._windows(value)
            flat_windows.extend(windows)
            owners.extend([owner] * len(windows))

        flat_predictions = []
        for start in range(0, len(flat_windows), CLASSIFIER_BATCH_SIZE):
            batch = flat_windows[start : start + CLASSIFIER_BATCH_SIZE]
            encoded = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=WINDOW_SIZE,
                return_tensors="pt",
            ).to(self.device)
            with self.torch.inference_mode():
                logits = self.model(**encoded).logits
            flat_predictions.extend(
                int(value) for value in logits.argmax(dim=-1).detach().cpu().tolist()
            )

        votes = [[] for _ in texts]
        for owner, prediction in zip(owners, flat_predictions):
            votes[owner].append(prediction)
        predictions = []
        ties = 0
        for document_votes in votes:
            positive_votes = sum(document_votes)
            ties += int(positive_votes * 2 == len(document_votes))
            predictions.append(int(positive_votes * 2 > len(document_votes)))
        return predictions, ties


def semantic_similarities(
    originals: Sequence[str], candidates: Sequence[str], *, device: str,
) -> list[float]:
    import numpy as np
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=device)
    original_embeddings, candidate_embeddings = [
        model.encode(
            list(texts), batch_size=EMBEDDING_BATCH_SIZE,
            show_progress_bar=False, normalize_embeddings=True,
        )
        for texts in (originals, candidates)
    ]
    return [
        float(value)
        for value in np.sum(original_embeddings * candidate_embeddings, axis=1)
    ]


def full_document_token_edit_rates(
    originals: Sequence[str], candidates: Sequence[str], *, tokenizer: Any,
) -> list[float]:
    """Normalized BERT-token edit distance over complete documents; lower is better."""

    from rapidfuzz.distance import Levenshtein

    if len(originals) != len(candidates):
        raise ValueError("token edit-rate inputs must have the same length")

    @cache
    def token_ids(text: str) -> list[int]:
        return tokenizer(
            text, add_special_tokens=False, truncation=False, verbose=False,
        )["input_ids"]

    rates = []
    for original, candidate in zip(originals, candidates):
        original_ids = token_ids(original)
        candidate_ids = token_ids(candidate)
        denominator = max(len(original_ids), len(candidate_ids), 1)
        rates.append(float(Levenshtein.distance(original_ids, candidate_ids)) / denominator)
    return rates


def _import_huggingface_evaluate() -> Any:
    """Import the HF package despite this script also being named evaluate.py."""

    saved_path = list(sys.path)
    try:
        sys.path[:] = [
            entry for entry in sys.path if Path(entry or ".").resolve() != ROOT
        ]
        module = importlib.import_module("evaluate")
    finally:
        sys.path[:] = saved_path
    module_path = Path(getattr(module, "__file__", "")).resolve()
    if module_path == Path(__file__).resolve():
        raise RuntimeError("could not import the Hugging Face evaluate package")
    return module


def perplexities(texts: Sequence[str]) -> list[float]:
    """Match iFlip's GPT-2 metric, including its 1,024-character truncation."""

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    max_length = int(tokenizer.model_max_length)
    truncated = [text[:max_length] for text in texts]
    hf_evaluate = _import_huggingface_evaluate()
    metric = hf_evaluate.load("perplexity")
    result = metric.compute(predictions=truncated, model_id="gpt2")
    values = [float(value) for value in result["perplexities"]]
    if len(values) != len(texts):
        raise RuntimeError("perplexity evaluator returned the wrong row count")
    return values


def mean(values: Sequence[float | int]) -> float:
    if not values:
        raise ValueError("cannot average an empty sequence")
    return float(sum(values) / len(values))


def _exact_mcnemar_two_sided(scale_only: int, baseline_only: int) -> float:
    discordant = scale_only + baseline_only
    if discordant == 0:
        return 1.0
    tail = sum(
        math.comb(discordant, value)
        for value in range(min(scale_only, baseline_only) + 1)
    ) / (2**discordant)
    return min(1.0, 2.0 * tail)


def paired_inference(
    record_rows: Sequence[dict[str, Any]], *, seed: int,
) -> dict[str, Any]:
    """Paired uncertainty for SCALE minus each baseline on the shared rows."""

    import numpy as np

    by_method = {}
    for row in record_rows:
        by_method.setdefault(str(row["method"]), {})[int(row["doc_id"])] = row

    scale_rows = by_method["SCALE"]
    doc_ids = sorted(scale_rows)

    def metric_values(rows, metric):
        return np.asarray([rows[doc_id][metric] for doc_id in doc_ids], dtype=float)

    rng = np.random.default_rng(seed)
    samples = rng.integers(
        0, len(doc_ids), size=(PAIRED_BOOTSTRAP_REPLICATES, len(doc_ids)),
    )
    scale_flip = np.asarray(
        [int(scale_rows[doc_id]["flip"]) for doc_id in doc_ids], dtype=float
    )
    comparisons = []
    for method, _ in BASELINE_COLUMNS:
        baseline_rows = by_method[method]
        baseline_flip = np.asarray(
            [int(baseline_rows[doc_id]["flip"]) for doc_id in doc_ids], dtype=float
        )
        scale_only = int(np.sum((scale_flip == 1) & (baseline_flip == 0)))
        baseline_only = int(np.sum((scale_flip == 0) & (baseline_flip == 1)))

        comparison = {
            "baseline": method,
            "documents": len(doc_ids),
            "both_flip": int(np.sum((scale_flip == 1) & (baseline_flip == 1))),
            "scale_only_flips": scale_only,
            "baseline_only_flips": baseline_only,
            "both_fail": int(np.sum((scale_flip == 0) & (baseline_flip == 0))),
            "flip_rate_difference": mean((scale_flip - baseline_flip).tolist()),
            "mcnemar_p_raw": _exact_mcnemar_two_sided(scale_only, baseline_only),
        }
        for metric in (
            "semantic_similarity",
            "perplexity",
            "full_document_token_edit_rate",
        ):
            differences = metric_values(scale_rows, metric) - metric_values(baseline_rows, metric)
            bootstrap_means = differences[samples].mean(axis=1)
            low, high = np.quantile(bootstrap_means, (0.025, 0.975))
            comparison[f"{metric}_difference"] = {
                "estimate": float(differences.mean()),
                "ci_low": float(low),
                "ci_high": float(high),
            }
        comparisons.append(comparison)

    running_adjusted = 0.0
    ordered = sorted(comparisons, key=lambda row: row["mcnemar_p_raw"])
    for rank, comparison in enumerate(ordered):
        adjusted = (len(comparisons) - rank) * comparison["mcnemar_p_raw"]
        running_adjusted = max(running_adjusted, adjusted)
        comparison["mcnemar_p_holm"] = min(1.0, running_adjusted)

    return {
        "difference_orientation": "SCALE - baseline",
        "bootstrap": {
            "replicates": PAIRED_BOOTSTRAP_REPLICATES,
            "seed": seed,
            "interval": "paired percentile 95%",
        },
        "flip_test": {
            "test": "exact two-sided McNemar",
            "family": "three SCALE-versus-baseline comparisons",
            "multiplicity": "Holm",
        },
        "comparisons": comparisons,
    }


def write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def evaluate(
    *,
    source_path: Path,
    scale_results_path: Path,
    config_path: Path,
    output_dir: Path,
) -> Path:
    source = load_source(source_path)
    settings = load_experiment_config(config_path)
    validate_rq2_protocol(settings)
    scale_outputs = load_scale_results(scale_results_path, source)
    classifier_settings = settings["classifier"]

    import torch

    device = choose_device(torch)
    originals = [row.orig_text for row in source]
    methods = [("SCALE", scale_outputs)]
    for method, column in BASELINE_COLUMNS:
        methods.append((method, [row.baseline_outputs[column] for row in source]))

    classifier = IFlipMajorityClassifier(
        model_name=classifier_settings["model_name"],
        revision=classifier_settings["model_revision"],
        device=device,
    )
    original_predictions, source_ties = classifier.predict(originals)
    all_candidates = [text for _, outputs in methods for text in outputs]
    candidate_predictions, candidate_ties = classifier.predict(all_candidates)

    repeated_originals = originals * len(methods)
    similarities = semantic_similarities(
        repeated_originals, all_candidates, device=device,
    )
    token_edit_rates = full_document_token_edit_rates(
        repeated_originals, all_candidates, tokenizer=classifier.tokenizer,
    )
    metrics = {
        "semantic_similarity": similarities,
        "perplexity": perplexities(all_candidates),
        "full_document_token_edit_rate": token_edit_rates,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    record_rows = []
    comparison_rows = []
    method_summaries = {}
    for index, (method, outputs) in enumerate(methods):
        offset = index * len(source)
        end = offset + len(source)
        predictions = candidate_predictions[offset:end]
        method_metrics = {name: values[offset:end] for name, values in metrics.items()}
        flips = [
            int(original != candidate)
            for original, candidate in zip(original_predictions, predictions)
        ]
        summary = {
            "documents": len(source),
            "flip_rate": mean(flips),
            **{name: mean(values) for name, values in method_metrics.items()},
        }
        method_summaries[method] = summary
        comparison_rows.append({"method": method, **summary})
        for row, output, prediction, flipped, values in zip(
            source, outputs, predictions, flips, zip(*method_metrics.values()),
        ):
            record_rows.append({
                "doc_id": row.doc_id,
                "iflip_row": row.iflip_row,
                "method": method,
                "dataset_label": row.dataset_label,
                "bert_tokens": row.bert_tokens,
                "original_prediction": original_predictions[row.doc_id],
                "counterfactual_prediction": prediction,
                "flip": flipped,
                **dict(zip(method_metrics, values)),
                "counterfactual": output,
            })

    comparison_path = output_dir / "comparison.csv"
    records_path = output_dir / "records.csv"
    summary_path = output_dir / "summary.json"
    write_csv(comparison_path, tuple(comparison_rows[0]), comparison_rows)
    write_csv(records_path, tuple(record_rows[0]), record_rows)
    source_accuracy = mean([
        int(prediction == row.dataset_label)
        for prediction, row in zip(original_predictions, source)
    ])
    inference = paired_inference(record_rows, seed=int(settings["generation"]["seed"]))
    scale_summary = method_summaries["SCALE"]
    baseline_summaries = [method_summaries[method] for method, _ in methods[1:]]
    leader_check = {
        "scope": f"released row-aligned methods evaluated on Long-IMDb-{len(source)}",
        "criteria": (
            "descriptive point-estimate lead over every baseline in both LFR "
            "and iFlip-compatible prefix SS"
        ),
        "confirmatory_test": False,
        "best_baseline_flip_rate": max(
            summary["flip_rate"] for summary in baseline_summaries
        ),
        "best_baseline_semantic_similarity": max(
            summary["semantic_similarity"] for summary in baseline_summaries
        ),
    }
    leader_check["observed"] = bool(
        scale_summary["flip_rate"] > leader_check["best_baseline_flip_rate"]
        and scale_summary["semantic_similarity"]
        > leader_check["best_baseline_semantic_similarity"]
    )
    summary_payload = {
        "schema_version": "scale-long-imdb-comparison-v3",
        "source": {
            "path": str(source_path),
            "documents": len(source),
            "selection": (
                f"the {len(source)} reviews longer than 512 BERT input tokens among "
                "iFlip's released 500-row IMDb sample"
            ),
        },
        "scale_results": {
            "path": str(scale_results_path),
        },
        "protocol": {
            "classifier": classifier_settings["model_name"],
            "classifier_revision": classifier_settings["model_revision"],
            "tokenizer_use_fast": True,
            "window_size": WINDOW_SIZE,
            "stride": WINDOW_STEP,
            "aggregation": "majority vote; lowest class id breaks an exact tie",
            "semantic_similarity": "sentence-transformers/all-MiniLM-L6-v2 cosine similarity",
            "full_document_token_edit_rate": (
                "normalized Levenshtein distance over complete BERT token-id "
                "sequences; lower is better"
            ),
            "perplexity": (
                "Hugging Face evaluate perplexity with GPT-2 after "
                "iFlip-compatible 1,024-character truncation"
            ),
            "device": device,
        },
        "diagnostics": {
            "source_classifier_accuracy": source_accuracy,
            "source_majority_vote_ties": source_ties,
            "counterfactual_majority_vote_ties": candidate_ties,
        },
        "methods": method_summaries,
        "descriptive_leader_check": leader_check,
        "paired_inference": inference,
    }
    summary_path.write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(f"\nShared {len(source)}-review long-IMDb comparison")
    print("method                                      n      LFR       SS        PPL   FullEdit")
    for row in comparison_rows:
        print(
            f'{row["method"]:<43} {row["documents"]:>3}  '
            f'{row["flip_rate"]:>7.3f}  '
            f'{row["semantic_similarity"]:>7.3f}  '
            f'{row["perplexity"]:>9.2f}  '
            f'{row["full_document_token_edit_rate"]:>9.3f}'
        )
    leader_label = "YES" if leader_check["observed"] else "NO"
    print(f"\nPoint-estimate leader in LFR + compatibility SS: {leader_label}")
    print(f"\nComparison: {comparison_path}")
    print(f"Per-example records: {records_path}")
    print(f"Protocol summary: {summary_path}")
    return comparison_path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-csv", type=Path, default=ROOT / "data" / "imdb_long.csv")
    parser.add_argument("--scale-results", type=Path, default=ROOT / "outputs" / "results.csv")
    parser.add_argument("--config", type=Path, default=ROOT.parent / "config.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "evaluation")
    args = parser.parse_args(argv)
    args.source_csv = args.source_csv.expanduser().resolve()
    args.scale_results = args.scale_results.expanduser().resolve()
    args.config = args.config.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    evaluate(
        source_path=args.source_csv,
        scale_results_path=args.scale_results,
        config_path=args.config,
        output_dir=args.output_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
