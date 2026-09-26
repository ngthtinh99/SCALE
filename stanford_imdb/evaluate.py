#!/usr/bin/env python3
"""Evaluate RQ3's long IMDb reviews with full-context and first-window classifiers."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import fmean
from typing import Any

from rapidfuzz.distance import Levenshtein


ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_RESULTS = ROOT / "outputs" / "results.csv"
DEFAULT_CONFIG = PROJECT_ROOT / "config.json"
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "evaluation"
OUTPUT_COLUMNS = ("gen_text", "gen_text_2")
LENGTH_BINS = ("513-1024", "1025-2048", ">2048")
INVALID_GENERATIONS = frozenset(("", "-1", "-1.0"))
DOCUMENT_BATCH_SIZE = 16
RECORD_FIELDS = (
    "row_id", "doc_id", "dataset_label", "source_split", "source_relative_path",
    "output_column", "length_bin", "original_bert_tokens", "generated_bert_tokens",
    "original_ceval_tokens", "generated_ceval_tokens", "original_classifier_windows",
    "generated_classifier_windows", "valid_generation", "source_label", "source_correct",
    "head512_source_label", "target_label", "generated_label", "head512_generated_label",
    "original_target_probability", "head512_original_target_probability",
    "generated_target_probability", "head512_generated_target_probability",
    "flip", "full_context_flip", "head512_flip", "head512_target_success",
    "long_only_success", "delta_probability", "head512_delta_probability",
    "exact_token_edit_distance", "normalized_token_edit_distance",
    "aligned_token_retention_ratio", "generated_to_original_length_ratio",
    "edit_position_percentile", "edit_entirely_after_512", "tail_edit_fraction",
    "windows_touched", "window_touch_ratio",
)
SUCCESS_FIELDS = (
    "flip", "full_context_flip", "head512_flip", "head512_target_success",
    "long_only_success",
)


def length_bin(token_count: int) -> str:
    if token_count <= 512:
        raise ValueError("RQ3 requires every source review to exceed 512 tokens")
    if token_count <= 1024:
        return "513-1024"
    if token_count <= 2048:
        return "1025-2048"
    return ">2048"


def classifier_window_spans(
    token_count: int, max_length: int, window_step: int
) -> tuple[tuple[int, int], ...]:
    """Return iFlip's source slices, including the BERT special tokens."""
    if token_count <= max_length:
        return ((0, token_count),)
    spans: list[tuple[int, int]] = []
    start = 0
    while True:
        end = min(start + max_length, token_count)
        spans.append((start, end))
        if end == token_count:
            return tuple(spans)
        start += window_step


def changed_bert_geometry(
    original_ids: Sequence[int],
    generated_ids: Sequence[int],
    windows: Sequence[tuple[int, int]],
    first_payload_length: int,
) -> tuple[float | None, int, int, float]:
    """Return mean edit position, touched windows, tail-only, and tail share."""

    edits = Levenshtein.editops(original_ids, generated_ids)
    if not edits:
        return None, 0, 0, 0.0

    original_length = len(original_ids)
    positions = [
        (edit.src_pos + (0 if edit.tag == "insert" else 0.5)) / max(original_length, 1)
        for edit in edits
    ]
    # An insertion at the end touches the last source token's window.
    anchors = [
        min(max(edit.src_pos, 0), max(original_length - 1, 0))
        if edit.tag == "insert" else edit.src_pos
        for edit in edits
    ]
    touched = sum(any(start <= anchor < end for anchor in anchors) for start, end in windows)

    tail_edits = sum(edit.src_pos >= first_payload_length for edit in edits)
    return (
        100.0 * sum(positions) / len(positions),
        touched,
        int(tail_edits == len(edits)),
        tail_edits / len(edits),
    )


class TextMetrics:
    """Cache tokenizations within one evaluator batch."""

    def __init__(self, tokenizer: Any, distance: Any, max_length: int, window_step: int):
        self.tokenizer = tokenizer
        self.distance = distance
        self.special_tokens = int(tokenizer.num_special_tokens_to_add(pair=False))
        self.max_length = max_length
        self.payload_length = max_length - self.special_tokens
        self.window_step = window_step
        if self.payload_length <= 0 or not 0 < window_step < max_length:
            raise ValueError("invalid classifier window geometry")
        self._ids: dict[str, tuple[int, ...]] = {}

    def ids(self, text: str) -> tuple[int, ...]:
        if text not in self._ids:
            self._ids[text] = tuple(
                self.tokenizer.encode(text, add_special_tokens=False, truncation=False)
            )
        return self._ids[text]

    def bert_length(self, text: str) -> int:
        return len(self.ids(text)) + self.special_tokens

    def windows(self, text: str) -> tuple[tuple[int, int], ...]:
        payload_tokens = len(self.ids(text))
        spans = classifier_window_spans(
            payload_tokens + self.special_tokens, self.max_length, self.window_step
        )
        # Map source slices to payload positions by excluding BERT's leading
        # [CLS] and trailing [SEP], before iFlip decodes and re-encodes them.
        return tuple(
            (max(0, start - 1), min(payload_tokens, end - 1))
            for start, end in spans
        )

    def edit_metrics(self, original: str, generated: str) -> dict[str, Any]:
        original_tokens = self.distance.tokens(original)
        generated_tokens = self.distance.tokens(generated)
        token_edits = Levenshtein.editops(original_tokens, generated_tokens)
        exact_distance = len(token_edits)
        original_count = len(original_tokens)
        generated_count = len(generated_tokens)
        removed = sum(edit.tag in {"delete", "replace"} for edit in token_edits)
        original_windows = self.windows(original)
        position, touched, tail_only, tail_fraction = changed_bert_geometry(
            self.ids(original),
            self.ids(generated),
            original_windows,
            self.payload_length,
        )
        return {
            "exact_token_edit_distance": exact_distance,
            "normalized_token_edit_distance": exact_distance
            / max(original_count, generated_count, 1),
            "aligned_token_retention_ratio": (
                (original_count - removed) / original_count
                if original_count
                else float(generated_count == 0)
            ),
            "generated_to_original_length_ratio": (
                generated_count / original_count if original_count else None
            ),
            "edit_position_percentile": position,
            "edit_entirely_after_512": tail_only,
            "tail_edit_fraction": tail_fraction,
            "original_classifier_windows": len(original_windows),
            "generated_classifier_windows": len(self.windows(generated)),
            "windows_touched": touched,
            "window_touch_ratio": touched / len(original_windows),
            "original_ceval_tokens": original_count,
            "generated_ceval_tokens": generated_count,
        }

    def clear(self) -> None:
        self._ids.clear()
        self.distance.clear_cache()


def read_csv(path: Path) -> tuple[list[dict[str, str]], tuple[str, ...]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")
        rows = [
            {str(key): value or "" for key, value in row.items() if key is not None}
            for row in reader
        ]
    if not rows:
        raise ValueError(f"CSV has no data rows: {path}")
    return rows, tuple(reader.fieldnames)


def load_inputs(
    results_path: Path, manifest_path: Path
) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
    results, result_columns = read_csv(results_path)
    required_results = {"orig_text", *OUTPUT_COLUMNS}
    if missing := required_results.difference(result_columns):
        raise ValueError(f"results CSV is missing columns: {sorted(missing)}")

    manifest, manifest_columns = read_csv(manifest_path)
    required_manifest = {"doc_id", "orig_text", "dataset_label", "length_bin"}
    if missing := required_manifest.difference(manifest_columns):
        raise ValueError(f"manifest CSV is missing columns: {sorted(missing)}")
    if len(manifest) != len(results):
        raise ValueError("manifest and results have different row counts")

    metadata: list[dict[str, Any]] = []
    for index, (source, result) in enumerate(zip(manifest, results)):
        if int(source["doc_id"]) != index:
            raise ValueError("manifest doc_id must be contiguous and ordered")
        if source["orig_text"] != result["orig_text"]:
            raise ValueError(f"orig_text mismatch at doc_id={index}")
        label = int(source["dataset_label"])
        if label not in (0, 1):
            raise ValueError(f"invalid dataset_label at doc_id={index}")
        if source["length_bin"] not in LENGTH_BINS:
            raise ValueError(f"invalid length_bin at doc_id={index}")
        metadata.append(
            {
                "doc_id": index,
                "dataset_label": label,
                "length_bin": source["length_bin"],
                "source_split": source.get("source_split", ""),
                "source_relative_path": source.get("source_relative_path", ""),
            }
        )
    return results, metadata


def mean(records: Sequence[Mapping[str, Any]], key: str) -> float | None:
    values = [float(row[key]) for row in records if row.get(key) is not None]
    return fmean(values) if values else None


def predicted_label(probabilities: Sequence[float]) -> int:
    return int(float(probabilities[1]) > float(probabilities[0]))


def aggregate(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    valid = sum(bool(row["valid_generation"]) for row in records)
    flipped = [row for row in records if row["full_context_flip"]]
    head_flipped = sum(bool(row["head512_flip"]) for row in records)
    head_success = sum(bool(row["head512_target_success"]) for row in records)
    long_only = sum(bool(row["long_only_success"]) for row in records)
    count = len(records)

    def rate(n: int) -> float | None:
        return n / count if count else None

    return {
        "documents": len({int(row["row_id"]) for row in records}),
        "candidates": count,
        "valid_candidates": valid,
        "coverage": rate(valid),
        "source_accuracy_if_dataset_labels_supplied": mean(records, "source_correct"),
        "flipped_candidates": len(flipped),
        "flip_rate": rate(len(flipped)),
        "full_context_flip_rate": rate(len(flipped)),
        "full_context_flip_rate_among_valid": len(flipped) / valid if valid else None,
        "head512_flipped_candidates": head_flipped,
        "head512_flip_rate": rate(head_flipped),
        "head512_target_successes": head_success,
        "head512_target_success_rate": rate(head_success),
        "long_only_successes": long_only,
        "long_only_success_rate": rate(long_only),
        **{
            f"{key}_mean": mean(records, key)
            for key in (
                "delta_probability", "head512_delta_probability",
                "exact_token_edit_distance", "normalized_token_edit_distance",
                "aligned_token_retention_ratio", "generated_to_original_length_ratio",
                "edit_position_percentile", "tail_edit_fraction", "original_bert_tokens",
                "original_classifier_windows", "generated_classifier_windows",
                "windows_touched", "window_touch_ratio",
            )
        },
        "exact_token_edit_distance_flipped_mean": mean(
            flipped, "exact_token_edit_distance"
        ),
        "normalized_token_edit_distance_flipped_mean": mean(
            flipped, "normalized_token_edit_distance"
        ),
        "edit_entirely_after_512_rate": mean(records, "edit_entirely_after_512"),
    }


def predict_head(backend: Any, texts: Sequence[str]) -> list[Sequence[float]]:
    if not texts:
        return []
    import torch
    import torch.nn.functional as functional

    rows: list[Sequence[float]] = []
    with torch.inference_mode():
        for start in range(0, len(texts), backend.window_batch_size):
            batch = list(texts[start : start + backend.window_batch_size])
            encoded = backend.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=backend.max_length,
                return_tensors="pt",
            ).to(backend.device)
            rows.extend(
                functional.softmax(backend.model(**encoded).logits, dim=-1)
                .detach()
                .cpu()
                .numpy()
            )
    return rows


def evaluate(
    results_csv: Path,
    manifest_csv: Path,
    config_path: Path,
    output_dir: Path,
) -> tuple[Path, Path]:
    from scale import ClassifierBackend, TokenDistance, load_config

    results_path = results_csv.expanduser().resolve()
    manifest_path = manifest_csv.expanduser().resolve()
    config_path = config_path.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    rows, metadata = load_inputs(results_path, manifest_path)
    config = load_config(config_path, experiment="stanford_imdb")
    classifier = config.classifier
    if classifier.max_length != 512:
        raise ValueError("RQ3 head-window ablation requires max_length=512")

    backend = ClassifierBackend(
        model_name=classifier.model_name,
        model_revision=classifier.model_revision,
        max_length=classifier.max_length,
        window_batch_size=classifier.window_batch_size,
        long_context_window_step=classifier.long_context_window_step,
    )
    metrics = TextMetrics(
        backend.tokenizer,
        TokenDistance(),
        classifier.max_length,
        classifier.long_context_window_step,
    )

    started = time.perf_counter()
    records: list[dict[str, Any]] = []
    documents_by_bin = {name: 0 for name in LENGTH_BINS}
    for start in range(0, len(rows), DOCUMENT_BATCH_SIZE):
        batch = rows[start : start + DOCUMENT_BATCH_SIZE]
        batch_metadata = metadata[start : start + DOCUMENT_BATCH_SIZE]
        originals = [row["orig_text"] for row in batch]
        generated = [
            (local_index, column, row[column])
            for local_index, row in enumerate(batch)
            for column in OUTPUT_COLUMNS
        ]
        valid_indices = [
            index
            for index, (_, _, text) in enumerate(generated)
            if text.strip() not in INVALID_GENERATIONS
        ]
        valid_texts = [generated[index][2] for index in valid_indices]

        original_probabilities = backend.predict_many(originals)
        generated_probabilities = (
            backend.predict_many(valid_texts) if valid_texts else []
        )
        head_original_probabilities = predict_head(backend, originals)
        head_generated_probabilities = predict_head(backend, valid_texts)
        generated_probability = dict(zip(valid_indices, generated_probabilities))
        head_generated_probability = dict(
            zip(valid_indices, head_generated_probabilities)
        )

        original_lengths = [metrics.bert_length(text) for text in originals]
        for token_count, source in zip(original_lengths, batch_metadata):
            computed_bin = length_bin(token_count)
            if computed_bin != source["length_bin"]:
                raise ValueError(
                    f"manifest length_bin mismatch at doc_id={source['doc_id']}"
                )
            documents_by_bin[computed_bin] += 1

        for generated_index, (local_index, output_column, generated_text) in enumerate(
            generated
        ):
            row_id = start + local_index
            source = batch_metadata[local_index]
            original = originals[local_index]
            original_probs = original_probabilities[local_index]
            head_original_probs = head_original_probabilities[local_index]
            source_label = predicted_label(original_probs)
            target_label = 1 - source_label
            head_source_label = predicted_label(head_original_probs)
            original_windows = len(metrics.windows(original))
            record: dict[str, Any] = dict.fromkeys(RECORD_FIELDS)
            record.update(dict.fromkeys(SUCCESS_FIELDS, 0))
            record.update({
                "row_id": row_id,
                "doc_id": source["doc_id"],
                "dataset_label": source["dataset_label"],
                "source_split": source["source_split"],
                "source_relative_path": source["source_relative_path"],
                "output_column": output_column,
                "length_bin": source["length_bin"],
                "original_bert_tokens": original_lengths[local_index],
                "original_ceval_tokens": len(metrics.distance.tokens(original)),
                "original_classifier_windows": original_windows,
                "valid_generation": int(generated_index in generated_probability),
                "source_label": source_label,
                "source_correct": int(source_label == source["dataset_label"]),
                "head512_source_label": head_source_label,
                "target_label": target_label,
                "original_target_probability": float(original_probs[target_label]),
                "head512_original_target_probability": float(
                    head_original_probs[target_label]
                ),
            })
            if generated_index in generated_probability:
                generated_probs = generated_probability[generated_index]
                head_generated_probs = head_generated_probability[generated_index]
                generated_label = predicted_label(generated_probs)
                head_generated_label = predicted_label(head_generated_probs)
                full_flip = int(generated_label == target_label)
                head_success = int(head_generated_label == target_label)
                record.update(
                    {
                        "generated_bert_tokens": metrics.bert_length(generated_text),
                        "generated_label": generated_label,
                        "head512_generated_label": head_generated_label,
                        "generated_target_probability": float(
                            generated_probs[target_label]
                        ),
                        "head512_generated_target_probability": float(
                            head_generated_probs[target_label]
                        ),
                        "flip": full_flip,
                        "full_context_flip": full_flip,
                        "head512_flip": int(
                            head_source_label != target_label and head_success
                        ),
                        "head512_target_success": head_success,
                        "long_only_success": int(full_flip and not head_success),
                        "delta_probability": float(
                            generated_probs[target_label] - original_probs[target_label]
                        ),
                        "head512_delta_probability": float(
                            head_generated_probs[target_label]
                            - head_original_probs[target_label]
                        ),
                        **metrics.edit_metrics(original, generated_text),
                    }
                )
            records.append(record)

        completed = min(start + len(batch), len(rows))
        print(f"[SCALE Long Eval] {completed}/{len(rows)} documents", flush=True)
        metrics.clear()

    primary_column = OUTPUT_COLUMNS[0]
    by_output = {
        column: [row for row in records if row["output_column"] == column]
        for column in OUTPUT_COLUMNS
    }
    primary = by_output[primary_column]
    by_output_and_length_bin = {
        column: {
            name: aggregate([row for row in output_rows if row["length_bin"] == name])
            for name in LENGTH_BINS
        }
        for column, output_rows in by_output.items()
    }
    summary = {
        "schema_version": "scale-long-eval-v3",
        "results_csv": str(results_path),
        "config": str(config_path),
        "manifest_csv": str(manifest_path),
        "output_columns": list(OUTPUT_COLUMNS),
        "primary_output_column": primary_column,
        "documents": len(rows),
        "candidates": len(records),
        "primary_candidates": len(primary),
        "documents_by_length_bin": documents_by_bin,
        "target_policy": "opposite full-context original prediction",
        "classifier": {
            "model_name": classifier.model_name,
            "requested_model_revision": classifier.model_revision,
            "resolved_model_revision": getattr(
                backend.model.config, "_commit_hash", None
            ),
            "max_length": classifier.max_length,
            "head512_payload_tokens": metrics.payload_length,
            "long_context_window_step": classifier.long_context_window_step,
            "window_batch_size": classifier.window_batch_size,
            "aggregation": "majority vote; lowest class id breaks an exact tie",
        },
        "evaluation_runtime_seconds": time.perf_counter() - started,
        "metric_definitions": {
            "full_context_flip": "generated full-context label reaches the fixed target",
            "head512_target_success": "generated first window reaches the fixed target",
            "long_only_success": "full-context flip without first-window target success",
            "normalized_token_edit_distance": (
                "CEval token edit distance divided by the longer text"
            ),
            "tail_edit_fraction": (
                "share of BERT edit operations after the first payload window"
            ),
            "windows_touched": (
                "original iFlip source slices, before decode/re-encode, "
                "intersecting a BERT-token edit"
            ),
        },
        "perplexity": None,
        "overall": aggregate(primary),
        "by_length_bin": by_output_and_length_bin[primary_column],
        "all_outputs_combined": aggregate(records),
        "by_output_column": {
            column: aggregate(output_rows) for column, output_rows in by_output.items()
        },
        "by_output_and_length_bin": by_output_and_length_bin,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "long_eval_summary.json"
    records_path = output_dir / "long_eval_records.csv"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    with records_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RECORD_FIELDS)
        writer.writeheader()
        writer.writerows(records)

    print_report(summary)
    print(f"Summary: {summary_path}")
    print(f"Records: {records_path}")
    return summary_path, records_path


def format_metric(value: Any) -> str:
    return "n/a" if value is None else f"{float(value):.4f}"


def print_report(summary: Mapping[str, Any]) -> None:
    print("\nRQ3 long-context evaluation (primary output)")
    print(
        "length_bin       n   coverage  full_flip   head_flip  long_only  "
        "norm_edit  tail_edit"
    )
    for name in LENGTH_BINS:
        row = summary["by_length_bin"][name]
        print(
            f"{name:<11} {row['documents']:>5}  "
            f"{format_metric(row['coverage']):>9}  "
            f"{format_metric(row['full_context_flip_rate']):>9}  "
            f"{format_metric(row['head512_flip_rate']):>9}  "
            f"{format_metric(row['long_only_success_rate']):>9}  "
            f"{format_metric(row['normalized_token_edit_distance_mean']):>9}  "
            f"{format_metric(row['tail_edit_fraction_mean']):>9}"
        )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--manifest-csv", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    evaluate(args.csv, args.manifest_csv, args.config, args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
