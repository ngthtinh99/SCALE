#!/usr/bin/env python3
"""Create RQ3's fixed, label-balanced sample of long Stanford IMDb reviews."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT.parent / "config.json"
DEFAULT_OUTPUT = ROOT / "data" / "stanford_imdb.csv"
LENGTH_BINS = ("513-1024", "1025-2048", ">2048")
SPLITS = ("train", "test")
LABELS = {"neg": 0, "pos": 1}
EXPECTED_FILES_PER_LABEL = 12_500
OUTPUT_COLUMNS = (
    "doc_id",
    "orig_text",
    "dataset_label",
    "source_split",
    "source_relative_path",
    "bert_tokens_with_specials",
    "length_bin",
)


@dataclass(frozen=True)
class ClassifierSpec:
    model_name: str
    revision: str
    max_length: int


@dataclass(frozen=True)
class Review:
    text: str
    label: int
    split: str
    relative_path: str
    bert_tokens: int
    length_bin: str


def length_bin(token_count: int) -> str | None:
    if token_count <= 512:
        return None
    if token_count <= 1024:
        return "513-1024"
    if token_count <= 2048:
        return "1025-2048"
    return ">2048"


def load_classifier_spec(config_path: Path | str) -> ClassifierSpec:
    path = Path(config_path).expanduser()
    classifier = json.loads(path.read_text(encoding="utf-8"))["classifier"]
    model_name = classifier["model_name"].strip()
    revision = classifier["model_revision"].strip()
    if not model_name or not revision:
        raise ValueError("classifier model_name and pinned revision are required")
    max_length = int(classifier["max_length"])
    if max_length != 512:
        raise ValueError("Stanford IMDb length bins require max_length=512")
    return ClassifierSpec(model_name, revision, max_length)


def load_tokenizer(spec: ClassifierSpec) -> Any:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        spec.model_name,
        revision=spec.revision,
        use_fast=True,
    )
    if not tokenizer.is_fast:
        raise RuntimeError("RQ3 preparation requires the pinned fast tokenizer")
    return tokenizer


def resolve_dataset_root(path: Path | str) -> Path:
    candidate = Path(path).expanduser().resolve()
    for root in (candidate, candidate / "aclImdb"):
        if all((root / split).is_dir() for split in SPLITS):
            return root
    raise ValueError(f"{candidate} is not an extracted aclImdb directory")


def validate_filename(path: Path, label_name: str) -> None:
    try:
        review_id, rating = map(int, path.stem.split("_"))
    except ValueError as exc:
        raise ValueError(f"unexpected aclImdb filename: {path.name}") from exc
    valid_ratings = range(1, 5) if label_name == "neg" else range(7, 11)
    if review_id < 0 or rating not in valid_ratings:
        raise ValueError(f"filename rating disagrees with {label_name}: {path.name}")


def token_count(tokenizer: Any, text: str) -> int:
    payload = tokenizer.encode(text, add_special_tokens=False, truncation=False)
    return len(payload) + int(tokenizer.num_special_tokens_to_add(pair=False))


def collect_long_reviews(dataset_root: Path, tokenizer: Any) -> list[Review]:
    reviews: list[Review] = []
    for split in SPLITS:
        for label_name, label in LABELS.items():
            label_dir = dataset_root / split / label_name
            paths = sorted(label_dir.glob("*.txt"), key=lambda item: item.name)
            if len(paths) != EXPECTED_FILES_PER_LABEL:
                raise ValueError(
                    f"expected {EXPECTED_FILES_PER_LABEL} official "
                    f"{split}/{label_name} reviews, found {len(paths)}"
                )
            for path in paths:
                validate_filename(path, label_name)
                text = path.read_bytes().decode("utf-8")
                if not text.strip():
                    raise ValueError(f"empty aclImdb review: {path}")
                tokens = token_count(tokenizer, text)
                bin_name = length_bin(tokens)
                if bin_name is None:
                    continue
                reviews.append(
                    Review(
                        text=text,
                        label=label,
                        split=split,
                        relative_path=path.relative_to(dataset_root).as_posix(),
                        bert_tokens=tokens,
                        length_bin=bin_name,
                    )
                )
    return reviews


def sample_rank(review: Review, seed: int) -> tuple[str, str]:
    identity = f"stanford-imdb:{review.relative_path}"
    digest = hashlib.sha256(f"{seed}\0{identity}".encode()).hexdigest()
    return digest, identity


def stratified_sample(
    reviews: Sequence[Review], sample_per_bin: int, seed: int
) -> list[Review]:
    if sample_per_bin <= 0:
        raise ValueError("sample_per_bin must be positive")

    def rank(review: Review) -> tuple[str, str]:
        return sample_rank(review, seed)

    selected: list[Review] = []
    for bin_name in LENGTH_BINS:
        stratum = sorted(
            (review for review in reviews if review.length_bin == bin_name), key=rank
        )
        if len(stratum) <= sample_per_bin:
            chosen = stratum
        else:
            quota = sample_per_bin // 2
            chosen = [
                review
                for label in (0, 1)
                for review in [item for item in stratum if item.label == label][:quota]
            ]
            chosen_paths = {review.relative_path for review in chosen}
            remainder = [item for item in stratum if item.relative_path not in chosen_paths]
            chosen.extend(remainder[: sample_per_bin - len(chosen)])
        selected.extend(sorted(chosen, key=rank))
    return selected


def write_csv(path: Path | str, reviews: Sequence[Review]) -> Path:
    output = Path(path).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(OUTPUT_COLUMNS)
        for doc_id, review in enumerate(reviews):
            writer.writerow([
                doc_id, review.text, review.label, review.split,
                review.relative_path, review.bert_tokens, review.length_bin,
            ])
    return output


def prepare(
    acl_imdb_dir: Path | str,
    output_csv: Path | str,
    config_path: Path | str,
    sample_per_bin: int,
    seed: int,
) -> dict[str, Any]:
    spec = load_classifier_spec(config_path)
    dataset_root = resolve_dataset_root(acl_imdb_dir)
    eligible = collect_long_reviews(dataset_root, load_tokenizer(spec))
    selected = stratified_sample(eligible, sample_per_bin, seed)
    output = write_csv(output_csv, selected)

    return {
        "dataset_root": str(dataset_root),
        "output_csv": str(output),
        "scanned_reviews": 50_000,
        "long_candidates": len(eligible),
        "long_candidates_by_bin": dict(Counter(review.length_bin for review in eligible)),
        "selected_rows": len(selected),
        "selected_by_bin": dict(Counter(review.length_bin for review in selected)),
        "selected_by_label": dict(Counter(review.label for review in selected)),
        "sample_per_bin": sample_per_bin,
        "seed": seed,
        "tokenizer_model_name": spec.model_name,
        "tokenizer_revision": spec.revision,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("acl_imdb_dir", type=Path)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--sample-per-bin", type=int, default=256)
    parser.add_argument("--seed", type=int, default=20260723)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    summary = prepare(
        args.acl_imdb_dir,
        args.output_csv,
        args.config,
        args.sample_per_bin,
        args.seed,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
