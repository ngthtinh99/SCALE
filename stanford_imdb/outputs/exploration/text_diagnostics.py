#!/usr/bin/env python3
"""Measure frozen SCALE candidates under the configured full-document classifier."""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
from contextlib import ExitStack
from pathlib import Path

BASE = ('doc_id', 'length_bin', 'output_column')
FIELDS = {
    'exploration_records': ('doc_id', 'row_id', 'dataset_label', 'source_split',
        'source_relative_path', 'output_column', 'length_bin', 'original_bert_tokens',
        'generated_bert_tokens', 'original_ceval_tokens', 'generated_ceval_tokens',
        'valid_generation', 'source_label', 'source_correct', 'target_label',
        'generated_label', 'full_context_flip', 'exact_token_edit_distance',
        'normalized_token_edit_distance', 'aligned_token_retention_ratio',
        'generated_to_original_length_ratio'),
    'edit_operations': BASE + ('operation', 'src_pos', 'dest_pos',
                              'position_relative', 'position_bin'),
    'edit_profile': BASE + ('position_bin', 'bin_start', 'bin_end',
                           'source_token_exposure', 'edit_operation_count'),
    'pair_records': ('doc_id', 'length_bin', 'both_valid', 'exact_text_duplicate',
                    'pair_ceval_edit_distance', 'pair_ceval_normalized_distance'),
}


def label(probabilities):
    """Binary argmax, with exact ties assigned to label 0."""
    return int(float(probabilities[1]) > float(probabilities[0]))


def write_edits(writers, base, original_ids, generated_ids, levenshtein):
    """One optimal Levenshtein alignment of BERT payload IDs; not causal attribution."""
    operations = list(levenshtein.editops(original_ids, generated_ids))
    exposures, counts = [0] * 10, [0] * 10
    length = len(original_ids)
    for i in range(length):
        exposures[min(9, int(10 * (i + 0.5) / max(length, 1)))] += 1
    for operation in operations:
        position = (operation.src_pos + (0 if operation.tag == 'insert' else 0.5)) / max(length, 1)
        position_bin = min(9, max(0, int(10 * position)))
        counts[position_bin] += 1
        writers['edit_operations'].writerow(base | dict(operation=operation.tag,
            src_pos=operation.src_pos, dest_pos=operation.dest_pos,
            position_relative=position, position_bin=position_bin))
    for i in range(10):
        writers['edit_profile'].writerow(base | dict(position_bin=i, bin_start=i / 10,
            bin_end=(i + 1) / 10, source_token_exposure=exposures[i], edit_operation_count=counts[i]))


def run(args):
    project = args.project_dir.resolve()
    sys.path.insert(0, str(project))
    from scale import ClassifierBackend, TokenDistance, load_config
    from rapidfuzz.distance import Levenshtein

    spec = importlib.util.spec_from_file_location('stanford_imdb_inputs', project / 'stanford_imdb/evaluate.py')
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    rows, metadata = evaluator.load_inputs(args.csv, args.manifest_csv)
    config = load_config(args.config, experiment='stanford_imdb').classifier
    backend = ClassifierBackend(model_name=config.model_name, model_revision=config.model_revision,
        max_length=config.max_length, window_batch_size=config.window_batch_size,
        long_context_window_step=config.long_context_window_step)
    tokenizer, distance = backend.tokenizer, TokenDistance()
    special = int(tokenizer.num_special_tokens_to_add(pair=False))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        writers = {}
        for name, fields in FIELDS.items():
            handle = stack.enter_context((args.output_dir / f'{name}.csv').open('w', newline='', encoding='utf-8'))
            writers[name] = csv.DictWriter(handle, fieldnames=fields)
            writers[name].writeheader()
        for row_id, (row, meta) in enumerate(zip(rows, metadata)):
            doc = {'doc_id': meta['doc_id'], 'length_bin': meta['length_bin']}
            original = row['orig_text']
            valid = {column: row[column].strip() not in evaluator.INVALID_GENERATIONS
                     for column in evaluator.OUTPUT_COLUMNS}
            texts = list(dict.fromkeys([original] + [row[c] for c in evaluator.OUTPUT_COLUMNS if valid[c]]))
            payloads = {text: tuple(tokenizer.encode(text, add_special_tokens=False, truncation=False))
                        for text in texts}
            original_length = len(payloads[original]) + special
            if evaluator.length_bin(original_length) != meta['length_bin']:
                raise ValueError(f"manifest length_bin mismatch at doc_id={meta['doc_id']}")
            predictions = backend.predict_many(texts)
            if len(predictions) != len(texts):
                raise ValueError('classifier returned an unexpected number of predictions')
            labels = {text: label(probability) for text, probability in zip(texts, predictions)}
            source, target = labels[original], 1 - labels[original]
            original_tokens = distance.tokens(original)
            original_count = len(original_tokens)
            for column in evaluator.OUTPUT_COLUMNS:
                base, text = doc | {'output_column': column}, row[column]
                record = dict.fromkeys(FIELDS['exploration_records'])
                record.update(meta | dict(row_id=row_id, output_column=column,
                    original_bert_tokens=original_length, original_ceval_tokens=original_count,
                    valid_generation=int(valid[column]), source_label=source,
                    source_correct=int(source == meta['dataset_label']), target_label=target,
                    full_context_flip=0))
                if valid[column]:
                    generated_tokens = distance.tokens(text)
                    generated_count = len(generated_tokens)
                    edits = Levenshtein.editops(original_tokens, generated_tokens)
                    removed = sum(edit.tag in {'delete', 'replace'} for edit in edits)
                    record.update(dict(generated_bert_tokens=len(payloads[text]) + special,
                        generated_ceval_tokens=generated_count, generated_label=labels[text],
                        full_context_flip=int(labels[text] == target), exact_token_edit_distance=len(edits),
                        normalized_token_edit_distance=len(edits) / max(original_count, generated_count, 1),
                        aligned_token_retention_ratio=(original_count - removed) / original_count
                            if original_count else float(generated_count == 0),
                        generated_to_original_length_ratio=generated_count / original_count
                            if original_count else None))
                    write_edits(writers, base, payloads[original], payloads[text], Levenshtein)
                writers['exploration_records'].writerow(record)
            pair = doc | {'both_valid': int(all(valid.values()))}
            if pair['both_valid']:
                first, second = (row[column] for column in evaluator.OUTPUT_COLUMNS)
                edits = distance(first, second)
                pair.update(dict(exact_text_duplicate=int(first == second), pair_ceval_edit_distance=edits,
                    pair_ceval_normalized_distance=edits / max(len(distance.tokens(first)), len(distance.tokens(second)), 1)))
            writers['pair_records'].writerow(pair)
            distance.clear_cache()
            print(f"[{row_id + 1}/{len(rows)}] doc_id={meta['doc_id']} complete", flush=True)
    settings = {'documents': len(rows), 'config': str(args.config.resolve()),
                'classifier': {'model_name': config.model_name, 'model_revision': config.model_revision,
                               'max_length': config.max_length},
                'target_policy': 'opposite configured full-document original prediction',
                'scope': 'Frozen outputs; invalid candidates count as failures.',
                'notes': ['BERT lengths include special tokens; edit positions use payload token IDs.',
                          'CEval edit metrics use SCALE TokenDistance tokens and one optimal Levenshtein alignment.',
                          'No-edit candidates have zero profiles; invalid candidates have no edit profiles.']}
    (args.output_dir / 'analysis_metadata.json').write_text(json.dumps(settings, indent=2), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('project-dir', 'csv', 'manifest-csv', 'config', 'output-dir'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
