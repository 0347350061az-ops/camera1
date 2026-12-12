"""Rank YOLO training epochs using validation metrics and export available weights.

The model's native best.pt remains untouched. This report makes the choice
auditable and records separate mAP-focused, recall-focused, and balanced picks.
"""
import argparse
import csv
import json
import math
import shutil
from pathlib import Path


METRICS = {
    'map5095': ('metrics/mAP50-95(B)', 'metrics/mAP50-95'),
    'map50': ('metrics/mAP50(B)', 'metrics/mAP50'),
    'recall': ('metrics/recall(B)', 'metrics/recall'),
    'precision': ('metrics/precision(B)', 'metrics/precision'),
    'val_box_loss': ('val/box_loss',),
    'val_cls_loss': ('val/cls_loss',),
    'val_dfl_loss': ('val/dfl_loss', 'val/l1_loss'),
}


def _float(row, names):
    for name in names:
        try:
            value = float(row[name])
            if math.isfinite(value):
                return value
        except (KeyError, TypeError, ValueError):
            pass
    return None


def _epoch_weight(weights_dir, epoch):
    # Ultralytics versions differ on whether epoch checkpoint filenames are
    # zero- or one-based. Prefer the matching zero-based filename.
    for index in (epoch - 1, epoch):
        path = weights_dir / f'epoch{index}.pt'
        if path.is_file():
            return path
    return None


def compare_run(run_dir, export=True):
    run_dir = Path(run_dir)
    results = run_dir / 'results.csv'
    if not results.is_file():
        raise FileNotFoundError(results)
    with results.open(newline='', encoding='utf-8-sig') as stream:
        rows = list(csv.DictReader(stream, skipinitialspace=True))
    entries = []
    for row in rows:
        epoch_value = _float(row, ('epoch',))
        if epoch_value is None:
            continue
        entry = {'epoch': int(epoch_value)}
        for key, columns in METRICS.items():
            entry[key] = _float(row, columns)
        if entry['map5095'] is not None:
            entries.append(entry)
    if not entries:
        raise ValueError(f'No completed validation epochs found in {results}')

    map_ranked = sorted(entries, key=lambda x: (
        x['map5095'], x['recall'] if x['recall'] is not None else -1,
        x['precision'] if x['precision'] is not None else -1), reverse=True)
    recall_ranked = sorted(entries, key=lambda x: (
        x['recall'] if x['recall'] is not None else -1, x['map5095']), reverse=True)
    map_ranks = {item['epoch']: rank for rank, item in enumerate(map_ranked, 1)}
    recall_ranks = {item['epoch']: rank for rank, item in enumerate(recall_ranked, 1)}
    for item in entries:
        item['balanced_rank_sum'] = map_ranks[item['epoch']] + recall_ranks[item['epoch']]
    balanced = sorted(entries, key=lambda x: (
        x['balanced_rank_sum'], -x['map5095'],
        -(x['recall'] if x['recall'] is not None else -1)))
    # A single epoch can win several categories; keep independent report
    # objects so each exported path is recorded correctly.
    selections = {'best_map5095': dict(map_ranked[0]),
                  'best_recall': dict(recall_ranked[0]),
                  'best_balanced': dict(balanced[0])}

    weights_dir = run_dir / 'weights'
    for item in entries:
        item['epoch_checkpoint'] = str(_epoch_weight(weights_dir, item['epoch']) or '')
    report = run_dir / 'checkpoint_comparison.csv'
    fields = ['epoch', 'map5095', 'map50', 'recall', 'precision', 'val_box_loss',
              'val_cls_loss', 'val_dfl_loss', 'balanced_rank_sum', 'epoch_checkpoint']
    with report.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(sorted(entries, key=lambda x: x['epoch']))

    output = {'run': str(run_dir), 'epochs_compared': len(entries),
              'selection_rule': 'best_map5095: highest mAP50-95, then recall/precision; '
                                'best_recall: highest recall, then mAP50-95; '
                                'best_balanced: lowest sum of validation ranks for mAP50-95 and recall',
              'selections': selections, 'checkpoint_comparison_csv': str(report)}
    summary = run_dir / 'checkpoint_comparison.json'
    summary.write_text(json.dumps(output, indent=2), encoding='utf-8')
    if export:
        for label, item in selections.items():
            source = _epoch_weight(weights_dir, item['epoch'])
            if source:
                shutil.copy2(source, weights_dir / f'{label}.pt')
                item['exported_checkpoint'] = str(weights_dir / f'{label}.pt')
            else:
                item['exported_checkpoint'] = None
        summary.write_text(json.dumps(output, indent=2), encoding='utf-8')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True, help='YOLO run directory containing results.csv')
    parser.add_argument('--no-export', action='store_true', help='write rankings without copying epoch weights')
    args = parser.parse_args()
    summary = compare_run(args.run, export=not args.no_export)
    print(summary.read_text(encoding='utf-8'))


if __name__ == '__main__':
    main()
