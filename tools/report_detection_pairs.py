"""Summarize the release paired runner's completed and outstanding protocols."""
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def observations(folder):
    run = read(folder / 'comparison.json')
    values = {**run.get('metrics', {}), 'inference_wall_s': run.get('run_inference_wall_s')}
    profile = folder / 'profile.json'
    if profile.exists():
        batches = read(profile)['timed_batches']
        if batches:
            values['images_per_second'] = sum(b['images'] for b in batches) / sum(b['seconds'] for b in batches)
            peaks = [b['torch_peak_allocated_bytes'] for b in batches if b['torch_peak_allocated_bytes'] is not None]
            values['torch_peak_bytes'] = max(peaks, default=None)
    return run, values


def summarize(matrix, pairs):
    rows = []
    seen = set()
    for entry in matrix:
        case, model = entry['编号'], entry['模型']
        if case in seen:
            raise ValueError(f'Duplicate protocol: {case}')
        seen.add(case)
        row = dict(protocol=case, model=model, environment=entry['环境'], expected_images=entry['图片数'], status='pending')
        rows.append(row)
        path = pairs / (case + '.json')
        if not path.exists():
            continue
        try:
            record_pair(row, read(path))
        except (OSError, ValueError, TypeError, KeyError) as exc:
            row.update(status='error', error=f'{path}: {exc}')
    return rows


def record_pair(row, pair):
    errors = list(pair['errors'])
    row['card'] = pair['card']
    for side in ('baseline', 'candidate'):
        if side + '_path' not in pair:
            errors.append(f'Missing {side} evidence path')
            continue
        folder = Path(pair[side + '_path'])
        run, values = observations(folder)
        if (run['case'], run['model'], run['card'], run['state']) != (
                row['protocol'], row['model'], pair['card'], 'completed'):
            errors.append(f'{side}: check {folder}/comparison.json')
        for k, v in values.items():
            row[side+'_'+k] = v
        for key in ('AP', 'AP50'):
            value = values.get(key)
            if type(value) not in (int, float) or not math.isfinite(value):
                errors.append(f'{side}: missing or non-finite {key}')
    if errors:
        row.update(status='error', error='; '.join(errors))
        return
    for metric in ('AP', 'AP50'):
        row['delta_'+metric] = row['candidate_'+metric] - row['baseline_'+metric]
    row['status'] = 'metric_difference' if row['delta_AP'] or row['delta_AP50'] else 'metric_match'
    for metric in ('inference_wall_s', 'images_per_second', 'torch_peak_bytes'):
        a, b = (row.get(side+'_'+metric) for side in ('baseline', 'candidate'))
        if a is not None and b is not None:
            row['delta_'+metric] = b - a


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=dict.fromkeys(k for row in rows for k in row), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('matrix', 'pairs', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    rows = summarize(read(args.matrix), args.pairs)
    counts = defaultdict(Counter)
    for row in rows:
        counts[row['model']][row['status']] += 1
    states = ('metric_match', 'metric_difference', 'error', 'pending')
    models = [dict(model=m, protocols=sum(c.values()), **{s: c[s] for s in states}) for m, c in counts.items()]
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / 'protocols.csv', rows)
    write_csv(args.output / 'models.csv', models)
    print(json.dumps({'models':len(models), 'protocols':len(rows), 'states':dict(Counter(r['status'] for r in rows))}))


if __name__ == '__main__':
    main()
