"""Aggregate a matched set of five revision runs."""
import argparse
import json
from pathlib import Path
import numpy as np


def aggregate(folder):
    rows = []
    reference = None
    for seed in (42, 123, 2024, 3407, 9999):
        directory = Path(folder) / f'seed_{seed}'
        config = json.loads((directory / 'config.json').read_text())
        row = json.loads((directory / 'metrics_summary.json').read_text())
        if config.pop('seed') != seed or row['seed'] != seed or row['smoke'] != config['smoke']:
            raise ValueError(f'Run identity mismatch for {seed}')
        if reference is None:
            reference = config
        if reference != config:
            raise ValueError('Cannot aggregate different configurations')
        rows.append(row)
    summary = {'smoke': reference['smoke'], 'seeds': [r['seed'] for r in rows]}
    for key in ('mae', 'rmse', 'r2'):
        values = [row[key] for row in rows]
        summary[key] = dict(mean=float(np.mean(values)), sample_sd=float(np.std(values, ddof=1)))
    (Path(folder) / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False))
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    aggregate(parser.parse_args().folder)

