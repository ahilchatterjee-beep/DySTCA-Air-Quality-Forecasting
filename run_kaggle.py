"""Run a revision experiment in an isolated output directory."""
import argparse
import hashlib
from pathlib import Path
import sys
from datetime import datetime, timezone
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src/delhi'))
import config as cfg
import paper_data
from paper_models import ABLATIONS, BASELINES
from paper_training import run, benchmark, SEEDS, save_json
from aggregate_multiseed import aggregate

EXPERIMENTS = ('baseline','multiseed','ablation','baselines','benchmark','greece')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', choices=EXPERIMENTS + ('all',), required=True)
    parser.add_argument('--variant', '--model', default='all')
    parser.add_argument('--all', action='store_true')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--epochs', type=int, default=cfg.MAX_EPOCHS)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--search', action='store_true', help='Repeat Delhi graph selection')
    args = parser.parse_args(argv)
    if args.search and args.experiment != 'baseline':
        parser.error('--search applies to the Delhi primary experiment only')
    if args.epochs < 1 or (args.batch_size is not None and args.batch_size < 1):
        parser.error('epochs and batch size must be positive')
    if args.all:
        args.variant = 'all'
    if args.variant != 'all':
        allowed = {'ablation': ABLATIONS, 'baselines': BASELINES}.get(args.experiment, ())
        if args.variant not in allowed:
            parser.error(f'Choose a variant from {allowed}')
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    output = args.output or ROOT / 'runs' / ('smoke' if args.smoke else 'training') / stamp
    output.mkdir(parents=True, exist_ok=False)
    print('Run directory:', output.resolve(), flush=True)
    jobs = EXPERIMENTS if args.experiment == 'all' else (args.experiment,)
    seed = args.seed if args.seed is not None else 42
    region = None
    for job in jobs:
        area = 'greece' if job == 'greece' else 'delhi'
        if region != area:
            name = 'greek_urban_air_quality_2020_2024.csv' if area == 'greece' else 'delhi-weather-aqi-2025.csv'
            path = paper_data.data_file(args.data_dir, name, area)
            args.source = path.name
            args.digest = hashlib.sha256(path.read_bytes()).hexdigest()
            data = paper_data.greece(path) if area == 'greece' else paper_data.delhi(path)
            region = area
            print(area, 'window counts:', [len(s) for s in data[0]], flush=True)
        folder = output / job
        if job == 'benchmark':
            benchmark(data, args, folder)
        elif job == 'multiseed':
            seeds = SEEDS if args.seed is None else (seed,)
            for number in seeds:
                run(data, 'full', number, folder / f'seed_{number}', args)
            if len(seeds) == len(SEEDS):
                aggregate(folder)
        elif job in ('ablation','baselines'):
            variants = ABLATIONS if job == 'ablation' else BASELINES
            for variant in variants if args.variant == 'all' else (args.variant,):
                run(data, variant, seed, folder / variant, args)
        else:
            run(data, 'full', seed, folder, args)
    save_json(output / 'completed.json', dict(experiments=jobs, smoke=args.smoke))
    print('Completed', output.resolve())


if __name__ == '__main__':
    main()

