"""Compatibility entry point for the shared experiment runner."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from run_kaggle import main as run_experiment


def run_seed(seed):
    run_experiment(['--experiment', 'multiseed'] + ['--seed',str(seed)])


if __name__ == '__main__':
    run_experiment(['--experiment', 'multiseed'] + sys.argv[1:])
