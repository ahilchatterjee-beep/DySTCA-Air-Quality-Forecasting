"""Compatibility entry point for the shared experiment runner."""
import sys
from run_kaggle import main as run_experiment


def run_greece(seed=42):
    run_experiment(['--experiment', 'greece'] + ['--seed',str(seed)])


if __name__ == '__main__':
    run_experiment(['--experiment', 'greece'] + sys.argv[1:])
