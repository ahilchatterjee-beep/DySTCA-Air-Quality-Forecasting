"""Compatibility entry point for the shared experiment runner."""
import sys
from run_kaggle import main as run_experiment


def run_benchmark():
    run_experiment(['--experiment', 'benchmark'] + [])


if __name__ == '__main__':
    run_experiment(['--experiment', 'benchmark'] + sys.argv[1:])
