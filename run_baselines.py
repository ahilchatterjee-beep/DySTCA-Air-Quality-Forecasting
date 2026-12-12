"""Compatibility entry point for the shared experiment runner."""
import sys
from run_kaggle import main as run_experiment


def main():
    run_experiment(['--experiment', 'baselines'] + [])


if __name__ == '__main__':
    run_experiment(['--experiment', 'baselines'] + sys.argv[1:])
