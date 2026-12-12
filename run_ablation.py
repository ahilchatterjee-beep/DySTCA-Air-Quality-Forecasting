"""Compatibility entry point for the shared experiment runner."""
import sys
from run_kaggle import main as run_experiment


def run_ablation(variant, seed=42):
    run_experiment(['--experiment', 'ablation'] + ['--variant',variant,'--seed',str(seed)])
    return True


if __name__ == '__main__':
    run_experiment(['--experiment', 'ablation', '--variant', 'full'] + sys.argv[1:])
