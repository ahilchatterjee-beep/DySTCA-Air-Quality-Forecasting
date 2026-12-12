"""Compatibility entry point for the shared experiment runner."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from run_kaggle import main as run_experiment


def train_dl_baseline(model_name):
    run_experiment(['--experiment', 'baselines'] + ['--model',model_name])


if __name__ == '__main__':
    run_experiment(['--experiment', 'baselines'] + sys.argv[1:])
