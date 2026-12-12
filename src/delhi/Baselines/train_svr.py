"""Compatibility entry point for the shared experiment runner."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from run_kaggle import main as run_experiment


def train_svr():
    run_experiment(['--experiment', 'baselines'] + ['--model','SVR'])


if __name__ == '__main__':
    run_experiment(['--experiment', 'baselines', '--model', 'SVR'] + sys.argv[1:])
