"""Chronological windows with station metadata indexed by the same origins."""
from pathlib import Path
from importlib.util import spec_from_file_location, module_from_spec

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset

from preprocessing import pre

ROOT = Path(__file__).resolve().parent
HISTORY, HORIZON = pre.SEQUENCE_LENGTH, pre.PREDICTION_HORIZON


class Windows(Dataset):
    def __init__(self, features, targets, records, origins):
        self.x = torch.as_tensor(features, dtype=torch.float32)
        self.y = torch.as_tensor(targets, dtype=torch.float32).squeeze(-1)
        self.records = records
        self.origins = origins

    def __len__(self):
        return len(self.origins)

    def __getitem__(self, index):
        start = self.origins[index]
        end = start + HISTORY
        return self.x[start:end], self.y[end:end+HORIZON].T, self.records[start:end]


def collate(samples):
    features, targets, records = zip(*samples)
    return torch.stack(features), torch.stack(targets), list(records)


def data_file(folder, name, region):
    for directory in (folder, folder / region, ROOT / 'src' / region / 'data'):
        path = directory / name
        if path.is_file():
            return path
    raise FileNotFoundError(f'Place {name} under {folder} or set --data-dir')


def delhi(path):
    pre.DATASET_PATH = str(path)
    df = pre.load_dataset()
    pre.validate_columns(df)
    df = pre.validate_numeric_columns(pre.create_timestamp(df))
    pre.validate_wind_information(df)
    df, sites, _ = pre.create_station_mapping(df)
    pre.verify_hourly_structure(df, sites)
    x, y, times = pre.construct_station_arrays(df, sites)
    lookup = pre.build_station_record_lookup(df)
    records = [[lookup[t][i] for i in range(len(sites))] for t in times]
    count = len(times) - HISTORY - HORIZON + 1
    train_end = int(count * pre.TRAIN_RATIO)
    val_end = train_end + int(count * pre.VAL_RATIO)
    ranges = [range(train_end), range(train_end + pre.PURGE_GAP, val_end),
              range(val_end + pre.PURGE_GAP, count)]
    if [len(r) for r in ranges] != [5998, 1094, 1095] or len(sites) != 6:
        raise ValueError('Expected six stations and the 2025 Delhi split')
    # Match window-wise fitting without copying the full overlapping tensor.
    xs, ys = StandardScaler(), StandardScaler()
    for start in range(0, train_end, 128):
        idx = np.arange(start, min(start + 128, train_end))[:, None]
        xs.partial_fit(x[idx + np.arange(HISTORY)].reshape(-1, x.shape[-1]))
        ys.partial_fit(y[idx + HISTORY + np.arange(HORIZON)].reshape(-1, 1))
    x = xs.transform(x.reshape(-1, x.shape[-1])).reshape(x.shape)
    y = ys.transform(y.reshape(-1, 1)).reshape(y.shape)
    return [Windows(x, y, records, r) for r in ranges], xs, ys


def greece(path):
    # Load the hourly preprocessor separately from the Delhi module of the same name.
    spec = spec_from_file_location('hourly', ROOT / 'src/greece/preprocessing/greek_preprocessing.py')
    hourly = module_from_spec(spec)
    spec.loader.exec_module(hourly)
    hourly.DATASET_PATH = str(path)
    data = hourly.prepare_model_data()
    splits = []
    for key in ('train', 'val', 'test'):
        x = data['X_' + key]
        if x.shape[1:] != (31, 14) or not torch.isfinite(x).all():
            raise ValueError('Expected finite hourly observations at 31 Greek locations')
        origins = range(len(x) - HISTORY - HORIZON + 1)
        splits.append(Windows(x, data['Y_' + key], data['station_records_' + key], origins))
    return splits, data['x_scaler'], data['y_scaler']

