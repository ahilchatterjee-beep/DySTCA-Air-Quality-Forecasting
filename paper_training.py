"""Common training and evaluation for new runs. Never read archived scores as metrics."""
import json
import random
import time
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from sklearn.multioutput import MultiOutputRegressor
from sklearn.svm import SVR
import joblib

import config as cfg
from paper_data import collate
from paper_models import build, K, TAU

SEEDS = (42, 123, 2024, 3407, 9999)


def save_json(path, data):
    path.write_text(json.dumps(data, allow_nan=False, indent=2) + '\n', encoding='utf8')


def metrics(predictions, targets):
    error = predictions.astype('float64') - targets
    mse = np.mean(error ** 2)
    variance = np.var(targets, dtype='float64')
    return dict(mae=float(np.mean(abs(error))), rmse=float(np.sqrt(mse)),
                r2=float(1 - mse / variance) if variance else None)


def save_predictions(folder, split, predictions, targets):
    if predictions.shape != targets.shape or not np.isfinite(predictions).all():
        raise ValueError('Invalid predictions')
    np.savez_compressed(folder / f'predictions_{split}.npz', predictions=predictions, targets=targets)
    scores = metrics(predictions, targets)
    scores['by_lead'] = [metrics(predictions[..., i], targets[..., i]) for i in range(targets.shape[-1])]
    return scores


def original(values, scaler):
    return values * float(scaler.scale_[0]) + float(scaler.mean_[0])


@torch.no_grad()
def evaluate(model, loader, device, scaler):
    model.eval()
    predictions, targets = [], []
    for x, y, records in loader:
        predictions.append(model(x.to(device), records).cpu().numpy())
        targets.append(y.numpy())
    return tuple(original(np.concatenate(items), scaler) for items in (predictions, targets))


def fit_svr(splits, scaler, folder):
    # Each station has its own regressors. Only one station's training matrix is materialized.
    outputs = [np.empty((len(s), s[0][1].shape[0], cfg.PREDICTION_HORIZON)) for s in splits[1:]]
    truth = [np.stack([s[i][1].numpy() for i in range(len(s))]) for s in splits[1:]]
    for node in range(outputs[0].shape[1]):
        def design(split):
            return np.stack([split[i][0][:, node].numpy().ravel() for i in range(len(split))])
        train = splits[0]
        y = np.stack([train[i][1][node].numpy() for i in range(len(train))])
        model = MultiOutputRegressor(SVR()).fit(design(train), y)
        joblib.dump(model, folder / f'svr_{node}.joblib')
        for out, split in zip(outputs, splits[1:]):
            out[:, node] = model.predict(design(split))
    return [(original(p, scaler), original(t, scaler)) for p, t in zip(outputs, truth)]


def run(data, variant, seed, folder, args):
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    splits, xs, ys = data
    if args.smoke:
        splits = [Subset(s, range(4)) for s in splits]
    batch = args.batch_size or (2 if args.smoke else cfg.BATCH_SIZE)
    epochs = 1 if args.smoke else args.epochs
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    folder.mkdir(parents=True, exist_ok=False)
    config = dict(seed=seed, variant=variant, smoke=args.smoke, device=str(device),
                  windows=list(map(len, splits)), batch_size=batch, max_epochs=epochs,
                  k=K, tau=TAU, source=args.source, sha256=args.digest,
                  warmup_epochs=0 if args.smoke or variant == 'SVR' else 5,
                  search=args.search, learning_rate=cfg.LEARNING_RATE, decay=0.8,
                  history=cfg.SEQUENCE_LENGTH, horizon=cfg.PREDICTION_HORIZON,
                  torch=str(torch.__version__), numpy=np.__version__)
    if variant == 'SVR':
        config = {key: config[key] for key in ('variant','seed','smoke','source','sha256','windows','history','horizon')}
    elif variant in ('LSTM','STGCN','GRU-ED','wo_gat','wo_dynamic_graph'):
        config.pop('tau')
        if variant != 'STGCN':
            config.pop('k')
    save_json(folder / 'config.json', config)
    np.savez(folder / 'scalers.npz', x_mean=xs.mean_, x_scale=xs.scale_, y_mean=ys.mean_, y_scale=ys.scale_)
    if variant == 'SVR':
        pairs = fit_svr(splits, ys, folder)
    else:
        train, val, test = [DataLoader(s, batch_size=batch, shuffle=(i == 0), collate_fn=collate)
                            for i, s in enumerate(splits)]
        model = build(variant, splits[0][0][1].shape[0], xs, ys, args.search).to(device)
        weights = 0.8 ** torch.arange(cfg.PREDICTION_HORIZON, device=device)
        weights = weights / weights.mean()

        def make_optimizer():
            return torch.optim.AdamW(model.parameters(), lr=cfg.LEARNING_RATE,
                                     weight_decay=cfg.WEIGHT_DECAY)

        def train_epoch(optimizer):
            model.train()
            total = 0.
            for x, y, records in train:
                optimizer.zero_grad(set_to_none=True)
                pred = model(x.to(device), records)
                losses = torch.nn.functional.huber_loss(pred, y.to(device), reduction='none')
                loss = (losses * weights).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
                total += loss.item() * len(x)
            return total / len(train.dataset)

        if args.search:
            model.set_graph_parameters(cfg.GRAPH_DECAY_CONSTANT, cfg.GRAPH_SIMILARITY_THRESHOLD)
        warmup = config['warmup_epochs']
        optimizer = make_optimizer()
        for _ in range(warmup):
            train_epoch(optimizer)
        if args.search:
            initial = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            def score_candidate(candidate):
                model.load_state_dict(initial)
                model.apply_hyper_heuristic_candidate(candidate)
                trial = make_optimizer()
                for _ in range(1 if args.smoke else 5):
                    train_epoch(trial)
                return metrics(*evaluate(model, val, device, ys))['r2']

            model.optimize_graph_parameters(score_candidate)
            model.load_state_dict(initial)
            save_json(folder / 'search.json', model.hyper_heuristic.history)
            config.update(k=model.decay_constant, tau=model.similarity_threshold)
            save_json(folder / 'config.json', config)

        history = []
        best = -np.inf
        optimizer = make_optimizer()
        schedule = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=15, T_mult=2, eta_min=1e-6)
        for epoch in range(1, epochs + 1):
            train_loss = train_epoch(optimizer)
            schedule.step()
            val_pred, val_y = evaluate(model, val, device, ys)
            scores = metrics(val_pred, val_y)
            residual = np.abs(val_pred - val_y) / ys.scale_[0]
            scores['loss'] = float((np.where(residual < 1, residual**2 / 2, residual - .5)
                                    * weights.cpu().numpy()).mean())
            history.append(dict(epoch=epoch, train_loss=train_loss, validation=scores))
            save_json(folder / 'history.json', history)
            print(variant, seed, epoch, scores, flush=True)
            if scores['r2'] is None:
                raise ValueError('Constant validation targets')
            if scores['r2'] > best:
                best = scores['r2']
                best_epoch = epoch
                torch.save(dict(epoch=epoch, model_state_dict=model.state_dict(), config=config),
                           folder / 'checkpoint_best.pt')
            if epoch - best_epoch >= cfg.EARLY_STOPPING_PATIENCE:
                break
        state = torch.load(folder / 'checkpoint_best.pt', map_location=device, weights_only=True)
        model.load_state_dict(state['model_state_dict'])
        pairs = [evaluate(model, loader, device, ys) for loader in (val, test)]
    scores = [save_predictions(folder, name, *pair) for name, pair in zip(('val','test'), pairs)]
    result = dict(scores[1], validation=scores[0], seed=seed, smoke=args.smoke)
    if variant != 'SVR':
        result['best_epoch'] = best_epoch
    save_json(folder / 'metrics_summary.json', result)
    return result


def benchmark(data, args, folder):
    splits, xs, ys = data
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = build('full', 6, xs, ys).to(device).eval()
    x, _, records = collate([splits[-1][0]])
    x = x.to(device)
    durations = []
    with torch.no_grad():
        for i in range(4 if args.smoke else 55):
            start = time.perf_counter()
            model(x, records)
            if device.type == 'cuda':
                torch.cuda.synchronize()
            durations.append((time.perf_counter() - start) * 1000)
    folder.mkdir()
    save_json(folder / 'latency.json', dict(device=str(device), batch_size=1,
              median_ms=float(np.median(durations[1 if args.smoke else 5:])),
              parameters=sum(p.numel() for p in model.parameters()), smoke=args.smoke))

