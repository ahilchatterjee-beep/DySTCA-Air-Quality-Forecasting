"""Paired forecast-origin tests, circular bootstrap intervals, ranks and diagnostic figures."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.stats import rankdata, ttest_rel, wilcoxon
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def bootstrap(losses, length, rng, repeats=50000):
    # Collapse circular sums once per start, including the truncated final block.
    n = len(losses)
    complete, tail = divmod(n, length)
    sums = np.concatenate((np.zeros((1, 2, 2)), np.cumsum(np.concatenate(
        (losses, losses[:length])), axis=0)))
    full = sums[length:length+n] - sums[:n]
    partial = sums[tail:tail+n] - sums[:n]
    starts = rng.integers(n, size=(repeats, complete + int(tail > 0)))
    pooled = np.zeros((repeats, 2, 2))
    for col in range(complete):
        pooled += full[starts[:, col]]
    if tail:
        pooled += partial[starts[:, -1]]
    pooled /= n
    pooled[:, :, 1] = np.sqrt(pooled[:, :, 1])
    return np.percentile(pooled[:, 1] - pooled[:, 0], [2.5, 97.5], axis=0)


def statistics(pred, y):
    errors = pred - y
    mae = np.abs(errors).mean(axis=(1, 2))
    rmse = np.sqrt(np.square(errors).mean(axis=(1, 2)))
    ranks = np.stack([rankdata(values, axis=0).mean(axis=1) for values in (mae, rmse)], axis=1)
    result = {'pooled': [], 'blocks': []}
    for i, e in enumerate(errors):
        result['pooled'].append(dict(mae=float(np.abs(e).mean()), rmse=float(np.sqrt((e**2).mean())),
            r2=float(1-(e**2).mean()/y.var()), mean_ranks=ranks[i].tolist(),
            overall_rank=float(ranks[i].mean()), sd=float(pred[i].std()),
            correlation=float(np.corrcoef(pred[i].ravel(), y.ravel())[0,1]), centered_rmse=float(e.std())))
    pair = errors[1:].transpose(1, 0, 2, 3)
    losses = np.stack([abs(pair).mean((2,3)), (pair**2).mean((2,3))], axis=-1)
    rng = np.random.default_rng(20261211)
    for length in (24, 48, 72, 168):
        count = len(y) // length
        blocks = losses[:count*length].reshape(count, length, 2, 2).mean(1)
        blocks[:,:,1] = np.sqrt(blocks[:,:,1])
        intervals = bootstrap(losses, length, rng)
        for j, metric in enumerate(('MAE','RMSE')):
            a, b = blocks[:,:,j].T
            if np.array_equal(a, b):
                t_p = w_p = 1.
            else:
                t_p = float(ttest_rel(a,b).pvalue)
                w_p = float(wilcoxon(b-a, method='exact').pvalue)
            result['blocks'].append(dict(hours=length, count=count, metric=metric,
                t_p=t_p, wilcoxon_p=w_p, corrected_wilcoxon=min(1.,2*w_p),
                ci=intervals[:,j].tolist()))
    return result


def plots(history, pred, y, stats, output, labels):
    epochs = [r['epoch'] for r in history]
    selected = np.argmax([(r.get('validation') or r['val_metrics'])['r2'] for r in history])
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(7,4.5), layout='constrained')
    for axis, values, label in zip(axes, ([r['train_loss'] for r in history],
            [r['val_loss'] if 'val_loss' in r else r['validation']['loss'] for r in history]),
            ('Training loss','Validation loss')):
        axis.plot(epochs, values, color='#1565A6', marker='.', ms=4)
        axis.axvline(epochs[selected], color='#a4410f', ls='--', label='Best validation R²')
        axis.set_ylabel(label)
    axes[0].legend()
    axes[1].set_xlabel('Epoch')
    fig.savefig(output/'Loss.pdf')
    plt.close(fig)

    sd = y.std()
    radius = max([sd]+[r['sd'] for r in stats['pooled']]) * 1.12
    fig, ax = plt.subplots(figsize=(8,4.5), layout='constrained')
    ax.set_aspect('equal')
    ax.set(xlim=(0,radius), ylim=(0,radius), xlabel='Standard deviation (µg/m³)',
           ylabel='Standard deviation (µg/m³)')
    theta = np.linspace(0,np.pi/2,300)
    for s in np.linspace(radius/4,radius,4):
        ax.plot(s*np.cos(theta), s*np.sin(theta), color='#ccd7df', lw=0.7)
        ax.add_patch(plt.Circle((sd,0),s,ls='--',color='#8a9dab',fill=False,lw=.7))
    for corr in (0,.2,.4,.6,.8,.9,.95,.99,1):
        x, z = radius * np.array([corr,np.sqrt(1-corr*corr)])
        ax.plot([0,x],[0,z],color='#ccd7df', lw=.7)
        ax.text(x,z,f'{corr:g}',fontsize=8)
    ax.scatter(sd,0,marker='*',s=80,color='black',clip_on=False,label='Observed')
    inset = ax.inset_axes([1.15,.53,.68,.38])
    inset.set_title('Model positions',fontsize=10)
    for r, name, color, marker in zip(stats['pooled'], labels, ('#1565a6','#007e72','#c45019'), ('o','s','^')):
        corr = r['correlation']
        x = r['sd']*corr
        z = r['sd']*np.sqrt(max(0,1-corr**2))
        if x < 0:
            ax.set_xlim(-radius,radius)
        ax.scatter(x,z,color=color,marker=marker,label=f'{name}  r={corr:.4f}')
        inset.scatter(x,z,color=color,marker=marker)
    inset.tick_params(labelsize=7)
    inset.margins(.2)
    ax.set_title('Correlation by angle · dashed circles show centered RMSE',fontsize=10,pad=16)
    ax.legend(loc='lower left',bbox_to_anchor=(1.05,0),fontsize=8,frameon=False)
    fig.savefig(output/'Taylor.pdf',bbox_inches='tight')
    plt.close(fig)

    residuals = (pred[0]-y)[:,:,[0,5,11,23]].reshape(-1,4)
    fig, ax = plt.subplots(figsize=(7,4),layout='constrained')
    ax.violinplot(residuals,showextrema=False,points=300)
    low, med, high = np.percentile(residuals,[25,50,75],axis=0)
    ax.axhline(0,color='gray',ls='--')
    ax.vlines(range(1,5),low,high,lw=5,color='#172e42')
    ax.scatter(range(1,5),med,s=20,color='white',edgecolor='#172e42',zorder=4)
    ax.set(xticks=range(1,5),xticklabels=['1','6','12','24'],xlabel='Lead (h)',
           ylabel='Predicted minus observed PM₂.₅ (µg/m³)')
    fig.savefig(output/'Residuals.pdf')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folders', type=Path, nargs=3, metavar='RUN')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--labels', nargs=3, help='Names in the same order as the run folders')
    args = parser.parse_args()
    if args.labels is None:
        args.labels = [p.name for p in args.folders]
    predictions = []
    for folder in args.folders:
        with np.load(folder/'predictions_test.npz') as f:
            truth = f['targets'].astype(float)
            if truth.shape != (1095,6,24) or not np.isfinite(truth).all():
                raise ValueError('Expected the complete Delhi test split')
            if predictions and not np.allclose(y, truth, atol=1e-4, rtol=0):
                raise ValueError('Unmatched test observations')
            if not predictions:
                y = truth
            predictions.append(f['predictions'].astype(float))
    pred = np.stack(predictions)
    if pred.shape != (3,*y.shape) or not np.isfinite(pred).all():
        raise ValueError('Invalid predictions')
    folder = args.folders[0]
    history = folder/'history.json'
    if not history.exists():
        history = folder/'training_history.json'
    stats = statistics(pred, y)
    stats['labels'] = args.labels
    args.output.mkdir(parents=True,exist_ok=False)
    plots(json.loads(history.read_text()),pred,y,stats,args.output,args.labels)
    (args.output/'statistics.json').write_text(json.dumps(stats,indent=2,allow_nan=False))


if __name__ == '__main__':
    main()

