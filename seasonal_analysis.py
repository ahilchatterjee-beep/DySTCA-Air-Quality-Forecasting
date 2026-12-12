"""Figure 9 and the distribution and fixed-baseline rows of Table 12."""
import argparse
from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.dates as dates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    frame = pd.read_csv(args.csv)
    frame.columns = frame.columns.str.strip()
    frame['time'] = pd.to_datetime(frame.date_ist.str.strip() + ' ' + frame.time_ist.str.strip(),
                                   format='%d/%m/%Y %H:%M')
    wide = frame.pivot(index='time', columns='location', values='pm2_5').sort_index()
    x = wide.to_numpy()
    if x.shape != (8760, 6) or not np.isfinite(x).all() or not wide.index.equals(
            pd.date_range('2025-01-01', periods=8760, freq='h')):
        raise ValueError('Expected a complete 2025 six-location hourly panel')
    fig, (ax, hist) = plt.subplots(1, 2, figsize=(10, 3.7), layout='constrained')
    bins = np.arange(0, x.max() + 10, 10)
    total = len(x) - 191
    train_end = int(total * .70)
    val_end = train_end + int(total * .15)
    result = {}
    for name, start, end, color in [('Validation', train_end + 191, val_end, '#126797'),
                                      ('Test', val_end + 191, total, '#be4e14')]:
        first = np.arange(start, end) + 168
        index = first[:, None] + np.arange(24)
        y = x[index]
        weight = np.exp(-np.arange(24)[:, None] / 8)
        baseline = weight * x[first-1, None, :] + (1-weight) * x[index-24]
        error = abs(baseline - y)
        unique = np.unique(index)
        time = wide.index[unique]
        result[name] = dict(start=str(time[0]), end=str(time[-1]), origins=len(first),
            mean=y.mean(), sd=y.std(), percentile95=np.percentile(y,95), above150=(y>150).mean(),
            baseline_mae=error.mean(), station_mae=error.mean(axis=(0,1)).tolist())
        line = x[unique].mean(1)
        ax.plot(time, line, color=color, alpha=.23, lw=.6)
        ax.plot(time[23:], np.convolve(line, np.ones(24)/24, mode='valid'), color=color, lw=1.6, label=name)
        hist.hist(y.ravel(), bins=bins, weights=np.full(y.size,100/y.size), histtype='stepfilled',
                  alpha=.20, color=color)
        hist.hist(y.ravel(), bins=bins, weights=np.full(y.size,100/y.size), histtype='step',
                  lw=1.5, color=color, label=name)
    ax.set_title('a   Six-station mean and 24 h rolling mean', loc='left', fontsize=11)
    ax.set_ylabel('PM₂.₅ (µg/m³)')
    ax.set_xlabel('2025 (IST)')
    ax.xaxis.set_major_locator(dates.MonthLocator(bymonthday=[1,15]))
    ax.xaxis.set_major_formatter(dates.DateFormatter('%d %b'))
    ax.set_xlim(wide.index[6350], wide.index[-1])
    ax.tick_params(axis='x', labelsize=8)
    hist.set_title('b   Distribution across all forecast targets', loc='left', fontsize=11)
    hist.set_xlabel('Observed PM₂.₅ (µg/m³)')
    hist.set_ylabel('Targets per 10 µg/m³ bin (%)')
    for axis in (ax, hist):
        axis.legend(frameon=False)
        axis.set_ylim(bottom=0)
        axis.grid(axis='y', alpha=.2)
        axis.spines[['top','right']].set_visible(False)
    args.output.mkdir(parents=True, exist_ok=False)
    fig.savefig(args.output/'Delhi_seasonal_shift.pdf')
    result['stations'] = [s.strip() for s in wide.columns]
    (args.output/'seasonal.json').write_text(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()

