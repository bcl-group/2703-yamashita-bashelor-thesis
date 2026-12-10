"""
苦手な電流の作り方（currents.py の v2 と v3）を HH に入れて，発火の様子を比べる（2026-12-10）．
学習データは毎回その場で作るので，作り直すのは currents.py の中身だけ．このスクリプトはその確認用．

指標（電流 1 本ごと，静止状態から HH を float64 で回す）:
    発火数，1 回も発火しない本数，V > -40 mV の時間の割合，
    閾値付近（ΔV が 0.5 mV/ステップを超える発火の立ち上がり）の時間の割合
図: results/mlp3/_currents/examples_<set>.png（種類が分かるように 8 本，黒 = I，青 = V）
使い方（リポジトリのルートで）:
    uv run python -X utf8 experiments/mlp3/check_currents.py --n 256 --ms 3000
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import currents      # noqa: E402
import eval_sets as es   # noqa: E402
import hh            # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'results', 'mlp3', '_currents')


def stats(I):
    V, _ = hh.simulate(I)
    V = V[:, 1:].numpy()
    n = np.array([len(es.spike_times(v, hh.DT)) for v in V])
    dV = np.diff(V, axis=1)
    return V, {'本数': int(len(n)), '発火数の平均': float(n.mean()), '発火数の中央値': float(np.median(n)),
               '発火しない本数': int((n == 0).sum()), 'V > -40 mV の割合': float((V > -40).mean()),
               '立ち上がり（ΔV > 0.5 mV）の割合': float((dV > 0.5).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=256)
    ap.add_argument('--ms', type=float, default=3000.0)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    N = int(a.ms / hh.DT)
    res = {}
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for kind in ('v2', 'v3'):
        I = currents.hard(a.n, N, np.random.default_rng(a.seed), kind)
        V, res[kind] = stats(I)
        print(kind, res[kind], flush=True)
        t = np.arange(N) * hh.DT
        fig, ax = plt.subplots(8, 1, figsize=(10, 14), sharex=True)
        for k in range(8):
            ax[k].plot(t, V[k], color='tab:blue', lw=0.5)
            ax[k].set_ylim(-100, 60)
            ax[k].set_ylabel('V [mV]')
            ax2 = ax[k].twinx()
            ax2.plot(t, I[k].numpy(), color='black', lw=0.6)
            ax2.set_ylim(-10, 50)
            ax2.set_ylabel('I [µA/cm²]')
        ax[-1].set_xlabel('t [ms]')
        fig.suptitle('hard current {} (seed {})'.format(kind, a.seed))
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, 'examples_{}.png'.format(kind)), dpi=100)
        plt.close(fig)
    json.dump(res, open(os.path.join(OUT, 'stats.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
