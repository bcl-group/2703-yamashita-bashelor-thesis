"""
どのブロックが外しの原因かを切り分ける。学習済みの MLP 3 個の閉ループで、ブロックを 1 つずつ HH の式に置き換えて回し、
苦手な電流（ゆっくり閾値をまたぐ場面）で 100% 一致になるかを見る。学習はしない。

    model : 3 ブロックとも学習済みの MLP（ふつうの閉ループ）
    ex1   : ブロック 1 だけ式（αβ = rates(V)）        → 当たるようになれば、αβ の誤差が原因
    ex2   : ブロック 2 だけ式（Δg = d_gates(αβ, g)）  → ゲートの更新の誤差が原因（入力の αβ は MLP1 の推定値のまま）
    ex3   : ブロック 3 だけ式（ΔV = d_V(g, V, I)）     → ΔV の誤差が原因
    ex12  : ブロック 1・2 を式（ゲートは HH と同じ）   → ブロック 3 だけで外すか

使い方（リポジトリのルートで）:
    uv run python -X utf8 experiments/mlp3/ablate_blocks.py results/mlp3/m3_hdf_h1k_b16k_s0 results/mlp3/m3_hdf_h1k_b16k_s1 ...
結果: results/mlp3/_ablation/<tag>.json（電流ごと・置き換えごとの一致率・Γ・最初のスパイクのずれ）
"""
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_sets as es   # noqa: E402
import hh                # noqa: E402
from model import MLP3   # noqa: E402

# 外すことが多かった電流（開発用 26 本と検証 32 本から）
PICK = {'test': ['ramp 0-20', 'ramp 0-30', 'OU 5±3', 'random pulse 5ms', 'sin 10Hz 7.5±7.5'],
        'val': ['v ramp 0-22 (1000ms)', 'v sin 15Hz 8±6', 'v level+OU', 'v ramp 0-28 (300ms)', 'v ramp 0-25']}
VARIANTS = {'model': (), 'ex1': (1,), 'ex2': (2,), 'ex3': (3,), 'ex12': (1, 2)}
OUT_DIR = os.path.join(es.ROOT, 'results', 'mlp3', '_ablation')


class Exact(torch.nn.Module):
    # ブロック k を HH の式に置き換える。入出力の形は Block と同じ（物理単位）
    def __init__(self, k):
        super().__init__()
        self.k = k

    def forward(self, x):
        if self.k == 1:                     # x: (B, 1) = V -> (B, 6)
            return hh.rates(x[:, 0])
        if self.k == 2:                     # x: (B, 9) = αβ, g -> (B, 3)
            return hh.d_gates(x[:, :6], x[:, 6:9])
        return hh.d_V(x[:, 0:3], x[:, 3], x[:, 4])[:, None]   # x: (B, 5) = g, V, I -> (B, 1)


def picked():
    # 選んだ電流をまとめて 1 つの入力にする。Returns: names, I (n, N_max), 正解の V のリスト
    names, I, Vt = [], [], []
    for s, want in PICK.items():
        ref = es.reference(s)
        for n in want:
            i = ref.names.index(n)
            names.append(('dev ' if s == 'test' else 'val ') + n)
            I.append(ref.I[i, :ref.lens[i]])
            Vt.append(ref.V[i])
    N = max(len(x) for x in I)
    I_pad = np.zeros((len(I), N))
    for i, x in enumerate(I):
        I_pad[i, :len(x)] = x
    return names, I_pad, Vt


def main():
    torch.set_num_threads(4)
    os.makedirs(OUT_DIR, exist_ok=True)
    names, I, Vt = picked()
    for run_dir in sys.argv[1:]:
        tag = os.path.basename(os.path.normpath(run_dir))
        out = os.path.join(OUT_DIR, tag + '.json')
        if os.path.exists(out):
            print('スキップ', tag)
            continue
        res, t0 = {}, time.time()
        for var, ex in VARIANTS.items():
            net = MLP3.load(os.path.join(run_dir, 'model'))
            for k in ex:
                # ブロックそのものは残し（MLP3.dtype がブロック 1 の重みを見るため）、計算だけを式に差し替える
                getattr(net, f'b{k}').forward = Exact(k).forward
            Vp = net.run(I)                                # (n, N-1) float64
            rows = []
            for i, n in enumerate(names):
                L = len(Vt[i])
                st, sp = es.spike_times(Vt[i][1:]), es.spike_times(Vp[i, :L - 1])
                rows.append({'name': n, 'n_true': len(st), 'n_pred': len(sp), 'match': es.match_rate(st, sp),
                             'gamma': es.coincidence_factor(st, sp, (L - 1) * es.DT),
                             'first_shift_ms': float(sp[0] - st[0]) if len(st) and len(sp) else None})
            res[var] = rows
        json.dump({'tag': tag, 'names': names, 'res': res}, open(out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
        print('{} ({:.0f} s)  100% 一致の数: {}'.format(
            tag, time.time() - t0, {v: sum(r['match'] == 1.0 for r in rows) for v, rows in res.items()}), flush=True)


if __name__ == '__main__':
    main()
