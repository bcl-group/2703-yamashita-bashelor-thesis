"""
定電流に対する応答（f-I 曲線）を HH と MLP 3 個で比べる（2026-12-10）．

電流: I = 0, 0.1, ..., 20 uA/cm^2 の定電流（201 本）を，静止状態から 1000 ms 入れる（検証・テストの const と同じ形）
正解: HH（float64，陽的 Euler，dt = 0.01 ms）．モデル: float32（採点と同じ）
指標（電流ごと）:
    発火数，最初の発火までの時間（潜時），後半 500 ms の発火率 [Hz]，
    発火の時刻がすべて ±2 ms で合ったか（一致率 100%），Γ（窓 2 ms）
まとめ: 一致率 100% の本数，発火数・発火率・潜時の差，HH が発火し続ける最小の電流（連続発火の閾値）

使い方（リポジトリのルートで）:
    uv run python -X utf8 experiments/mlp3/fi_curve.py results/mlp3/m3_v2f05d_h4k_b16k_s0 ...
結果: results/mlp3/_fi/<tag>.json（電流ごとの値）と _hh.json
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_sets as es       # noqa: E402
import hh                    # noqa: E402
from model import MLP3       # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'results', 'mlp3', '_fi')
I_GRID = np.round(np.arange(0, 20.0001, 0.1), 1)
T_MS = 1000.0
N = int(round(T_MS / hh.DT))


def features(V):
    # V: (N-1,) 1 ステップ後からの膜電位 -> 発火の時刻と特徴量
    st = es.spike_times(V, hh.DT)
    late = st[st >= T_MS / 2]
    return st, {'n': int(len(st)), 'latency': float(st[0]) if len(st) else None,
                'rate_late': float(len(late) / (T_MS / 2) * 1000.0)}


def hh_reference():
    path = os.path.join(OUT, '_hh.json')
    if os.path.exists(path):
        d = json.load(open(path, encoding='utf-8'))
        return [np.array(s) for s in d['spikes']], d['feat']
    I = torch.tensor(np.repeat(I_GRID[:, None], N, 1), dtype=torch.float64)
    with torch.no_grad():
        V, _ = hh.simulate(I[:, :-1])
    V = V[:, 1:].numpy()
    sts, feats = zip(*[features(v) for v in V])
    os.makedirs(OUT, exist_ok=True)
    json.dump({'I': I_GRID.tolist(), 'spikes': [s.tolist() for s in sts], 'feat': feats},
              open(path, 'w', encoding='utf-8'), ensure_ascii=False)
    return list(sts), list(feats)


def main():
    torch.set_num_threads(4)
    st_hh, f_hh = hh_reference()
    I = torch.tensor(np.repeat(I_GRID[:, None], N, 1), dtype=torch.float32)
    # HH が後半 500 ms も発火し続ける最小の電流（連続発火の閾値）
    rep = [i for i, f in zip(I_GRID, f_hh) if f['rate_late'] > 0]
    print('HH: 連続発火の閾値 {:.1f}，発火数 0 の電流 {} 本'.format(rep[0] if rep else float('nan'),
                                                                sum(f['n'] == 0 for f in f_hh)))
    for path in sys.argv[1:]:
        tag = os.path.basename(path.rstrip('/\\'))
        model = MLP3.load(os.path.join(path, 'model'), torch.float32)
        Vp = model.run(I)
        rows = []
        for k, cur_I in enumerate(I_GRID):
            st, f = features(Vp[k])
            rows.append(dict(I=float(cur_I), **f,
                             match=float(es.match_rate(st_hh[k], st)),
                             gamma=float(es.coincidence_factor(st_hh[k], st, (N - 1) * hh.DT))))
        n100 = sum(r['match'] == 1.0 for r in rows)
        dn = [r['n'] - h['n'] for r, h in zip(rows, f_hh)]
        drate = [r['rate_late'] - h['rate_late'] for r, h in zip(rows, f_hh)]
        dlat = [r['latency'] - h['latency'] for r, h in zip(rows, f_hh)
                if r['latency'] is not None and h['latency'] is not None]
        rep_m = [r['I'] for r in rows if r['rate_late'] > 0]
        bad = [r['I'] for r in rows if r['match'] < 1]
        res = {'tag': tag, 'n100': n100, 'n': len(rows), 'rows': rows,
               'max_abs_dn': int(np.max(np.abs(dn))), 'max_abs_drate_hz': float(np.max(np.abs(drate))),
               'max_abs_dlatency_ms': float(np.max(np.abs(dlat))) if dlat else None,
               'rheobase_repetitive': rep_m[0] if rep_m else None, 'mismatch_I': bad}
        json.dump(res, open(os.path.join(OUT, tag + '.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
        print('{:<34} 一致 {:>3}/{}  発火数の差 最大 {:>2}  後半の発火率の差 最大 {:5.1f} Hz  潜時の差 最大 {:6.2f} ms  '
              '連続発火の閾値 {}  外した電流 {}'.format(
                  tag, n100, len(rows), res['max_abs_dn'], res['max_abs_drate_hz'],
                  res['max_abs_dlatency_ms'] or 0.0, res['rheobase_repetitive'], bad), flush=True)


if __name__ == '__main__':
    main()
