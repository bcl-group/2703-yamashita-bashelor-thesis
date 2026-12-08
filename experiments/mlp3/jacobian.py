"""
静止点での 1 ステップの写像 (V, m, h, n) -> (V, m, h, n) のヤコビ行列から，微小な振動の成長率を HH の式とモデルで比べる．
ゆっくりしたランプでは静止点の近くを長く通るので，発火し始める時刻は値の誤差だけでなく傾きの誤差でも決まる．
    成長率 = ln|λ| / dt [1/ms]（λ は絶対値が最大の固有値．正なら振動が育って発火に向かう）
静止点は HH の式のもの（電流ごと）を使い，モデルの傾きもそこで測る．

使い方（リポジトリのルートで）: uv run python -X utf8 experiments/mlp3/jacobian.py
保存: results/mlp3/_swap_relu/jacobian.json
"""
import json
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hh                    # noqa: E402
from model import MLP3       # noqa: E402

F64 = torch.float64
IS = torch.arange(0.0, 20.01, 0.25, dtype=F64)
BASE = 'results/mlp3/m3_v2f05d_h4k_b16k'


def hh_map(x, I):
    V, g = x[:, 0], x[:, 1:]
    return torch.cat([(V + hh.d_V(g, V, I))[:, None], g + hh.d_gates(hh.rates(V), g)], 1)


def nn_map(model):
    def f(x, I):
        V, g = x[:, 0], x[:, 1:]
        dg = model.b2(torch.cat([model.b1(V[:, None]).clamp(min=0.0), g], 1))
        dv = model.b3(torch.cat([g, V[:, None], I[:, None]], 1))
        return torch.cat([V[:, None] + dv, g + dg], 1)
    return f


def jac(f, x, I):
    # 電流ごとに独立なので，出力を電流で足してから微分する -> (電流, 4, 4)
    return torch.autograd.functional.jacobian(lambda y: f(y, I).sum(0), x).permute(1, 0, 2)


def growth(f, x):
    return torch.linalg.eigvals(jac(f, x, IS)).abs().max(1).values.log() / hh.DT


def main():
    V, g = hh.rest_state(len(IS), F64)
    x = torch.cat([V[:, None], g], 1)
    for k in range(len(IS)):             # 静止点をニュートン法で求める．前の電流の解から始める
        if k:
            x[k] = x[k - 1]
        for _ in range(50):
            xi, Ii = x[k:k + 1], IS[k:k + 1]
            r = hh_map(xi, Ii) - xi
            x[k] = xi[0] - torch.linalg.solve(jac(hh_map, xi, Ii)[0] - torch.eye(4, dtype=F64), r[0])
    print('静止点の残差 {:.1e}'.format((hh_map(x, IS) - x).abs().max().item()))
    ref = growth(hh_map, x)
    res = {'I': IS.tolist(), 'HH': ref.tolist()}
    show = [int(i / 0.25) for i in (5, 7, 9, 10, 12, 16, 20)]
    print('I =', [IS[i].item() for i in show])
    print('HH', ['{:+.3f}'.format(ref[i].item()) for i in show])
    for c in ('', '_thr', '_relu', '_relu_lr3', '_relu_long', '_relu_L3', '_relu_H256'):
        for s in range(3):
            m = MLP3.load('{}{}_s{}/model'.format(BASE, c, s), F64)
            f = nn_map(m)
            gr = growth(f, x)
            dv = (f(x, IS) - hh_map(x, IS))[:, 0].detach()
            res['{}_s{}'.format(c or '_silu', s)] = {'growth': gr.tolist(), 'dV_err': dv.tolist()}
            print('{:11s} s{} 成長率の誤差 RMS {:.4f} 最大 {:.4f} /ms | ΔV の誤差 RMS {:.1e} mV |'.format(
                c or '_silu', s, (gr - ref).pow(2).mean().sqrt(), (gr - ref).abs().max(), dv.pow(2).mean().sqrt()),
                ['{:+.3f}'.format(gr[i].item()) for i in show])
    json.dump(res, open('results/mlp3/_swap_relu/jacobian.json', 'w', encoding='utf-8'), ensure_ascii=False)


if __name__ == '__main__':
    main()
