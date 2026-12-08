"""
HH の式（float64，陽的オイラー法）の V に毎ステップごく小さな正規雑音（標準偏差 σ [mV]）を足し，雑音なしの HH を正解として採点する．
ゆっくりしたランプの発火時刻が，どのくらい小さな乱れで変わるかを見る．
使い方（リポジトリのルートで）: uv run python -X utf8 experiments/mlp3/hh_noise.py
保存: results/mlp3/_swap_relu/hh_noise.json
"""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_sets as es       # noqa: E402
import hh                    # noqa: E402

SIG = (0.0, 1e-6, 1e-5, 1e-4, 1e-3)


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    torch.manual_seed(0)
    res = {}
    for s in ('val', 'test'):
        ref = es.reference(s)
        I = torch.as_tensor(ref.I).double()
        B, N = I.shape
        I = I.repeat(len(SIG), 1)
        sig = torch.tensor(SIG, dtype=torch.float64).repeat_interleave(B)
        V, g = hh.rest_state(len(I), torch.float64)
        Vs = torch.empty(len(I), N - 1, dtype=torch.float64)
        for k in range(N - 1):
            V, g = V + hh.d_V(g, V, I[:, k]) + sig * torch.randn(len(I), dtype=torch.float64), g + hh.d_gates(hh.rates(V), g)
            Vs[:, k] = V
        res[s] = {str(x): es.score(ref, Vs[i * B:(i + 1) * B].numpy(), label='HH + 雑音 {:g} mV'.format(x))
                  for i, x in enumerate(SIG)}
    json.dump(res, open('results/mlp3/_swap_relu/hh_noise.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
