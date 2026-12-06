"""
学習済みの MLP 3 個を，float32 と float64 の両方で採点し直す（既存の score_*.json や応答の npz は書き換えない）．

なぜ要るか:
    学習中の検証（最良の重み選び）は float32，学習後の採点（metrics.json，score_*.json）は float64 で回している．
    57 本中 44 本で float64 のほうが検証 2〜6 本良く，速度を測る float32 での精度より良く見えていた．
    また，古い世代（results/hh_improve/m3_*，検証 17 本の時代）は今の検証 32 本で採点していない．
    すべての重みを同じ電流・同じ精度で採点し直して，工夫どうしを公平に比べる．
    基準として，HH の式そのものを float32 で回したとき（float64 の HH が正解）の採点も出す．

使い方（リポジトリのルートで）:
    uv run python -X utf8 experiments/mlp3/rescore.py results/mlp3/m3_v2f05d_h4k_b16k_s0 results/hh_improve/m3_hdf_s0
    uv run python -X utf8 experiments/mlp3/rescore.py --hh32          # HH の式を float32 で回した基準
    uv run python -X utf8 experiments/mlp3/rescore.py --all           # results/mlp3/*/ と results/hh_improve/m3_*_s? を全部
    uv run python -X utf8 experiments/mlp3/rescore.py --all --kahan   # 採点済みのものに，V・g の足し算だけ補正和にした float32 を足す

保存するもの: results/mlp3/_rescore/<tag>.json（旧形式の重みは old_<tag>.json）
    {"tag", "src", "val": {"float32": score, "float64": score}, "test": {...}}（score は eval_sets.score の結果）
"""
import argparse
import glob
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_sets as es       # noqa: E402
import hh                    # noqa: E402
from model import MLP3, V_LO_TRAIN   # noqa: E402

OUT = 'results/mlp3/_rescore'
SETS = ('val', 'test')       # 最終テスト（final）は最終候補を決めた後に 1 回だけ使うので，ここでは使わない
DTYPES = {'float32': torch.float32, 'float64': torch.float64}


def prefix_of(path):
    # 新しい形式は <run_dir>/model_b1.pt，旧形式は <prefix>_b1.pt
    # 旧形式（results/hh_improve/）には今の results/mlp3/ と同じタグ名（m3_base_s0 など）があるので，old_ を付けて分ける
    if os.path.isdir(path):
        return os.path.join(path, 'model'), os.path.basename(path.rstrip('/\\'))
    return path, 'old_' + os.path.basename(path)


@torch.no_grad()
def run_hh(I, dtype):
    # HH の式（陽的オイラー法）を dtype で回す。I: (B, N) -> V (B, N-1) float64 numpy（MLP3.run と同じ約束）
    I = torch.as_tensor(I).to(dtype)
    B, N = I.shape
    V, g = hh.rest_state(B, dtype)
    Vs = torch.empty(B, N - 1, dtype=torch.float64)
    for k in range(N - 1):
        V, g = V + hh.d_V(g, V, I[:, k]), g + hh.d_gates(hh.rates(V), g)
        Vs[:, k] = V.double()
    return Vs.numpy()


@torch.no_grad()
def run_kahan(model, I, v_lo=V_LO_TRAIN):
    """
    MLP3.run と同じ 1 ステップ（model.step と同じ順番）を，V・g の足し算だけ Kahan の補正和にして回す．
    MLP の計算はモデルの精度（float32 など）のまま．丸めで失われた分を c に取っておき，次の足し算で戻す:
        y = Δ - c,  t = x + y,  c = (t - x) - y,  x = t
    I: (B, N) -> V (B, N-1) float64 numpy
    """
    dt = model.dtype
    I = torch.as_tensor(I).to(dt)
    B, N = I.shape
    V, g = hh.rest_state(B, dt)
    cV, cg = torch.zeros_like(V), torch.zeros_like(g)
    Vs = torch.empty(B, N - 1, dtype=torch.float64)
    for k in range(N - 1):
        ab = model.b1(V[:, None]).clamp(min=0.0)
        dg = model.b2(torch.cat([ab, g], 1))
        dv = model.b3(torch.cat([g, V[:, None], I[:, k, None]], 1))[:, 0]
        y = dv - cV; t = V + y; cV = (t - V) - y; V = t.clamp(v_lo, 60.0)
        y = dg - cg; t = g + y; cg = (t - g) - y; g = t.clamp(0.0, 1.0)
        Vs[:, k] = V.double()
    return Vs.numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('paths', nargs='*', help='実行フォルダか旧形式の重みの前の部分')
    ap.add_argument('--all', action='store_true')
    ap.add_argument('--kahan', action='store_true',
                    help='採点済みの <tag>.json に，float32 で V・g の足し算だけ補正和にした結果（float32_kahan）を足す')
    ap.add_argument('--hh32', action='store_true', help='HH の式を float32 で回した基準も出す')
    ap.add_argument('--force', action='store_true', help='結果があってもやり直す')
    ap.add_argument('--threads', type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    os.makedirs(OUT, exist_ok=True)
    refs = {s: es.reference(s) for s in SETS}

    if a.hh32:
        f = os.path.join(OUT, '_hh_float32.json')
        res = {'tag': '_hh_float32', 'src': 'hh.py の式（陽的オイラー法）を float32 で回す'}
        for s in SETS:
            res[s] = {'float32': es.score(refs[s], run_hh(refs[s].I, torch.float32), label=f'HH float32 {s}')}
        json.dump(res, open(f, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)

    paths = list(a.paths)
    if a.all:
        paths += sorted(d for d in glob.glob('results/mlp3/m3_*') if os.path.exists(os.path.join(d, 'model_b1.pt')))
        paths += sorted(p[:-6] for p in glob.glob('results/hh_improve/m3_*_s[0-9]_b1.pt'))
    for p in paths:
        prefix, tag = prefix_of(p)
        f = os.path.join(OUT, tag + '.json')
        if a.kahan:
            res = json.load(open(f, encoding='utf-8'))
            if 'float32_kahan' in res['val'] and not a.force:
                print('スキップ（補正和で採点済み）:', f, flush=True)
                continue
            t0 = time.time()
            model = MLP3.load(prefix, torch.float32)
            for s in SETS:
                res[s]['float32_kahan'] = es.score(refs[s], run_kahan(model, refs[s].I), label=f'{tag} {s} float32_kahan')
            json.dump(res, open(f, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
            print('{} (kahan): {:.0f} s'.format(tag, time.time() - t0), flush=True)
            continue
        if os.path.exists(f) and not a.force:
            print('スキップ（採点済み）:', f, flush=True)
            continue
        t0 = time.time()
        res = {'tag': tag, 'src': p}
        for s in SETS:
            res[s] = {}
            for name, dt in DTYPES.items():
                model = MLP3.load(prefix, dt)
                res[s][name] = es.score(refs[s], model.run(refs[s].I, v_lo=V_LO_TRAIN), label=f'{tag} {s} {name}')
        json.dump(res, open(f, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
        print('{}: {:.0f} s'.format(tag, time.time() - t0), flush=True)


if __name__ == '__main__':
    main()
