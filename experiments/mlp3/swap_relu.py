# ReLU と SiLU（同じ seed の基準）のブロックを入れ替えて float32 で採点する．どのブロックが ReLU で効いているかの切り分け
# 使い方（リポジトリのルートで）: uv run python -X utf8 experiments/mlp3/swap_relu.py results/mlp3/_swap_relu/swap_s0.json 0
import sys, os, json, itertools, torch
sys.path.insert(0, 'experiments/mlp3')
import eval_sets as es
from model import MLP3, V_LO_TRAIN
torch.set_num_threads(2)
out = sys.argv[1]; seeds = [int(x) for x in sys.argv[2:]]
refs = {s: es.reference(s) for s in ('val', 'test')}
res = json.load(open(out, encoding='utf-8')) if os.path.exists(out) else {}
for sd in seeds:
    S = MLP3.load(f'results/mlp3/m3_v2f05d_h4k_b16k_s{sd}/model', torch.float32)
    R = MLP3.load(f'results/mlp3/m3_v2f05d_h4k_b16k_relu_s{sd}/model', torch.float32)
    for combo in map(tuple, ('RRS', 'SRS', 'RSS', 'SSR')):
        key = f's{sd}_{"".join(combo)}'
        if key in res or combo in (('S',)*3, ('R',)*3): continue
        m = MLP3.load(f'results/mlp3/m3_v2f05d_h4k_b16k_s{sd}/model', torch.float32)
        for i, c in enumerate(combo):
            setattr(m, f'b{i+1}', getattr(S if c == 'S' else R, f'b{i+1}'))
        res[key] = {}
        for s in ('val', 'test'):
            sc = es.score(refs[s], m.run(refs[s].I, v_lo=V_LO_TRAIN), label=f'{key} {s}')
            res[key][s] = {'n100': sc['n100'], 'gamma': sc['gamma'], 'fail': [r['name'] for r in sc['rows'] if r['match'] < 1]}
        json.dump(res, open(out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
        print(key, res[key]['val']['n100'], res[key]['test']['n100'], flush=True)
