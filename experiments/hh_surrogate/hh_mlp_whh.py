"""
Markov MLP（mm_rel）に再帰の重み W_hh を足した RNN で、「隠れ状態（記憶）が要るか」を調べる。

モデル（cell='mlpr'、Elman 型）:
    z1(t) = SiLU(W1 u(t) + W_hh z1(t-1) + b1)      u(t) = 標準化した [V, m, h, n, I]、z1 は 1 段目の出力（H=128）
    z2(t) = SiLU(W2 z1(t) + b2)
    [ΔV, Δm, Δh, Δn] = W_out z2(t) + b_out
    W_hh = 0 なら mm_rel とまったく同じ。hh_improve.py の Net を受け継ぎ、1 段目の Linear の入力を H 列ぶん広げて作る。

実験:
    sweep : 学習せずに W_hh = ε R（R の成分は N(0, 1/H)、つまり ε は再帰のおよその利得）として ε を大きくし、26 本で採点
    ft    : W_hh = 0（mm_rel と同じ出力）から閉ループで微調整し、W_hh が育つか・精度が上がるかを見る。
            対照として、W_hh のない mm_rel を同じ条件で微調整したものも回す（--ctrl）。微調整は hh_improve.train_single_cl を使う

使い方（リポジトリのルートで）:
    uv run python -X utf8 experiments/hh_surrogate/hh_mlp_whh.py check
    uv run python -X utf8 experiments/hh_surrogate/hh_mlp_whh.py sweep --eps 0 0.01 0.1
    uv run python -X utf8 experiments/hh_surrogate/hh_mlp_whh.py ft --tag whh_ft
    uv run python -X utf8 experiments/hh_surrogate/hh_mlp_whh.py ft --tag whh_ft_ctrl --ctrl
結果: results/hh_whh/（sweep_<ε>.json、ft の W_hh の推移）、微調整したモデルは results/hh_improve/<tag>.pt と .json
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hh_improve as hi   # noqa: E402

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
SRC = os.path.join(ROOT, 'results', 'hh_improve', 'mm_rel.pt')
OUT = os.path.join(ROOT, 'results', 'hh_whh')
_NETS = []   # 作った NetR（微調整中のネットの W_hh を記録するため）


class NetR(hi.Net):
    """hi.Net に cell='mlpr'（1 段目に z1(t-1) を戻す MLP）を足したもの。ほかの cell は hi.Net のまま。"""

    def __init__(self, *args, cell='rnn', **kw):
        super().__init__(*args, cell='mlp' if cell == 'mlpr' else cell, **kw)
        if cell == 'mlpr':
            self.cfg['cell'] = 'mlpr'
            l0 = self.mlp[0]
            self.mlp[0] = nn.Linear(l0.in_features + self.cfg['H'], l0.out_features)
        _NETS.append(self)

    def _step(self, u, hs):
        if self.cfg['cell'] != 'mlpr':
            return super()._step(u, hs)
        # hs = [z1(t-1), z2(t-1)] -> [z1(t), z2(t)]。読み出しは hs[-1]
        z1 = self.mlp[1](self.mlp[0](torch.cat([u, hs[0]], -1)))
        return [z1, self.mlp[2:](z1)]

    def zeros(self, B, dtype):
        if self.cfg['cell'] != 'mlpr':
            return super().zeros(B, dtype)
        return [torch.zeros(B, self.cfg['H'], dtype=dtype) for _ in range(2)]

    def whh(self):
        # W_hh (H, H) = 1 段目の重みの右側 H 列
        return self.mlp[0].weight[:, -self.cfg['H']:]


def from_mlp(src=SRC, eps=0.0, seed=0):
    """mm_rel から NetR（mlpr）を作る。W_hh = eps R、R の成分は N(0, 1/H)。float64 で返す。"""
    d = torch.load(src, weights_only=False, map_location='cpu')
    assert d['cfg']['cell'] == 'mlp'
    net = NetR(**dict(d['cfg'], cell='mlpr'))
    st = dict(d['state'])
    W1 = st['mlp.0.weight']
    H = d['cfg']['H']
    g = torch.Generator().manual_seed(seed)
    R = torch.randn(H, H, generator=g, dtype=W1.dtype, device='cpu') / H ** 0.5
    st['mlp.0.weight'] = torch.cat([W1, eps * R], 1)
    net.load_state_dict(st)
    return net.double()


def norms(net):
    W = net.whh().detach().double()
    return {'fro': float(W.norm()), 'spec': float(torch.linalg.matrix_norm(W, 2)),
            'W1_fro': float(net.mlp[0].weight[:, :-net.cfg['H']].detach().norm())}


def check(a):
    """W_hh = 0 の NetR が mm_rel と同じ V を出すか（閉ループ 100 ms、const 10 / const 7）。"""
    t = np.arange(0, 100.0, hi.DT)
    I = np.stack([np.full_like(t, 10.0), np.full_like(t, 7.0)])
    ref = hi.run_state(hi.load_net(SRC), I)
    got = hi.run_state(from_mlp(eps=0.0), I)
    print('W_hh = 0 と mm_rel の最大差: {:.2e} mV'.format(np.abs(got - ref).max()))
    got1 = hi.run_state(from_mlp(eps=0.1), I)
    print('W_hh = 0.1 R と mm_rel の最大差: {:.2e} mV（0 でないことの確認）'.format(np.abs(got1 - ref).max()))


def sweep(a):
    os.makedirs(OUT, exist_ok=True)
    for eps in a.eps:
        for seed in a.seeds:
            path = os.path.join(OUT, 'sweep_{:g}_s{}.json'.format(eps, seed))
            if os.path.exists(path):
                print('済:', path)
                continue
            net = from_mlp(eps=eps, seed=seed)
            r = hi.hb.score(lambda I: hi.run_state(net, I), 'W_hh = {:g} R (seed {})'.format(eps, seed))
            r.update(eps=eps, seed=seed, norms=norms(net))
            json.dump(r, open(path, 'w', encoding='utf-8'), ensure_ascii=False, indent=0)


def ft(a, rest):
    """
    hh_improve.train_single_cl で閉ループの微調整をする。hi.Net を NetR に差し替え、
    検証で採点するたびに W_hh の大きさを results/hh_whh/<tag>_whh.json に記録する。
    """
    os.makedirs(OUT, exist_ok=True)
    init = os.path.join(OUT, a.tag + '_init.pt')
    src = a.src or SRC
    cell0 = torch.load(src, weights_only=False, map_location='cpu')['cfg']['cell']
    if a.ctrl or cell0 == 'mlpr':
        # 対照（mm_rel をそのまま）か、すでに RNN 版のモデル（例: sp_r_scr_e01）から始める
        hi.Net = NetR
        net0 = hi.load_net(src)
    else:
        net0 = from_mlp(src, eps=0.0)
    hi.save_net(net0, init, {'from': os.path.basename(src), 'ctrl': a.ctrl})
    hi.Net = NetR          # train_single_cl と load_net が NetR を使うように
    trace = []
    score0 = hi.hb.score

    def score(run, label=None, *args, **kw):
        net = _NETS[-1]
        r = score0(run, label, *args, **kw)
        if kw.get('val'):
            row = {'label': label, 'n100': r['n100'], 'gamma': r['gamma'], 'mean': r['mean']}
            if net.cfg['cell'] == 'mlpr':
                row.update(norms(net))
                print('  ||W_hh||_F = {fro:.4f}  ||W_hh||_2 = {spec:.4f}  （||W1||_F = {W1_fro:.2f}）'.format(**row),
                      flush=True)
            trace.append(row)
            json.dump(trace, open(os.path.join(OUT, a.tag + '_whh.json'), 'w', encoding='utf-8'),
                      ensure_ascii=False, indent=0)
        return r
    hi.hb.score = score
    # --cell は最初に作るネットの種類。すぐに --init のモデル（cfg に cell='mlpr' を含む）で置き換わるので mlp でよい
    sys.argv = ['hh_improve.py', 'single_cl', '--tag', a.tag, '--state', '--cell', 'mlp', '--H', '128', '--layers', '2',
                '--init', init, '--pre-iters', '0', '--iters', str(a.iters), '--lr', str(a.lr),
                '--alpha-iters', '1', '--eval-every', str(a.eval_every), '--threads', str(a.threads),
                '--device', a.device, '--seed', str(a.seed)] + rest
    hi.main()


def new_net(cell, H=128, layers=2, act='silu'):
    """0 から学習する NetR。標準化は train_single_cl と同じく教師の軌道 32 本 × 200 ms から決める。"""
    rng = np.random.default_rng(12345)
    I0 = hi.gen_current(32, 20000, rng)
    V0, G0 = hi.hh_sim(I0)
    X0 = torch.cat([V0[:, :-1, None], G0[:, :-1], I0[..., None]], -1)
    net = NetR(5, H, layers, 4, cell=cell, act=act)
    net.set_scalers(X0.reshape(-1, 5).float(), hi.exact_step(X0).reshape(-1, 4).float())
    return net


def pre(a):
    """
    系列版の摂動事前学習（mm_rel の事前学習を、隠れ状態を持つモデルに広げたもの）。
      1. 教師の軌道の在庫（bank 本 × ep_ms）から、長さ L の窓を batch 本切り出す
      2. 状態 [V, m, h, n] にずれを足す。半分の系列に、系列全体で一定のずれ（V: sv mV、ゲート: sg）と、
         毎ステップの小さな雑音（その 1/4）を足す（閉ループでじわじわずれた状態を模す）
      3. ずれた状態の系列を入力に、隠れ状態を 0 から流してモデルを回す（教師強制。予測は戻さない）
      4. 最初の burn ステップを除いた各ステップで、ずれた状態での HH の正しい 1 ステップに合わせる
         （ΔV は |ΔV| で割った相対誤差の Huber、下限 rel mV。ゲートは標準化した 2 乗誤差。mm_rel と同じ）
    --init mm_rel: mm_rel の重みから始める（mlpr なら W_hh = eps0 R）。--init scratch: 0 から
    検証の 17 本で eval_every ごとに採点し、最良を results/hh_improve/<tag>.pt に保存。最後に 26 本で採点する。
    """
    import time
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    if a.init == 'mm_rel':
        # --src を付けると、mm_rel の代わりにその Markov MLP（例: r9_mlp_v2f05d_s0.pt）から始める
        src = a.src or SRC
        net = from_mlp(src=src, eps=a.eps0, seed=a.seed) if a.cell == 'mlpr' else hi.load_net(src)
        net = net.float()
    else:
        net = new_net(a.cell, a.H, a.layers, a.act)
    # ゲートの損失の重み（1/σ_Δg）。--no-std でも損失の重みは変えず，モデルの入出力の標準化だけを外す
    gsc = net.os_[1:].clone().float()
    if a.no_std:
        # 入力 [V, m, h, n, I] も出力 [ΔV, Δm, Δh, Δn] も物理単位のまま NN に通す（平均 0，標準偏差 1 にする）
        assert a.init == 'scratch', '--no-std は 0 から学習するときだけ'
        with torch.no_grad():
            net.im.zero_(); net.is_.fill_(1.0); net.om.zero_(); net.os_.fill_(1.0)
    if a.cell == 'mlpr' and a.init == 'scratch' and a.eps0 >= 0:
        with torch.no_grad():   # 0 からのとき W_hh の初期値を eps0 R にそろえる（既定の一様乱数を使わない）
            H = a.H
            R = torch.randn(H, H, generator=torch.Generator().manual_seed(a.seed), device='cpu') / H ** 0.5
            net.mlp[0].weight[:, -H:] = a.eps0 * R.to(net.mlp[0].weight.device)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(hi.OUT_DIR, a.tag + '.pt')
    log = {'args': vars(a), 'loss': [], 'eval': []}
    best = (-1, -1.0, 0)
    t0 = time.time()

    def evaluate(it):
        nonlocal best
        net.double()
        r = hi.hb.score(lambda I_: hi.run_state(net, I_), '{} it {} val'.format(a.tag, it), val=True)
        net.float()
        if a.kept:
            r = score17(r)
        row = {'it': it, 'n100': r['n100'], 'mean': r['mean'], 'gamma': r['gamma']}
        if net.cfg['cell'] == 'mlpr':
            row.update(norms(net))
            print('  ||W_hh||_F = {fro:.4f}  ||W_hh||_2 = {spec:.4f}'.format(**row), flush=True)
        log['eval'].append(row)
        if (r['n100'], r['mean']) > best[:2]:
            best = (r['n100'], r['mean'], it)
            hi.save_net(net, path, {'it': it})

    N = int(a.ep_ms / hi.DT)
    Nh = int(a.hard_ms / hi.DT)
    nb_h = int(round(a.batch * a.hard_frac)) if a.hard > 0 else 0   # 1 バッチのうち苦手な電流から取る窓の本数
    ar = torch.arange(a.L, device=hi.DEV)[None, :]
    part_sum = []                            # 損失の内訳（ΔV，ゲート）。500 回ごとに平均して残す

    def windows(X_, n_, N_):
        # 在庫 X_ (本数, N_, 5) から長さ L の窓を n_ 本、ランダムな位置で切り出す -> (n_, L, 5)
        b_ = torch.from_numpy(rng.integers(0, X_.shape[0], size=n_)).to(hi.DEV)
        s_ = torch.from_numpy(rng.integers(0, N_ - a.L, size=n_)).to(hi.DEV)
        return X_[b_[:, None], s_[:, None] + ar].clone()

    def teacher(I_, chunk=1024):
        # 電流 I_ (本数, N_) の HH の軌道 (本数, N_, 5) float32．メモリを抑えるため chunk 本ずつ回して詰める
        X_ = torch.empty(*I_.shape, 5, dtype=torch.float32, device=hi.DEV)
        for c in range(0, I_.shape[0], chunk):
            V_, G_ = hi.hh_sim(I_[c:c + chunk])
            X_[c:c + chunk, :, 0], X_[c:c + chunk, :, 1:4], X_[c:c + chunk, :, 4] = V_[:, :-1], G_[:, :-1], I_[c:c + chunk]
            del V_, G_
        return X_

    Xd = []                                  # DAgger の在庫: (本数, Nd, 5) float32 のリスト
    Nd = int(a.dagger_ms / hi.DT)

    def dagger_round(it):
        # 今のモデルを，出力を状態に戻して回し，通った状態の系列を在庫に足す．正解は学習のたびに exact_step で計算する
        nh = a.dagger_n // 2
        I_ = torch.cat([hi.gen_current(a.dagger_n - nh, Nd, rng), hi.gen_hard_set(nh, Nd, rng, a.hard_set)])
        Xd.append(hi.rollout_states(net, I_, 1).reshape(a.dagger_n, Nd, 5).float())
        while sum(x.shape[0] for x in Xd) > a.dagger_cap:                        # 古いものから捨てる
            Xd.pop(0)
        print('  DAgger it {}: {} 本を追加（在庫 {} 本）  ({:.0f} s)'.format(
            it, a.dagger_n, sum(x.shape[0] for x in Xd), time.time() - t0), flush=True)

    evaluate(0)
    for it in range(a.iters):
        if a.dagger_every > 0 and it >= a.dagger_start and (it - a.dagger_start) % a.dagger_every == 0:
            dagger_round(it)
        if it % a.bank_every == 0:
            X = teacher(hi.gen_current(a.bank, N, rng))                        # (bank, N, 5)
            if nb_h > 0:
                # 苦手な電流（A・C の第 9 ラウンドと同じ gen_hard_v2 など）の軌道の在庫 (hard, Nh, 5)
                Xh = None
                Xh = teacher(hi.gen_hard_set(a.hard, Nh, rng, a.hard_set))
        for gr in opt.param_groups:
            gr['lr'] = hi.lr_at(it, a.iters, a.lr)
        nb_d = int(round(a.batch * a.dagger_frac)) if Xd else 0                 # DAgger の在庫から取る窓の本数
        nb_hh = int(round((a.batch - nb_d) * a.hard_frac)) if a.hard > 0 else 0  # 残りのうち苦手な電流から
        x = windows(X, a.batch - nb_d - nb_hh, N)                               # (batch, L, 5)
        if nb_hh > 0:
            x = torch.cat([x, windows(Xh, nb_hh, Nh)])
        if nb_d > 0:
            # 在庫の各回から，本数に比例して取る（在庫を 1 つのテンソルにつなぐとメモリが 2 倍要るので，回を選んでから窓を切る）
            c_ = np.bincount(rng.integers(0, len(Xd), size=nb_d), minlength=len(Xd))
            x = torch.cat([x] + [windows(xd, int(c), Nd) for xd, c in zip(Xd, c_) if c > 0])
        x = x.double()
        mask = (torch.rand(a.batch, 1, 1, dtype=x.dtype) < 0.5).to(x.dtype)
        off_v = a.sv * torch.randn(a.batch, 1, 1, dtype=x.dtype)
        off_g = a.sg * torch.randn(a.batch, 1, 3, dtype=x.dtype)
        x[..., :1] += mask * (off_v + 0.25 * a.sv * torch.randn(a.batch, a.L, 1, dtype=x.dtype))
        x[..., 1:4] = (x[..., 1:4] + mask * (off_g + 0.25 * a.sg * torch.randn(a.batch, a.L, 3, dtype=x.dtype))).clamp(0, 1)
        yt = hi.exact_step(x).float()                                           # (batch, L, 4)
        xf = x.float()
        hs = net.zeros(a.batch, torch.float32)
        ys = []
        for k in range(a.L):
            y, hs, _ = hi.state_step(net, xf[:, k], hs)
            ys.append(y)
        y = torch.stack(ys, 1)[:, a.burn:]
        t_ = yt[:, a.burn:]
        e0 = (y[..., 0] - t_[..., 0]) / t_[..., 0].abs().clamp(min=a.rel)
        l_v = nn.functional.huber_loss(e0, torch.zeros_like(e0), delta=1.0)
        l_g = (((y[..., 1:] - t_[..., 1:]) / gsc) ** 2).mean()
        loss = l_v + l_g
        part_sum.append(torch.stack((l_v, l_g)).detach())
        if a.whh_pen > 0 and net.cfg['cell'] == 'mlpr':
            loss = loss + a.whh_pen * net.whh().pow(2).sum()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        log['loss'].append(loss.item())
        if not np.isfinite(log['loss'][-1]):     # 発散したらそこで止める
            raise FloatingPointError('it {} で損失が非有限値になった'.format(it + 1))
        if (it + 1) % 500 == 0:
            log.setdefault('loss_parts', []).append((it + 1, *torch.stack(part_sum).mean(0).tolist()))
            part_sum.clear()
            extra = '  ||W_hh||_F {:.4f}'.format(norms(net)['fro']) if net.cfg['cell'] == 'mlpr' else ''
            print('it {:6d} loss {:.3e}{}  ({:.0f} s)'.format(it + 1, np.mean(log['loss'][-500:]), extra,
                                                              time.time() - t0), flush=True)
        if (it + 1) % a.eval_every == 0 or it + 1 == a.iters:
            evaluate(it + 1)
    hi.Net = NetR
    net = hi.load_net(path)
    log['best'] = best
    log['test'] = hi.hb.score(lambda I_: hi.run_state(net, I_), '{} (val best it {})'.format(a.tag, best[2]))
    if net.cfg['cell'] == 'mlpr':
        log['test_norms'] = norms(net)
    log['sec'] = time.time() - t0
    json.dump(log, open(os.path.join(hi.OUT_DIR, a.tag + '.json'), 'w', encoding='utf-8'),
              ensure_ascii=False, indent=0)
    if a.kept:
        print_test17(a.tag, log['test'])
        state_outputs(net, a.tag, log['loss_parts'], log['eval'], 'RNN 1 個' if net.cfg['cell'] == 'mlpr' else 'MLP 1 個')


def score17(r):
    # 採点の結果 r（hh_bench.score）から，ランプと正弦波を除いた検証 17 本（テストなら 21 本）の集計を作る
    k = [x for x in r['rows'] if _kept(x['name'])]
    r = {'n': len(k), 'n100': int(sum(x['match'] == 1.0 for x in k)), 'mean': float(np.mean([x['match'] for x in k])),
         'gamma': float(np.mean([x['gamma'] for x in k]))}
    print('  ランプ・sin を除く: {n100}/{n}  平均 {mean:.3f}  Γ {gamma:.3f}'.format(**r), flush=True)
    return r


def print_test17(tag, r):
    k = [x for x in r['rows'] if _kept(x['name'])]
    print('[{} (best) test] ランプ・sin を除く 100%: {}/{}  平均 {:.3f}  Γ {:.3f}'.format(
        tag, sum(x['match'] == 1.0 for x in k), len(k), np.mean([x['match'] for x in k]),
        np.mean([x['gamma'] for x in k])), flush=True)


def mlp1(argv):
    """
    MLP 1 個（全部の変数を戻す）の学習．hh_improve.py の single_cl --state --cell mlp をそのまま呼び，
    終わったら検証・テストの応答と損失の図を残す（12/11）．argv: single_cl に渡す引数（--kept を付けること）
    """
    tag = argv[argv.index('--tag') + 1]
    sys.argv = ['hh_improve.py', 'single_cl'] + argv
    hi.main()
    log = json.load(open(os.path.join(hi.OUT_DIR, tag + '.json'), encoding='utf-8'))
    print_test17(tag, log['test'])
    net = hi.load_net(os.path.join(hi.OUT_DIR, tag + '.pt'))
    state_outputs(net, tag, log['loss_parts'], log['eval17'], 'MLP 1 個')


def run_state_rec(net, I_np, rest_ms=20.0):
    # hh_improve.run_state と同じ計算で，ゲートも返す．V: (B, N-1)，G: (B, N-1, 3)（k+1 ステップ目の値）
    B, N = I_np.shape
    I = torch.from_numpy(I_np).to(hi.DEV)
    hs = net.zeros(B, torch.float64)
    V = torch.full((B,), hi.H_.V_REST, dtype=torch.float64)
    g = torch.tensor(hi.H_.steady_state_gates(hi.H_.V_REST), dtype=torch.float64).repeat(B, 1)
    out = torch.empty(B, N - 1, 4, dtype=torch.float32)
    with torch.no_grad():
        for _ in range(int(rest_ms / hi.DT)):
            _, hs, _ = hi.state_step(net, torch.cat([V[:, None], g, torch.zeros(B, 1, dtype=torch.float64)], 1), hs)
        for k in range(N - 1):
            y, hs, _ = hi.state_step(net, torch.cat([V[:, None], g, I[:, k, None]], 1), hs)
            V = hi.ct.clamp(V + y[:, 0], -100.0, 60.0, 'V')
            g = hi.ct.clamp(g + y[:, 1:], 0.0, 1.0, 'gate')
            out[:, k, 0] = V
            out[:, k, 1:] = g
    out = out.cpu().numpy()
    return out[..., 0], out[..., 1:]


def state_outputs(net, tag, loss_parts, evals, label):
    """
    入力 [V, m, h, n, I]・出力 [ΔV, Δm, Δh, Δn] の型の結果を数値と図で残す（results/hh_whh/state/<tag>/）
      loss.csv，loss.png     : 損失（ΔV の相対誤差，ゲート，合計．500 回ごとの平均）と，検証（ランプ・sin を除く 17 本）の推移
      val_history.csv
      responses_<set>.npz    : 検証 32 本・テスト 26 本の I，V，ゲート（HH と予測．電流をつないだ配列と区切り offsets）
      score_<set>.json       : 採点（電流ごとのゲートの RMSE も）
      figs/<set>/<番号>_<名前>_{V,gates}.png : 黒 = HH，橙 = 予測．縦軸は全電流で共通（experiments/mlp3/outputs.py と同じ）
    α β は出さない型なので，α β の図はない
    loss_parts: [(回数, ΔV の項, ゲートの項)]，evals: [{'it', 'n100', 'mean', 'gamma'}]
    """
    import csv
    import re
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.family'] = ['Yu Gothic', 'Meiryo', 'MS Gothic', 'Noto Sans CJK JP', 'IPAexGothic', 'DejaVu Sans']
    V_LIM, I_LIM = (-90.0, 75.0), (-10.0, 45.0)
    run_dir = os.path.join(OUT, 'state', tag)
    os.makedirs(run_dir, exist_ok=True)
    L = np.array(loss_parts, dtype=float).reshape(-1, 3)
    with open(os.path.join(run_dir, 'loss.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['it', 'loss_dV', 'loss_gate', 'loss_total'])
        w.writerows([*r, r[1] + r[2]] for r in L.tolist())
    with open(os.path.join(run_dir, 'val_history.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['it', 'n100_17', 'mean_match_17', 'gamma_17'])
        w.writerows([e['it'], e['n100'], e['mean'], e['gamma']] for e in evals)
    fig, ax = plt.subplots(2, 1, figsize=(8, 6), sharex=True, constrained_layout=True)
    if len(L):
        ax[0].semilogy(L[:, 0], L[:, 1], label='ΔV の相対誤差（Huber）')
        ax[0].semilogy(L[:, 0], L[:, 2], label='ゲート（Δm, Δh, Δn）')
        ax[0].semilogy(L[:, 0], L[:, 1] + L[:, 2], 'k', lw=1, label='合計')
    ax[0].set_ylabel('学習の損失')
    ax[0].legend(fontsize=8)
    ax[1].plot([e['it'] for e in evals], [e['gamma'] for e in evals], 'o-', label='検証 17 本の平均 Γ')
    ax[1].plot([e['it'] for e in evals], [e['mean'] for e in evals], 's--', label='検証 17 本の平均一致率')
    ax[1].set_ylim(0.0, 1.05)
    ax[1].set_xlabel('学習の回数')
    ax[1].legend(fontsize=8, loc='lower right')
    fig.savefig(os.path.join(run_dir, 'loss.png'), dpi=120)
    plt.close(fig)
    net = net.double()
    for set_name, val in (('val', True), ('test', False)):
        names, I, Vt, lens = hi.hb.reference(val)
        Vp, Gp = run_state_rec(net, I)
        res = hi.hb.score(lambda _: Vp, None, val=val)
        Gt = hi.hh_sim(torch.from_numpy(I).to(hi.DEV))[1][:, 1:I.shape[1]].float().cpu().numpy()     # (B, N-1, 3)
        n_ = [len(v) for v in Vt]                                                # 各電流の点数（= lens - 1）
        cut = lambda x: np.concatenate([x[i, :n_[i]] for i in range(len(names))]).astype(np.float32)
        np.savez_compressed(os.path.join(run_dir, 'responses_{}.npz'.format(set_name)), names=np.array(names),
                            offsets=np.concatenate([[0], np.cumsum(n_)]), dt=hi.DT, I=cut(I), V_true=np.concatenate(Vt).astype(np.float32),
                            V_pred=cut(Vp), g_true=cut(Gt), g_pred=cut(Gp))
        out = os.path.join(run_dir, 'figs', set_name)
        os.makedirs(out, exist_ok=True)
        for i, (name, row) in enumerate(zip(names, res['rows'])):
            n = n_[i]
            row['rmse_gate'] = np.sqrt(np.mean((Gp[i, :n] - Gt[i, :n]) ** 2, 0)).tolist()
            st = max(1, -(-n // 200_000))
            t = (np.arange(n)[::st] + 1) * hi.DT
            base = os.path.join(out, '{:02d}_{}'.format(i, re.sub(r'[^0-9A-Za-z.+\-]+', '_', name).strip('_')))
            title = '{}（スパイク 正解 {} / 予測 {}、一致率 {:.2f}、Γ {:.3f}）'.format(name, *row['spikes'], row['match'], row['gamma'])
            fig, ax = plt.subplots(2, 1, figsize=(10, 4.5), sharex=True, height_ratios=[1, 2.5], constrained_layout=True)
            ax[0].plot(t, I[i, :n][::st], 'k', lw=0.8)
            ax[0].set_ylim(*I_LIM)
            ax[0].set_ylabel('I [µA/cm²]')
            ax[1].plot(t, Vt[i][::st], color='black', lw=0.8, label='HH')
            ax[1].plot(t, Vp[i, :n][::st], color='#eb6834', lw=0.8, ls='--', label=label)
            ax[1].set_ylim(*V_LIM)
            ax[1].set_ylabel('V [mV]')
            ax[1].set_xlabel('時刻 [ms]')
            ax[1].legend(fontsize=8, loc='upper right')
            ax[1].text(0.01, 0.03, 'RMSE {:.2f} mV'.format(row['rmse']), transform=ax[1].transAxes, fontsize=8)
            ax[0].set_title(title, fontsize=9)
            fig.savefig(base + '_V.png', dpi=110)
            plt.close(fig)
            fig, ax = plt.subplots(3, 1, figsize=(10, 5.5), sharex=True, constrained_layout=True)
            for j, gname in enumerate('mhn'):
                ax[j].plot(t, Gt[i, :n, j][::st], color='black', lw=0.8, label='HH')
                ax[j].plot(t, Gp[i, :n, j][::st], color='#eb6834', lw=0.8, ls='--', label=label)
                ax[j].set_ylim(-0.05, 1.05)
                ax[j].set_yticks([0, 0.5, 1])
                ax[j].set_ylabel(gname)
                ax[j].text(0.01, 0.82, 'RMSE {:.4f}'.format(row['rmse_gate'][j]), transform=ax[j].transAxes, fontsize=8)
            ax[0].legend(fontsize=8, loc='upper right')
            ax[0].set_title(title, fontsize=9)
            ax[-1].set_xlabel('時刻 [ms]')
            fig.savefig(base + '_gates.png', dpi=110)
            plt.close(fig)
        json.dump(res, open(os.path.join(run_dir, 'score_{}.json'.format(set_name)), 'w', encoding='utf-8'),
                  ensure_ascii=False, indent=0)


def _kept(name):
    # 採点・モデル選びに使う電流か（ランプと正弦波を外す。experiments/mlp3/eval_sets.kept と同じ）
    n = name[2:] if name.startswith('v ') else name
    return 'ramp' not in n and not n.startswith('sin ')


def run_iv(net, I_np, rest_ms=20.0):
    """
    入力 I だけ・出力 ΔV だけの RNN（iv）で V を作る。I_np: (B, N) -> V: (B, N-1)（run_state と同じ約束）
    V は NN に入れない。V(t+1) = V(t) + ΔV(t)，V(0) = 静止電位．最初に rest_ms だけ I = 0 を入れる
    学習と同じく，休みの間の ΔV も V に足す．V の上下限は記録する値にだけ掛け，足し合わせには掛けない（学習と同じ）
    """
    B, N = I_np.shape
    I = torch.from_numpy(I_np).to(hi.DEV).to(net.im.dtype)
    hs = net.zeros(B, net.im.dtype)
    V = torch.full((B,), hi.H_.V_REST, dtype=torch.float64)
    out = torch.empty(B, N - 1, dtype=torch.float64)
    u0 = ((torch.zeros(B, 1, dtype=net.im.dtype) - net.im) / net.is_)
    with torch.no_grad():
        for _ in range(int(rest_ms / hi.DT)):
            hs = net._step(u0, hs)
            V = V + (net.out(hs[-1]) * net.os_ + net.om)[:, 0].double()
        for k in range(N - 1):
            hs = net._step((I[:, k, None] - net.im) / net.is_, hs)
            dv = net.out(hs[-1]) * net.os_ + net.om
            V = V + dv[:, 0].double()
            out[:, k] = V.clamp(-100.0, 60.0)
    return out.cpu().numpy()


def roll_vi(net, I):
    """
    入力 [V, I]・出力 ΔV の RNN（vi）を，出力を V に足して NN に戻しながら回す．
    I: (B, L) torch（DEV）-> Vin: (B, L+1) float64．Vin[:, k] が k ステップ目の入力の V，Vin[:, 0] = 静止電位
    V の足し算と保持は float64（半精度・float32 の丸めで小さな ΔV が消えないように）．V は [-100, 60] mV に制限
    """
    B, L = I.shape
    dt_ = net.im.dtype
    hs = net.zeros(B, dt_)
    V = torch.full((B,), hi.H_.V_REST, dtype=torch.float64)
    Vin = torch.empty(B, L + 1, dtype=torch.float64)
    Vin[:, 0] = V
    with torch.no_grad():
        for k in range(L):
            x = torch.stack([V.to(dt_), I[:, k].to(dt_)], 1)
            hs = net._step((x - net.im) / net.is_, hs)
            dv = (net.out(hs[-1]) * net.os_ + net.om)[:, 0]
            V = (V + dv.double()).clamp(-100.0, 60.0)
            Vin[:, k + 1] = V
    return Vin


def run_vi(net, I_np, rest_ms=20.0):
    # vi で V を作る（run_iv と同じ約束）。最初に rest_ms だけ I = 0 を入れ，V も戻しながら回す
    B, N = I_np.shape
    R = int(rest_ms / hi.DT)
    I = torch.from_numpy(I_np).to(hi.DEV).double()
    I = torch.cat([torch.zeros(B, R, dtype=I.dtype), I[:, :N - 1]], 1)
    return roll_vi(net, I)[:, R + 1:].cpu().numpy()


def run_io(net, I_np):
    return run_vi(net, I_np) if net.cfg['d_in'] == 2 else run_iv(net, I_np)


def expert_dv(I, Vin):
    """
    DAgger の正解．HH の V を Vin に固定したまま（電圧固定），ゲートだけを HH の式で進め，
    各時刻の状態 (Vin(k), g(k), I(k)) での HH の 1 ステップの ΔV を返す．
    I: (B, L)，Vin: (B, ≥L) -> ΔV*: (B, L) float64．Vin が HH 自身の軌道なら V(k+1) - V(k) と一致する
    """
    B, L = I.shape
    g = torch.tensor(hi.H_.steady_state_gates(hi.H_.V_REST), dtype=torch.float64).repeat(B, 1)
    out = torch.empty(B, L, dtype=torch.float64)
    I = I.double()
    for k in range(L):
        V = Vin[:, k].double()
        out[:, k] = hi.d_V(g, V, I[:, k])
        g = (g + hi.d_gates(hi.rates(V), g)).clamp(0.0, 1.0)
    return out


def iv(a):
    """
    入力 I だけ・出力 ΔV だけの RNN 1 個（cell='mlpr'，活性化関数は --act）。V もゲートも NN に入れず，隠れ状態 z1 が持つ。
      z1(t) = act(W1 u(t) + W_hh z1(t-1) + b1)，u(t) = 標準化した I(t)
      z2(t) = act(W2 z1(t) + b2)，ΔV(t) = 標準化を戻した W_out z2(t) + b_out，V(t+1) = V(t) + ΔV(t)
    出力を NN に戻さないので，学習と評価の回し方は同じ（教師強制と「戻して回す」の区別がない）。
    学習（truncated BPTT）:
      1. 静止状態から HH を回した軌道の在庫を作る（通常の電流 bank 本 + 苦手な電流 hard 本，各 rest 20 ms + ep_ms）
      2. batch 本の軌道を選び，隠れ状態 0・V = 静止電位から seg ステップずつ流す。区切りごとに 1 回更新し，
         隠れ状態と累積した V は次の区切りへ（勾配は切って）引き継ぐ
      3. 損失 = ΔV の相対誤差の Huber（下限 rel mV．Markov MLP と同じ）
               + v_lam × 累積した V の誤差の Huber（尺度 vs mV）
    検証 32 本で eval_every ごとに採点し，最良を results/hh_improve/<tag>.pt に保存．最後にテスト 26 本で採点する

    --io vi（12/11）: 入力を標準化した [V, I]，出力を ΔV にする．シミュレーションでは V(t+1) = V(t) + ΔV(t) を NN に戻す
      （roll_vi．V の足し算と保持は float64）．ゲートは NN に入れず隠れ状態が持つ．損失は ΔV の相対誤差だけ
      教師強制: 入力の V は HH の V，正解は HH の ΔV
      DAgger（--dagger-every > 0）: dagger_start 回目から dagger_every 回ごとに，今のモデルを戻して回した V の系列を作り，
        正解を「HH の V をその系列に固定し，ゲートだけ HH の式で進めたとき」の各時刻の ΔV にして在庫に足す（expert_dv）．
        バッチの dagger_frac を在庫から取る
    """
    import time
    assert a.seg > 0 and a.batch > 0, '--seg と --batch は正の整数'
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    R = int(20.0 / hi.DT)                       # 評価と同じ，最初の 20 ms は I = 0
    N = R + int(a.ep_ms / hi.DT)
    nb_h = int(round(a.batch * a.hard_frac)) if a.hard > 0 else 0

    def make_bank():
        I_ = hi.gen_current(a.bank, N - R, rng)
        if a.hard > 0:
            I_ = torch.cat([I_, hi.gen_hard_set(a.hard, N - R, rng, a.hard_set)])
        I_ = torch.cat([torch.zeros(I_.shape[0], R, dtype=I_.dtype), I_], 1)      # (本数, N)
        V_, _ = hi.hh_sim(I_)                                                    # (本数, N+1)
        return I_.float(), V_.float()

    vi = a.io == 'vi'
    bI, bV = make_bank()
    net = NetR(2 if vi else 1, a.H, a.layers, 1, cell='mlpr', act=a.act)
    if vi:
        net.set_scalers(torch.stack([bV[:, :-1], bI], -1).reshape(-1, 2), (bV[:, 1:] - bV[:, :-1]).reshape(-1, 1))
    else:
        net.set_scalers(bI.reshape(-1, 1), (bV[:, 1:] - bV[:, :-1]).reshape(-1, 1))
    if a.no_std:
        # 入力 I も出力 ΔV も物理単位のまま NN に通す（損失は ΔV の相対誤差と V の誤差なので，重みは変わらない）
        with torch.no_grad():
            net.im.zero_(); net.is_.fill_(1.0); net.om.zero_(); net.os_.fill_(1.0)
    with torch.no_grad():
        H = a.H
        W = net.mlp[0].weight
        if a.whh_init == 'eye':                                                  # IRNN（Le ら 2015）: W_hh = eps0 I
            W[:, -H:] = a.eps0 * torch.eye(H, device=W.device)
        else:
            Rm = torch.randn(H, H, generator=torch.Generator().manual_seed(a.seed), device='cpu') / H ** 0.5
            W[:, -H:] = a.eps0 * Rm.to(W.device)
    net = net.float()
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(hi.OUT_DIR, a.tag + '.pt')
    log = {'args': vars(a), 'loss': [], 'eval': []}
    best = (-1, -1.0, 0)
    t0 = time.time()

    def evaluate(it):
        nonlocal best
        net.double()
        r = hi.hb.score(lambda I_: run_io(net, I_), '{} it {} val'.format(a.tag, it), val=True)
        net.float()
        # 選ぶのはランプと正弦波を除いた検証 17 本で（12/10）
        k = [x for x in r['rows'] if _kept(x['name'])]
        r = {'n100': int(sum(x['match'] == 1.0 for x in k)), 'mean': float(np.mean([x['match'] for x in k])),
             'gamma': float(np.mean([x['gamma'] for x in k]))}
        print('  ランプ・sin を除く検証: {}/{}  平均 {:.3f}  Γ {:.3f}'.format(r['n100'], len(k), r['mean'], r['gamma']),
              flush=True)
        row = {'it': it, 'n100': r['n100'], 'mean': r['mean'], 'gamma': r['gamma']}
        row.update(norms(net))
        print('  ||W_hh||_F = {fro:.4f}  ||W_hh||_2 = {spec:.4f}'.format(**row), flush=True)
        log['eval'].append(row)
        if (r['n100'], r['mean']) > best[:2]:
            best = (r['n100'], r['mean'], it)
            hi.save_net(net, path, {'it': it, 'io': 'iv'})
        json.dump(log, open(os.path.join(hi.OUT_DIR, a.tag + '.json'), 'w', encoding='utf-8'),
                  ensure_ascii=False, indent=0)

    # vi の DAgger の在庫: 今のモデルを戻して回した V の系列（入力）と，電圧固定の HH での正しい ΔV（正解）
    dI, dVin, dT = [], [], []

    def dagger_round(it):
        n_h = int(round(a.dagger_n * a.hard_frac)) if a.hard > 0 else 0
        I_ = hi.gen_current(a.dagger_n - n_h, N - R, rng)
        if n_h:
            I_ = torch.cat([I_, hi.gen_hard_set(n_h, N - R, rng, a.hard_set)])
        I_ = torch.cat([torch.zeros(I_.shape[0], R, dtype=I_.dtype), I_], 1).to(hi.DEV)
        Vin = roll_vi(net, I_.float())[:, :N]                                    # (本数, N)
        T = expert_dv(I_, Vin)
        Vhh, _ = hi.hh_sim(I_)
        rmse = float(((Vin - Vhh[:, :N]) ** 2).mean().sqrt())
        pin = float(((Vin <= -99.9) | (Vin >= 59.9)).double().mean())
        dI.append(I_.float()); dVin.append(Vin.float()); dT.append(T.float())
        while sum(x.shape[0] for x in dI) > a.dagger_cap:                        # 古いものから捨てる
            dI.pop(0); dVin.pop(0); dT.pop(0)
        print('  DAgger it {}: {} 本を追加（在庫 {} 本）．戻して回した V と HH の RMSE {:.2f} mV，上下限に張り付いた割合 {:.3f}'.format(
            it, I_.shape[0], sum(x.shape[0] for x in dI), rmse, pin), flush=True)
        log.setdefault('dagger', []).append({'it': it, 'rmse': rmse, 'pinned': pin})

    evaluate(0)
    it = 0
    while it < a.iters:
        # batch 本の軌道を選ぶ（nb_h 本は苦手な電流から）．vi では nb_d 本を DAgger の在庫から
        nb_d = int(round(a.batch * a.dagger_frac)) if (vi and dI) else 0
        nb_n = a.batch - nb_d
        nb_hh = min(nb_h, nb_n)
        n_norm = bI.shape[0] - (a.hard if a.hard > 0 else 0)
        idx = np.concatenate([rng.integers(0, n_norm, size=nb_n - nb_hh),
                              rng.integers(n_norm, bI.shape[0], size=nb_hh)])
        idx = torch.from_numpy(idx).to(hi.DEV)
        I_b, V_b = bI[idx], bV[idx]
        dV_b = V_b[:, 1:] - V_b[:, :-1]                                           # (batch, N)
        Vin_b = V_b[:, :-1]
        if nb_d:
            cI, cV, cT = torch.cat(dI), torch.cat(dVin), torch.cat(dT)
            j = torch.from_numpy(rng.integers(0, cI.shape[0], size=nb_d)).to(hi.DEV)
            I_b = torch.cat([I_b, cI[j]])
            Vin_b = torch.cat([Vin_b, cV[j]])
            dV_b = torch.cat([dV_b, cT[j]])
        hs = net.zeros(a.batch, torch.float32)
        Vh = V_b[:, 0].clone()
        for c in range(0, N, a.seg):
            if it >= a.iters:
                break
            for gr in opt.param_groups:
                gr['lr'] = hi.lr_at(it, a.iters, a.lr)
            if vi:
                x = torch.stack([Vin_b[:, c:c + a.seg], I_b[:, c:c + a.seg]], -1)
                u = (x - net.im) / net.is_
            else:
                u = (I_b[:, c:c + a.seg, None] - net.im) / net.is_
            ys = []
            for k in range(u.shape[1]):
                hs = net._step(u[:, k], hs)
                ys.append(net.out(hs[-1]))
            dv = (torch.stack(ys, 1) * net.os_ + net.om)[..., 0]                   # (batch, seg)
            t_ = dV_b[:, c:c + a.seg]
            e0 = (dv - t_) / t_.abs().clamp(min=a.rel)
            l_dv = nn.functional.huber_loss(e0, torch.zeros_like(e0), delta=1.0)
            if vi:
                # vi は V を入力に入れる（教師強制か DAgger の V）ので，累積した V の項は使わない
                Vc = Vh[:, None].expand(-1, dv.shape[1])
                l_v = torch.zeros((), device=dv.device)
            else:
                Vc = Vh[:, None] + torch.cumsum(dv, 1)                             # 累積した V
                ev = (Vc - V_b[:, c + 1:c + 1 + dv.shape[1]]) / a.vs
                l_v = nn.functional.huber_loss(ev, torch.zeros_like(ev), delta=1.0)   # v_lam = 0 でも記録はする
            loss = l_dv + a.v_lam * l_v
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            hs = [h.detach() for h in hs]
            Vh = Vc[:, -1].detach()
            log['loss'].append(loss.item())
            log.setdefault('loss_parts', []).append((l_dv.item(), l_v.item()))
            it += 1
            if it % 500 == 0:
                print('it {:6d} loss {:.3e}  ||W_hh||_F {:.4f}  ({:.0f} s)'.format(
                    it, np.mean(log['loss'][-500:]), norms(net)['fro'], time.time() - t0), flush=True)
            if it % a.eval_every == 0 or it == a.iters:
                evaluate(it)
            if it % a.bank_every == 0:
                bI, bV = make_bank()
            if vi and a.dagger_every > 0 and it >= a.dagger_start and it % a.dagger_every == 0 and it < a.iters:
                dagger_round(it)
    hi.Net = NetR
    net = hi.load_net(path)
    log['best'] = best
    log['test'] = hi.hb.score(lambda I_: run_io(net, I_), '{} (val best it {})'.format(a.tag, best[2]))
    log['test_norms'] = norms(net)
    log['sec'] = time.time() - t0
    json.dump(log, open(os.path.join(hi.OUT_DIR, a.tag + '.json'), 'w', encoding='utf-8'),
              ensure_ascii=False, indent=0)
    iv_outputs(net, a, log)


def iv_outputs(net, a, log):
    """
    iv の結果を数値と図で残す（results/hh_whh/iv/<tag>/）．縦軸はセットの中の全電流で共通（experiments/mlp3/outputs.py と同じ範囲）
      loss.csv，loss.png    : 学習の損失（ΔV の相対誤差，累積した V の誤差，合計）の推移と，検証（ランプ・sin を除く 17 本）の推移
      responses_<set>.npz   : 検証 32 本・テスト 26 本の I，HH の V，予測の V（電流をつないだ配列と区切り offsets）
      figs/<set>/<番号>_<名前>_V.png : 上 = 入力電流，下 = V（黒 = HH，橙 = 予測）
    この型は V とゲートを NN に入れないので，ゲート変数と α β の図はない（隠れ状態が持つ）
    """
    import csv
    import re
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.family'] = ['Yu Gothic', 'Meiryo', 'MS Gothic', 'Noto Sans CJK JP', 'IPAexGothic', 'DejaVu Sans']
    V_LIM, I_LIM = (-90.0, 75.0), (-10.0, 45.0)
    run_dir = os.path.join(OUT, 'iv', a.tag)
    os.makedirs(run_dir, exist_ok=True)
    parts = np.array(log.get('loss_parts', []), dtype=float).reshape(-1, 2)
    tot = np.array(log['loss'], dtype=float)
    every = 100                                                                   # 100 回ごとの平均で残す
    nb = len(tot) // every
    its = (np.arange(nb) + 1) * every
    avg = lambda x: x[:nb * every].reshape(nb, every).mean(1)
    with open(os.path.join(run_dir, 'loss.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['it', 'loss_dV', 'loss_V', 'loss_total'])
        for row in zip(its, avg(parts[:, 0]), avg(parts[:, 1]), avg(tot)):
            w.writerow(row)
    with open(os.path.join(run_dir, 'val_history.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['it', 'n100_17', 'mean_match_17', 'gamma_17'])
        for e in log['eval']:
            w.writerow([e['it'], e['n100'], e['mean'], e['gamma']])
    fig, ax = plt.subplots(2, 1, figsize=(8, 6), sharex=True, constrained_layout=True)
    if nb:
        ax[0].semilogy(its, avg(parts[:, 0]), label='ΔV の相対誤差（Huber）')
        ax[0].semilogy(its, avg(parts[:, 1]), label='累積した V の誤差（Huber，尺度 {:g} mV）'.format(a.vs))
        ax[0].semilogy(its, avg(tot), 'k', lw=1, label='合計（V の項 × {:g}）'.format(a.v_lam))
    ax[0].set_ylabel('学習の損失')
    ax[0].legend(fontsize=8)
    ev = np.array([(e['it'], e['mean'], e['gamma']) for e in log['eval']], dtype=float).reshape(-1, 3)
    ax[1].plot(ev[:, 0], ev[:, 2], 'o-', label='検証 17 本の平均 Γ')
    ax[1].plot(ev[:, 0], ev[:, 1], 's--', label='検証 17 本の平均一致率')
    ax[1].set_ylim(0.0, 1.05)
    ax[1].set_xlabel('学習の回数')
    ax[1].legend(fontsize=8, loc='lower right')
    fig.savefig(os.path.join(run_dir, 'loss.png'), dpi=120)
    plt.close(fig)
    net = net.double()
    for set_name, val in (('val', True), ('test', False)):
        names, I, Vt, lens = hi.hb.reference(val)
        Vp = run_io(net, I)
        res = hi.hb.score(lambda _: Vp, None, val=val)
        Vp_list = [np.concatenate([[hi.H_.V_REST], Vp[i, :lens[i] - 1]]) for i in range(len(names))]
        Vt_list = [np.concatenate([[hi.H_.V_REST], np.asarray(Vt[i])]) for i in range(len(names))]
        off = np.concatenate([[0], np.cumsum([len(v) for v in Vt_list])])
        np.savez_compressed(os.path.join(run_dir, 'responses_{}.npz'.format(set_name)), names=np.array(names),
                            offsets=off, dt=hi.DT, I=np.concatenate([I[i, :len(Vt_list[i])] for i in range(len(names))]).astype(np.float32),
                            V_true=np.concatenate(Vt_list).astype(np.float32), V_pred=np.concatenate(Vp_list).astype(np.float32))
        json.dump(res, open(os.path.join(run_dir, 'score_{}.json'.format(set_name)), 'w', encoding='utf-8'),
                  ensure_ascii=False, indent=0)
        out = os.path.join(run_dir, 'figs', set_name)
        os.makedirs(out, exist_ok=True)
        for i, (name, row) in enumerate(zip(names, res['rows'])):
            n = len(Vt_list[i])
            st = max(1, -(-n // 200_000))
            t = np.arange(n)[::st] * hi.DT
            fig, ax = plt.subplots(2, 1, figsize=(10, 4.5), sharex=True, height_ratios=[1, 2.5], constrained_layout=True)
            ax[0].plot(t, I[i, :n][::st], 'k', lw=0.8)
            ax[0].set_ylim(*I_LIM)
            ax[0].set_ylabel('I [µA/cm²]')
            ax[1].plot(t, Vt_list[i][::st], color='black', lw=0.8, label='HH')
            ax[1].plot(t, Vp_list[i][::st], color='#eb6834', lw=0.8, ls='--', label='RNN（入力 V・I・出力 ΔV）' if net.cfg['d_in'] == 2 else 'RNN（入力 I・出力 ΔV）')
            ax[1].set_ylim(*V_LIM)
            ax[1].set_ylabel('V [mV]')
            ax[1].set_xlabel('時刻 [ms]')
            ax[1].legend(fontsize=8, loc='upper right')
            ax[1].text(0.01, 0.03, 'RMSE {:.2f} mV'.format(row['rmse']), transform=ax[1].transAxes, fontsize=8)
            ax[0].set_title('{}（スパイク 正解 {} / 予測 {}、一致率 {:.2f}、Γ {:.3f}）'.format(
                name, *row['spikes'], row['match'], row['gamma']), fontsize=9)
            fig.savefig(os.path.join(out, '{:02d}_{}_V.png'.format(i, re.sub(r'[^0-9A-Za-z.+\-]+', '_', name).strip('_'))), dpi=110)
            plt.close(fig)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == 'mlp1':
        return mlp1(sys.argv[2:])          # MLP 1 個．引数は hh_improve.py single_cl のもの
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['check', 'sweep', 'ft', 'pre', 'iv'])
    # iv（入力 I だけ・出力 ΔV だけ）
    ap.add_argument('--act', default='silu', choices=['silu', 'relu'], help='iv と pre（--init scratch）の活性化関数')
    ap.add_argument('--kept', action='store_true',
                    help='pre: モデル選びをランプと正弦波を除いた検証 17 本でし，応答と損失の図を results/hh_whh/state/ に残す')
    ap.add_argument('--dagger-ms', type=float, default=500.0, help='pre の DAgger で回す電流の長さ [ms]')
    ap.add_argument('--seg', type=int, default=200, help='iv: 1 回の更新で流すステップ数（truncated BPTT の区切り）')
    ap.add_argument('--v-lam', type=float, default=0.1, help='iv: 累積した V の誤差の重み')
    ap.add_argument('--vs', type=float, default=1.0, help='iv: V の誤差の尺度 [mV]')
    ap.add_argument('--whh-init', default='rand', choices=['rand', 'eye'], help='iv: W_hh の初期値 eps0 R か eps0 I')
    ap.add_argument('--io', default='iv', choices=['iv', 'vi'],
                    help='iv: 入力 I・出力 ΔV（V を戻さない）．vi: 入力 V・I・出力 ΔV（V を NN に戻す．DAgger を使える）')
    ap.add_argument('--dagger-every', type=int, default=0, help='vi・pre: DAgger の在庫を足す間隔（0 なら教師強制だけ）')
    ap.add_argument('--dagger-start', type=int, default=5000, help='vi・pre: DAgger を始める学習の回数')
    ap.add_argument('--dagger-n', type=int, default=256, help='vi・pre: 1 回の DAgger で足す軌道の本数')
    ap.add_argument('--dagger-cap', type=int, default=1024, help='vi・pre: DAgger の在庫の上限（本）')
    ap.add_argument('--dagger-frac', type=float, default=0.5, help='vi・pre: 1 バッチのうち DAgger の在庫から取る割合')
    # pre（系列版の摂動事前学習）
    ap.add_argument('--init', default='mm_rel', choices=['mm_rel', 'scratch'])
    ap.add_argument('--cell', default='mlpr', choices=['mlpr', 'mlp'])
    ap.add_argument('--eps0', type=float, default=0.0, help='W_hh の初期値 eps0 R')
    ap.add_argument('--H', type=int, default=128)
    ap.add_argument('--layers', type=int, default=2)
    ap.add_argument('--L', type=int, default=32, help='系列の長さ（ステップ）')
    ap.add_argument('--burn', type=int, default=4, help='損失に入れない最初のステップ数')
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--sv', type=float, default=2.0, help='V のずれ [mV]')
    ap.add_argument('--sg', type=float, default=0.02, help='ゲートのずれ')
    ap.add_argument('--rel', type=float, default=0.02, help='ΔV の相対誤差の下限 [mV]')
    ap.add_argument('--whh-pen', type=float, default=0.0, help='W_hh の 2 乗の罰則')
    ap.add_argument('--bank', type=int, default=512)
    ap.add_argument('--bank-every', type=int, default=2000)
    ap.add_argument('--ep-ms', type=float, default=100.0)
    ap.add_argument('--hard', type=int, default=0, help='苦手な電流の在庫の本数（0 なら使わない）')
    ap.add_argument('--hard-ms', type=float, default=1000.0, help='苦手な電流 1 本の長さ [ms]')
    ap.add_argument('--hard-set', default='v2', choices=['v1', 'v2', 'v3'])
    ap.add_argument('--hard-frac', type=float, default=0.5, help='1 バッチのうち苦手な電流から取る窓の割合')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--no-std', action='store_true',
                    help='入出力の標準化をしない（--init scratch のときだけ）。ゲートの損失の重みは標準化ありと同じ')
    # 共通
    ap.add_argument('--device', default='cpu', help='cpu か cuda')
    ap.add_argument('--out', default=None, help='出力先（既定: results/hh_improve と results/hh_whh）。Colab では Drive のフォルダ')
    ap.add_argument('--src', default=None,
                    help='ft・pre（--init mm_rel）の出発点の .pt（既定: mm_rel。ft では cell=mlpr のモデルも可）')
    ap.add_argument('--eps', type=float, nargs='+', default=[0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0])
    ap.add_argument('--seeds', type=int, nargs='+', default=[0])
    ap.add_argument('--tag', default='whh_ft')
    ap.add_argument('--ctrl', action='store_true', help='対照: W_hh のない mm_rel をそのまま同じ条件で微調整')
    ap.add_argument('--iters', type=int, default=600)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--eval-every', type=int, default=100)
    ap.add_argument('--threads', type=int, default=2)
    a, rest = ap.parse_known_args()   # 残りの引数は train_single_cl にそのまま渡す
    torch.set_num_threads(a.threads)
    global OUT
    if a.out:
        OUT = a.out
        hi.OUT_DIR = a.out          # train_single_cl と pre のモデル・ログもここに出す
        os.makedirs(a.out, exist_ok=True)
    if a.cmd in ('pre', 'sweep', 'iv'):
        hi.set_device(a.device)     # ft は train_single_cl の main が --device で切り替える
    {'check': lambda: check(a), 'sweep': lambda: sweep(a), 'ft': lambda: ft(a, rest), 'pre': lambda: pre(a), 'iv': lambda: iv(a)}[a.cmd]()


if __name__ == '__main__':
    main()
