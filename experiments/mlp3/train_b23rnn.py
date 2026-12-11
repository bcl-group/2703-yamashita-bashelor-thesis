"""HH の軌道と DAgger の訪問系列でブロック 2・3 の RNN を学習する．"""
import argparse
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

import currents
import eval_sets as es
import hh
import outputs
from model import B23RNN, V_LO_TRAIN
from train import OUT_ROOT, Tee, lr_at


def targets(x):
    # x は (...，5) の [V，m，h，n，I]．正解は更新前の同じ状態から float64 で計算する．
    V, g, I = x[..., 0].double(), x[..., 1:4].double(), x[..., 4].double()
    ab = hh.rates(V)
    delta = torch.cat((hh.d_gates(ab, g), hh.d_V(g, V, I)[..., None]), dim=-1)
    return ab.float(), delta.float()


def teacher_states(make_current, count, steps, rng, device, chunk=256):
    # HH の軌道 (count, steps, 5) float32．メモリを抑えるため chunk 本ずつ回して詰める．
    out = torch.empty(count, steps, 5, dtype=torch.float32, device=device)
    for c in range(0, count, chunk):
        I = make_current(min(chunk, count - c), steps, rng).to(device)
        # hh.simulate 内の静止状態も電流と同じデバイスに作る．
        with torch.device(device):
            V, g = hh.simulate(I)
        out[c:c + chunk] = torch.cat((V[:, :-1, None], g[:, :-1], I[..., None]), dim=-1).float()
        del V, g
    return out


def perturb(x, sv, sg):
    # x: (区間長，系列数，5)．半分の系列の状態に雑音を足す（出力を戻して回すときのずれを模す．MLP 3 個と同じ大きさ）．
    # 系列なので，ずれは区間の中で一定の分（V: sv mV，ゲート: sg）と，毎ステップの小さな分（その 1/4）に分ける．
    S, B, _ = x.shape
    r = lambda *shape: torch.randn(*shape, device=x.device, dtype=x.dtype)
    mask = (torch.rand(1, B, 1, device=x.device) < 0.5).to(x.dtype)
    V = x[..., :1] + mask * sv * (r(1, B, 1) + 0.25 * r(S, B, 1))
    g = (x[..., 1:4] + mask * sg * (r(1, B, 3) + 0.25 * r(S, B, 3))).clamp(0, 1)
    return torch.cat((V, g, x[..., 4:]), -1)


def hard_v3(count, steps, rng):
    return currents.hard(count, steps, rng, kind='v3')


def set_scalers(model, banks, no_std):
    # 教師系列から軌道の長さに比例して最大 20 万状態相当を抽出する．
    total = sum(bank.shape[0] * bank.shape[1] for bank in banks)
    samples = []
    for bank in banks:
        flat = bank.flatten(0, 1)
        count = min(len(flat), max(2, round(200_000 * len(flat) / total)))
        idx = torch.randint(len(flat), (count,), device=flat.device)
        samples.append(flat[idx] if count < len(flat) else flat)
    x = torch.cat(samples)
    ab, delta = targets(x)
    model.b1.set_scalers(x[:, :1], ab)
    model.b23.set_scalers(torch.cat((ab, x[:, 1:4], x[:, :1], x[:, 4:]), -1), delta)
    # 標準化を外す比較でも損失の重みは共通にする．
    scales = model.b1.os_.clone(), model.b23.os_.clone()
    if no_std:
        for block in (model.b1, model.b23):
            block.im.zero_()
            block.is_.fill_(1)
            block.om.zero_()
            block.os_.fill_(1)
    return scales


class SeriesBatch:
    """同じ軌道の連続区間を順に返し，軌道を選び直すときに隠れ状態を初期化する．"""

    def __init__(self, bank, count, seg, device, win=8):
        # win: 1 本の軌道を続けて流す区間の数（隠れ状態を引き継ぐ長さ = seg × win ステップ）
        self.bank, self.seg = bank, seg
        self.segs = min(win, bank.shape[1] // seg)
        self.offset = seg * self.segs
        self.count, self.device = count, device
        self.steps = torch.arange(seg, device=device)

    def next(self):
        reset = self.offset == self.seg * self.segs
        if reset:
            self.rows = torch.randint(len(self.bank), (self.count,), device=self.device)
            end = self.bank.shape[1] - self.seg * self.segs
            self.start = torch.randint(end + 1, (self.count,), device=self.device)
            self.offset = 0
        index = self.rows, self.start + self.offset + self.steps[:, None]
        self.offset += self.seg
        return self.bank[index], reset


def train(a, run_dir, device):
    rng = np.random.default_rng(a.seed)
    model = B23RNN(a.H, a.eps0).to(device)
    banks = [teacher_states(currents.normal, a.bank, a.normal_steps, rng, device),
             teacher_states(hard_v3, a.hard, a.hard_steps, rng, device)]
    print('教師の軌道：' + '，'.join(str(tuple(b.shape)) for b in banks), flush=True)
    scales = set_scalers(model, banks, a.no_std)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    val_ref = es.reference('val')
    loss_rows, val_rows, dagger_its = [], [], []
    best = (-1, -1.0, 0)
    total = a.pre_iters + a.dagger * a.dagger_iters
    t0 = time.time()

    def validate(it):
        nonlocal best
        r = es.score(val_ref, model.run(val_ref.I), label=f'{a.tag} it {it}')['kept']
        val_rows.append((it, r['n100'], r['mean'], r['gamma']))
        if (r['n100'], r['mean']) > best[:2]:
            best = (r['n100'], r['mean'], it)
            torch.save({'H': a.H, 'eps0': a.eps0, 'state': model.state_dict(), 'it': it},
                       run_dir / 'model.pt')
        outputs.save_loss(run_dir, loss_rows, val_rows, dagger_its,
                          labels=('ブロック 1（αβ）', 'RNN（Δm, Δh, Δn）', 'RNN（ΔV）'))

    it = 0
    replay = None
    for rnd in range(a.dagger + 1):
        n_replay = round(a.batch * a.dagger_frac) if rnd else 0
        if rnd:
            half = a.dagger_n // 2
            I = torch.cat((currents.normal(half, a.dagger_steps, rng),
                           hard_v3(a.dagger_n - half, a.dagger_steps, rng))).to(device)
            visited = model.visited_states(I)
            # 軌道単位で追加し，容量を超えたら古い軌道から捨てる．
            # 正解は，雑音を足した後の状態から学習のたびに計算する．
            replay = (visited if replay is None else torch.cat((replay, visited)))[-a.dagger_capacity:].clone()
            dagger_its.append(it)
            print(f'DAgger {rnd}．{len(visited)} 本を追加，在庫 {len(replay)} 本，'
                  f'各 {a.dagger_steps} ステップ，バッチのうち {n_replay} 本を使用．', flush=True)
        teacher_count = a.batch - n_replay
        hard_count = round(teacher_count * a.hard_frac)
        counts = (teacher_count - hard_count, hard_count)
        samplers = [SeriesBatch(bank, count, a.seg, device, win=a.win)
                    for bank, count in zip(banks, counts) if count]
        if n_replay:
            samplers.append(SeriesBatch(replay, n_replay, a.seg, device, win=a.win))
        z = model.initial_hidden(a.batch)
        n_iters = a.dagger_iters if rnd else a.pre_iters
        acc = torch.zeros(3, device=device)
        n_acc = 0
        for j in range(n_iters):
            lr = lr_at(it, total, a.lr)
            opt.param_groups[0]['lr'] = lr
            it += 1
            chunks = [sampler.next() for sampler in samplers]
            x = perturb(torch.cat([c[0] for c in chunks], dim=1), a.pre_sv, a.pre_sg)
            ab, delta = targets(x)
            reset = torch.cat([torch.full((c[0].shape[1], 1), c[1], device=device) for c in chunks])
            z = z.masked_fill(reset, 0)
            pred_ab = model.b1(x[..., :1])
            u = torch.cat((pred_ab.detach().clamp_min(0), x[..., 1:4], x[..., :1], x[..., 4:]), -1)
            pred, z = model.b23(u, z)
            z = z.detach()
            loss_ab = ((pred_ab - ab) / scales[0]).square().mean()
            loss_g = ((pred - delta) / scales[1])[..., :3].square().mean()
            # ΔV は MLP 3 個と同じ相対誤差の Huber（下限 pre_rel mV）．静止付近の小さな ΔV も同じ重みで合わせる．
            err = (pred[..., 3] - delta[..., 3]) / delta[..., 3].abs().clamp(min=a.pre_rel)
            loss_v = torch.nn.functional.huber_loss(err, torch.zeros_like(err), delta=1.0)
            opt.zero_grad(set_to_none=True)
            (loss_ab + loss_g + loss_v).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            acc += torch.stack((loss_ab, loss_g, loss_v)).detach()
            n_acc += 1
            if n_acc == a.loss_every or j + 1 == n_iters:
                means = (acc / n_acc).tolist()
                if not np.isfinite(means).all():        # 発散したらそこで止める
                    raise FloatingPointError(f'反復 {it} で損失が非有限値になりました．')
                loss_rows.append((it, lr, *means, 0.0))
                print(f'反復 {it}．損失 αβ {means[0]:.3g}，ゲート {means[1]:.3g}，'
                      f'膜電位 {means[2]:.3g}，学習開始から {time.time() - t0:.0f} 秒．', flush=True)
                acc.zero_()
                n_acc = 0
            if it % a.eval_every == 0 and j + 1 < n_iters:
                validate(it)
        validate(it)
    return best


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tag', required=True)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', default='cpu')
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--force', action='store_true', help='採点済みのタグを再実行する．')
    p.add_argument('--H', type=int, default=128)
    p.add_argument('--eps0', type=float, default=0.5)
    p.add_argument('--no-std', action='store_true')
    p.add_argument('--pre-sv', type=float, default=2.0, help='状態に足す V の雑音 [mV]．')
    p.add_argument('--pre-sg', type=float, default=0.02, help='状態に足すゲートの雑音．')
    p.add_argument('--pre-rel', type=float, default=0.02, help='ΔV の相対誤差の下限 [mV]．')
    p.add_argument('--hard-frac', type=float, default=0.5, help='DAgger 以外の系列のうち苦手な電流から取る割合．')
    p.add_argument('--eval-every', type=int, default=5000, help='検証で採点する間隔（回）．')
    p.add_argument('--bank', type=int, default=512)
    p.add_argument('--hard', type=int, default=128)
    p.add_argument('--ep-ms', type=float, default=100.0)
    p.add_argument('--hard-ms', type=float, default=500.0)
    p.add_argument('--batch', type=int, default=128, help='バッチの系列数．')
    p.add_argument('--seg', type=int, default=32, help='勾配を引き継ぐ区間のステップ数．')
    p.add_argument('--win', type=int, default=8, help='1 本の軌道を続けて流す区間の数（隠れ状態を seg × win ステップ引き継ぐ）．')
    p.add_argument('--pre-iters', type=int, default=12000)
    p.add_argument('--dagger', type=int, default=3)
    p.add_argument('--dagger-iters', type=int, default=4000)
    p.add_argument('--dagger-n', type=int, default=64)
    p.add_argument('--dagger-ms', type=float, default=250.0)
    p.add_argument('--dagger-frac', type=float, default=0.5)
    p.add_argument('--dagger-capacity', type=int, default=128, help='在庫に残す最新の軌道の本数．')
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--loss-every', type=int, default=100)
    a = p.parse_args()
    if Path(a.tag).name != a.tag or a.tag in {'.', '..', 'logs', '_reference'}:
        p.error('--tag には結果フォルダの名前だけを指定してください．')
    if min(a.seg, a.win, a.bank, a.hard, a.batch, a.H, a.loss_every, a.threads, a.pre_iters, a.eval_every) < 1:
        p.error('系列数，区間長，モデルの幅，記録間隔，事前学習回数は正にしてください．')
    if not 0 <= a.dagger_frac <= 1 or not 0 <= a.hard_frac <= 1 or a.dagger < 0 or not 0 <= a.eps0 < float('inf'):
        p.error('DAgger の割合は 0〜1，回数と eps0 は非負にしてください．')
    if a.dagger and (a.dagger_n < 2 or min(a.dagger_capacity, a.dagger_iters) < 1):
        p.error('DAgger には電流が 2 本以上と，正の在庫容量・学習回数が必要です．')
    a.normal_steps = round(a.ep_ms / hh.DT)
    a.hard_steps = round(a.hard_ms / hh.DT)
    a.dagger_steps = round(a.dagger_ms / hh.DT)
    lengths = [a.normal_steps, a.hard_steps] + ([a.dagger_steps] if a.dagger else [])
    if min(lengths) < a.seg:
        p.error('各電流の長さを seg ステップ以上にしてください．')

    root = Path(OUT_ROOT)
    run_dir = root / a.tag
    if (run_dir / 'metrics.json').exists() and not a.force:
        print(f'{a.tag} は採点済みです．')
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    logs = root / 'logs'
    logs.mkdir(exist_ok=True)
    # サーバで標準出力が同じファイルに接続されているときは，二重に書かない．
    log_path = logs / f'{a.tag}.log'
    with log_path.open('a', encoding='utf-8') as log:
        same_file = os.path.samestat(os.fstat(sys.stdout.fileno()), os.fstat(log.fileno()))
        if same_file:
            run(a, run_dir)
        else:
            tee = Tee(log_path)
            try:
                with redirect_stdout(tee):
                    run(a, run_dir)
            finally:
                tee.f.close()


def run(a, run_dir):
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    device = torch.device(a.device)
    (run_dir / 'config.json').write_text(json.dumps(vars(a), ensure_ascii=False, indent=2), encoding='utf-8')
    t0 = time.time()
    best = train(a, run_dir, device)
    sec_train = time.time() - t0
    saved = torch.load(run_dir / 'model.pt', map_location='cpu', weights_only=True)
    model = B23RNN(saved['H'], saved['eps0']).to(device=device, dtype=torch.float64)
    model.load_state_dict(saved['state'])
    metrics = dict(best_it=best[2], val_at_selection=dict(n100=best[0], mean=best[1], dtype='float32'),
                   sec_train=sec_train)
    for name in ('val', 'test'):
        score = outputs.save_responses(run_dir, model, es.reference(name), V_LO_TRAIN,
                                       label=a.tag + ' (best)', prediction_label='MLP＋RNN')
        metrics[name] = {k: score[k] for k in ('n', 'n100', 'mean', 'gamma')}
    metrics['sec_total'] = time.time() - t0
    (run_dir / 'metrics.json').write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'完了．保存先は {run_dir}．', flush=True)


if __name__ == '__main__':
    main()

