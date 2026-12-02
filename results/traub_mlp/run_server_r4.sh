#!/bin/bash
# 学内サーバ（V100、GPU 0）で Traub の学習 4 回目: 区画ごとの Markov MLP の重みの共有の仕方を 3 パターンで比べる。
# 条件は 3 回目の最良 r3_512x3_d8_nz（幅 512・3 層・DAgger 8 回・ノイズ V 0.5 mV / ゲート 0.005、検証 2 s で Γ 0.80）と同じで、
# --share だけを変える（入力は 3 本とも区画の番号の one-hot を含む 33 次元）
#   all : 全区画で 1 つの MLP（3 回目と同じ形。seed も同じなので r3_512x3_d8_nz の再現にもなる）
#   kind: チャネルの持ち方で 4 種類（両端の passive / Ca だけの樹状突起 / Na を持つ樹状突起 / 細胞体）
#   none: 区画ごとに別の MLP（19 個）
# 最後に検証用の 30 本を 2 s 回して採点（テスト用の軌道は使わない）
# 使い方（リポジトリのルートで）: nohup bash results/traub_mlp/run_server_r4.sh > results/traub_mlp/run_server_r4.out 2>&1 &
set -u
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES=0
PY="uv run python -u -X utf8"
T="$PY experiments/traub_surrogate/traub_mlp.py train --data teacher_v2 --device cuda --W 512 --L 3 --iters 20000 --dagger 8 --dagger-iters 10000 --dagger-n 140 --noise-v 0.5 --noise-g 0.005"
for s in all kind none; do
    $T --share $s --tag r4_512x3_share_$s > results/traub_mlp/r4_512x3_share_$s.log 2>&1 &
done
wait
for s in all kind none; do
    $PY experiments/traub_surrogate/traub_mlp.py eval --data teacher_v2 --device cuda --tag r4_512x3_share_$s --split val --val-ms 2000 2>&1 | grep -v Warn | tail -n 1
done
git add results/traub_mlp/r4_*.json results/traub_mlp/r4_*.pt results/traub_mlp/r4_*.log results/traub_mlp/run_server_r4.out
git commit -m "Traub の学習 4 回目: 重みの共有の仕方（全部 / 4 種類 / 区画ごと）の比較（学内サーバ、自動で commit）"
git pull --rebase origin main && git push origin main
