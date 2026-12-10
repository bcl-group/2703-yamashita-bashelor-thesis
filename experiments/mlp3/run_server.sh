#!/bin/bash
# 学内サーバ（GPU）で、ジョブ一覧（1 行 = train.py の引数 1 本分、# で始まる行は飛ばす）を P 本ずつ並列に学習し、
# 終わったら結果を commit・push する。
# 使い方（リポジトリのルートで）:
#   git pull origin main
#   mkdir -p results/mlp3     # 下のリダイレクト先。スクリプトより先に開かれるので、先に作っておく
#   CUDA_VISIBLE_DEVICES=1 nohup bash experiments/mlp3/run_server.sh experiments/mlp3/jobs/m3_b16k.txt 4 > results/mlp3/run_server.out 2>&1 &
#   （CUDA_VISIBLE_DEVICES は空いている GPU の番号。nvidia-smi で確かめる）
#   学習は終わったが最後の採点で止まったときは、3 つ目の引数に --eval-only を付けて同じジョブ一覧で回す（学習はしない）:
#   CUDA_VISIBLE_DEVICES=1 nohup bash experiments/mlp3/run_server.sh experiments/mlp3/jobs/m3_b16k.txt 4 --eval-only > results/mlp3/run_server_eval.out 2>&1 &
#
# 結果: results/mlp3/<tag>/（train.py の先頭を参照）と、画面の出力 results/mlp3/logs/<tag>.log
# git に入れるもの: 重み・損失・採点・図・ログ。応答の数値 responses_*.npz（1 本 約 75 MB）は .gitignore で除外し、
#   サーバに残す（重みから evaluate.py で同じものを作り直せる）
set -u
cd "$(dirname "$0")/../.."
JOBS=$1
P=${2:-4}
# 3 つ目の引数は train.py に足す引数（例: "--eval-only" = 学習済みの重みで採点・図・metrics.json だけ作り直す）。
# 指定したときは学習のログを消さないよう、logs/<tag>.log に追記する
export EXTRA="${3:-}"
# 学習のスクリプト．既定は train.py（MLP 3 個）．ブロック 2・3 の RNN は TRAIN=experiments/mlp3/train_b23rnn.py
export TRAIN="${TRAIN:-experiments/mlp3/train.py}"
mkdir -p results/mlp3/logs
export PYTHONUNBUFFERED=1
echo "start $(date '+%F %T')  $JOBS（$P 本ずつ並列）"
tags=$(grep -v '^#' "$JOBS" | grep . | sed -E 's/.*--tag ([^ ]+).*/\1/')

grep -v '^#' "$JOBS" | grep . | xargs -P "$P" -I{} bash -c '
    args="{}"
    tag=$(echo $args | sed -E "s/.*--tag ([^ ]+).*/\1/")
    if [ -n "$EXTRA" ]; then
        uv run python -u -X utf8 "$TRAIN" $args --device cuda $EXTRA >> results/mlp3/logs/$tag.log 2>&1
    else
        uv run python -u -X utf8 "$TRAIN" $args --device cuda > results/mlp3/logs/$tag.log 2>&1
    fi
    echo "done $tag: $(grep "(best) test" results/mlp3/logs/$tag.log | tail -1 | sed -E "s/不一致.*//")"'

done_dirs=()
for t in $tags; do
    if [ -f "results/mlp3/$t/metrics.json" ]; then
        done_dirs+=("results/mlp3/$t" "results/mlp3/logs/$t.log")
    else
        echo "FAILED $t（results/mlp3/logs/$t.log を見る）"
        [ -f "results/mlp3/logs/$t.log" ] && done_dirs+=("results/mlp3/logs/$t.log")   # 止まったジョブのログも残す
    fi
done
if [ ${#done_dirs[@]} -gt 0 ]; then
    git add "${done_dirs[@]}"
    git commit -m "$([ "$TRAIN" = experiments/mlp3/train.py ] && echo 'MLP 3 個' || echo 'MLP＋RNN（ブロック 2・3 を RNN）')の学習 $(basename "$JOBS" .txt)${EXTRA:+（$EXTRA）}（学内サーバ、自動で commit）"
    git pull --rebase origin main && git push origin main
fi
echo "all done $(date '+%F %T')"
