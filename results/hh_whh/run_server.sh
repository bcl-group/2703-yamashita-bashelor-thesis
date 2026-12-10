#!/bin/bash
# RNN 1 個（hh_mlp_whh.py）のジョブ一覧を学内サーバの GPU で回し、結果を commit・push する
# GPU のメモリが足りなくならないよう、既定は 2 本ずつ並列
# 使い方（リポジトリのルートで）:
#   nohup bash results/hh_whh/run_server.sh 2 results/hh_whh/jobs_iv.txt > results/hh_whh/logs/run_server_iv.out 2>&1 &
#   1 つ目の引数 = 並列の本数，2 つ目 = ジョブ一覧（省略時は jobs_server.txt）
cd "$(dirname "$0")/../.."
JOBS=${2:-results/hh_whh/jobs_server.txt}
mkdir -p results/hh_whh/logs
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1
echo "start $(date '+%F %T')  $JOBS"
grep -v '^#' "$JOBS" | grep . | xargs -P "${1:-2}" -I{} bash -c 'args="{}"; tag=$(echo $args | sed -E "s/.*--tag ([^ ]+).*/\1/"); uv run python -u -X utf8 experiments/hh_surrogate/hh_mlp_whh.py $args > results/hh_whh/logs/$tag.log 2>&1; echo "done $tag: $(grep "^\[" results/hh_whh/logs/$tag.log | tail -1 | cut -c1-120)"'
# 結果（重み・採点・ログ）を、止まったジョブのログも含めて git に入れる
for t in $(grep -v '^#' "$JOBS" | grep . | sed -E 's/.*--tag ([^ ]+).*/\1/'); do
    git add -f results/hh_whh/logs/$t.log results/hh_improve/$t.pt results/hh_improve/$t.json 2>/dev/null
    [ -d results/hh_whh/iv/$t ] && git add results/hh_whh/iv/$t
done
git add results/hh_whh/*.json 2>/dev/null
git commit -q -m "RNN 1 個（hh_mlp_whh.py）の学習 $(basename $JOBS .txt)（学内サーバ GPU、自動で commit）"
git pull -q --rebase && git push -q origin main
echo "all done $(date '+%F %T')"
