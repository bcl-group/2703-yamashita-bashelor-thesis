# MLP 3 個（C）

HH の陽的オイラー法 1 ステップ（dt = 0.01 ms）を 3 つのブロックに分け、それぞれを MLP で置き換えた代理モデル。発表の 4 分野で最良（最終テスト 54 本で 45/54、Γ = 0.953、設定 `m3_hdf`）。

```
V ──► ブロック 1 ──► αβ (6) ──► ブロック 2 ──► Δm, Δh, Δn ──► g' = clamp(g + Δg, 0, 1)
            g = (m, h, n) ──────┘
g, V, I (+ m³h, n⁴, m³hV, n⁴V) ──► ブロック 3 ──► ΔV ──► V' = clamp(V + ΔV, -100, 60)
```

旧コード（`experiments/hh_surrogate/hh_improve.py mlp3`、依存先を含め約 3,200 行）から MLP 3 個に必要な部分だけを取り出した（約 1,000 行）。同じ seed で学習すると、旧コードと**重みがビット単位で一致**する（2026-11-28 に小さい条件で確認）。旧形式の重み `results/hh_improve/m3_hdf_s0_b*.pt` もそのまま読め、テスト 26 本の成績（23/26、平均一致率 0.9301、Γ 0.9273）が旧 JSON と一致する。

## ファイル

| ファイル | 中身 |
|---|---|
| `hh.py` | HH の式（torch）: 速度定数 `rates`、ブロック 2・3 の正解 `d_gates`・`d_V`、軌道 `simulate` |
| `currents.py` | 学習用の電流: 通常の電流 `normal`、苦手な電流 `hard`（長い一定・ゆっくりしたランプ・閾値付近の揺らぎ） |
| `model.py` | `Block`（標準化 + MLP）と `MLP3`（閉ループ `run`、DAgger 用の `visited_states`、保存・読み込み） |
| `eval_sets.py` | 評価の電流（検証 32 本・テスト 26 本・最終テスト 54 本）、HH の正解、採点（一致率・Γ） |
| `outputs.py` | 保存（損失の推移、全電流の V・ゲート・速度定数の応答の数値と図） |
| `train.py` | 学習（状態を集める → 事前学習 → DAgger、検証で最良の重みを残す → 最後に必ず `outputs` で保存） |
| `evaluate.py` | 学習済みの重みを評価し直す（旧形式の重みも可）。最終テストは `--final` のときだけ |
| `run_server.sh` | 学内サーバでジョブ一覧を並列に学習し、結果を commit・push する |
| `jobs/*.txt` | ジョブ一覧（1 行 = `train.py` の引数 1 本分） |

## 使い方（リポジトリのルートで）

```powershell
uv run python -X utf8 experiments/mlp3/train.py --tag m3_hdf_s0 --seed 0 --device cuda
```

学内サーバでは、ジョブ一覧を並列に回す:

```bash
mkdir -p results/mlp3
CUDA_VISIBLE_DEVICES=1 nohup bash experiments/mlp3/run_server.sh experiments/mlp3/jobs/m3_b16k.txt 4 > results/mlp3/run_server.out 2>&1 &
```

学習は終わったが最後の採点・図で止まったとき（重み `model_b*.pt` と `val_history.csv` が残っている）は、学習し直さずに `--eval-only` で採点・図・`metrics.json` だけ作る。ログは上書きせず追記する:

```bash
CUDA_VISIBLE_DEVICES=1 nohup bash experiments/mlp3/run_server.sh experiments/mlp3/jobs/m3_b16k.txt 4 --eval-only > results/mlp3/run_server_eval.out 2>&1 &
```

既定値は `m3_hdf`（128×2 × 3、SiLU、積の特徴あり、苦手な電流 256 本、事前学習 5 万回 + DAgger 3 回 × 2 万回）。動作確認は `train.py` の先頭の「動作確認」の引数で CPU 数分。

```powershell
uv run python -X utf8 experiments/mlp3/evaluate.py results/hh_improve/m3_hdf_s0 --out results/mlp3/m3_hdf_s0
```

## 学習で必ず保存するもの（`results/mlp3/<tag>/`）

| ファイル | 中身 |
|---|---|
| `config.json`, `train.log` | 引数、画面に出した記録 |
| `model_b1.pt`〜`model_b3.pt` | 検証で最良の重み |
| `loss.csv`, `loss.png` | ブロックごとの損失（100 回ごとの平均）と学習率 |
| `val_history.csv` | 検証 32 本の採点の推移（各段階の始めと最後） |
| `responses_val.npz`, `responses_test.npz` | 検証 32 本・テスト 26 本の予測の V・m, h, n・α, β（全点、float32。形式は `outputs.py` の先頭） |
| `score_val.json`, `score_test.json` | 電流ごとの一致率・Γ・RMSE（V、ゲート、速度定数） |
| `figs/<set>/<番号>_<電流>_{V,gates,rates}.png` | 電流ごとの図（黒 = HH、橙 = MLP 3 個）。軸の範囲はセット内で共通 |
| `metrics.json` | 要約（最良の回、検証・テストの成績、時間） |

- HH の正解は実行ごとには保存しない（`eval_sets.reference` が同じ並びで作り直す。キャッシュ `results/mlp3/_reference/` は git に入れない）
- 応答の npz は 1 実行で約 75 MB（検証 32 本で約 40 MB + テスト 34 MB）。大きいので git には入れず、学習したマシンに残す（`.gitignore`）。重みから `evaluate.py` で同じものを作り直せる
- 図は 1 実行で約 17 MB（174 枚）。git に入れる
- 最終テスト 54 本は、最終候補を決めた後に `evaluate.py --final` で 1 回だけ使う（学習では使わない）

## 旧コードとの違い

- 検証での選抜は float32、最後の採点は float64（旧コードと同じ）。そのため `metrics.json` の `val_at_selection` と `val` は少し違うことがある（m3_hdf_s0 では、検証が 17 本だったころに 16/17 と 17/17）
- 旧コードの `--data` は mlp3 では使っていなかったので入れていない。`--sfeat` は既定で有効（外すときは `--no-sfeat`）
- 最終テストだけ V の下限を -150 mV に広げる（旧 `clamp_track.EVAL_V_LO` と同じ）

## ほかのアーキテクチャ

学内サーバで学習が進んでいる間はファイルを動かさないため、今は元の場所のままにしてある。

| 分野 | コード | 結果 |
|---|---|---|
| A Markov MLP | `experiments/hh_surrogate/hh_improve.py single_cl --cell mlp` | `results/hh_improve/` |
| B RNN 1 個（W_hh） | `experiments/hh_surrogate/hh_improve.py single_cl`、`hh_mlp_whh.py` | `results/hh_improve/`、`results/hh_whh/` |
| D RNN 3 個 | `experiments/hh_surrogate/hh_rnn3.py`、`hh_serial.py`、`hh_modular.py` | `results/hh_rnn3/`、`results/hh_serial*/`、`results/hh_modular*/` |
| C MLP 3 個（旧） | `experiments/hh_surrogate/hh_improve.py mlp3` | `results/hh_improve/m3_*` |
| Traub | `experiments/traub_surrogate/` | `results/traub_*` |

## ブロック 2・3 を 1 個の RNN にしたモデル

ブロック 1 の ReLU MLP が膜電位から速度定数 αβ を計算する．
Elman 型 RNN は `[αβ (6), m, h, n, V, I]` を受け取り，`[Δm, Δh, Δn, ΔV]` を返す．
隠れ層は幅 128 の 2 段で，第 1 層の出力だけを次のステップの第 1 層に戻す．
再帰重みの各要素の初期標準偏差は `eps0 / sqrt(H)` で，`--eps0` の既定値は 0.5．
閉ループでは 0.01 ms ごとに増分を加え，膜電位は −100〜60 mV，ゲートは 0〜1 に制限する．

通常電流と苦手な電流 v3 の HH 軌道で教師強制を行う．
各バッチは同じ軌道から連続する最大 `--win` 区間（既定 8，ジョブでは 64）を順に読み，`--seg` ステップごとに隠れ状態を引き継いで勾配を切る．
DAgger では現在のモデルを閉ループで回し，訪問した各状態と電流から HH の式で増分を再計算する．
在庫は `--dagger-capacity` 本まで保持し，古い軌道から捨てる．以降は既定でバッチの半分を在庫から取る．
入出力の平均・標準偏差は教師軌道から一度だけ求める．`--no-std` でも損失には同じ出力の標準偏差を使う．
ゲート 3 成分の平均二乗誤差，膜電位の二乗誤差，速度定数 6 成分の平均二乗誤差を同じ重みで足す．
検証のランプ・正弦波を除いた 17 本について，完全一致数，平均一致率の順で最良の重みを選ぶ．

サーバではリポジトリのルートで次を実行する．GPU 1 枚につき 1 本ずつ実行する．

```bash
mkdir -p results/mlp3
CUDA_VISIBLE_DEVICES=0 TRAIN=experiments/mlp3/train_b23rnn.py nohup bash experiments/mlp3/run_server.sh experiments/mlp3/jobs/m3_b23rnn.txt 1 > results/mlp3/run_b23rnn.out 2>&1 &
```

結果は `results/mlp3/<tag>/`，ログは `results/mlp3/logs/<tag>.log` に保存する．
`model.pt` に最良の重みとモデル構成を保存し，検証 32 本・テスト 26 本の採点と応答を出力する．
損失 CSV の `loss_b2`，`loss_b3` はそれぞれ共有 RNN のゲートと膜電位の損失を示す．
