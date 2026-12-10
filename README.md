# RNN Neuro Surrogate
### 神経細胞シミュレーションの計算コスト削減を目的としたニューラルネットワーク代理モデルの構築

## 概要
- ニューロンの形まで含めた区画モデル（Multi-Compartment モデル）で大規模な脳シミュレーションをするには，1 個のニューロンの計算を軽くする必要がある．
- 本研究では，Hodgkin–Huxley（HH）モデルのオイラー法の 1 ステップをニューラルネットワーク（NN）で置き換え，予測値を次の時刻の入力に使って長時間回しても発火の時刻を再現できる作り方を調べた．
- 記憶（RNN の隠れ状態）の有無と，NN を HH の式に沿って 3 つに分けるかどうかの 2×2 で 4 つのモデルを比べた．学習に使っていない 54 本の電流で，MLP 3 個のモデルが 45 本でスパイク時刻を全部再現した（Γ = 0.953）．記憶は要らなかった．
- GPU（V100）での 1 ステップの時間は，同時に計算するニューロンが 1,024 個なら代理モデルが HH より速く，65,536 個なら HH の方が速かった．現在，同じ作り方を海馬 CA3 錐体細胞の 19 区画の Traub モデルに移している．

## 目次
- [背景](#背景)
- [目的](#目的)
- [方法](#方法)
- [結果](#結果)
- [考察](#考察)
- [まとめと今後](#まとめと今後)
- [フォルダ構成](#フォルダ構成)
- [実行方法](#実行方法)
- [参考文献](#参考文献)

## 背景
### 脳のシミュレーション
<!-- 流れは小林 [8] の序論（pp. 3–5）と，小林先生のインタビュー [57] に沿わせた -->
- 脳は，多数のニューロンがシナプスを介して結合したネットワークであり，ニューロンどうしがスパイク（電気パルス）をやりとりすることで情報を処理している [1]．
- 脳がどのように認識や学習をしているのかは，まだ十分には分かっていない．ヒトの脳には約 860 億個のニューロンがあり [55]，そのすべての活動を同時に計測することはできない [1]．
- そこで，ニューロンとシナプスを実験データに基づく微分方程式で表し，それらをつないだネットワークを計算機で解いて脳の活動を再現する研究が行われている [8]．
- シミュレーションでは，ニューロンの形や結合の仕方を自由に変えて，脳の活動がどう変わるかを調べられる [8]．すべてのニューロンの活動を記録でき，同じ条件で何度でも試せる．これらは実験ではほとんどできない．
- 脳の仕組みが分かれば，てんかんのように多くの脳の部位が関わる病気や，ニューロンが変性して起こる病気の仕組みの解明につながると期待されている [57]．

### 全脳シミュレーションの現状
- 計算機の性能が上がるにつれて，ネットワークモデルの大規模化が進んだ [8]．スーパーコンピュータを使ったおもな例を次にまとめる．

| 文献 | 対象 | ニューロン数 | ニューロンのモデル | 計算機 |
|---|---|---|---|---|
| Yamaura ら [56]（2020） | ヒトの規模の小脳 | 680 億個 | 形を考えない（シングルコンパートメント） | 京（全ノード） |
| 五十嵐ら [50]（2021） | ヒトの規模の大脳皮質・小脳・視床 | ヒトの規模 | 形を考えない（シングルコンパートメント）[8] | 富岳 |
| Kuriyama ら [54]（2025） | マウスの大脳皮質全体 | 約 900 万個 | 形を考える（区画モデル） | 富岳（全系） |

- ヒトの規模のシミュレーションでは，ニューロンの形を考えない簡単なモデル（シングルコンパートメントモデル）が使われている [8][56]．
- 形を考えると規模は小さくなる．富岳の全系を使っても，マウスの大脳皮質全体（約 900 万個）までである [54]．
- 規模が大きくても計算は遅い．京の全ノードを使った Yamaura らのシミュレーションは，実時間の 578 倍の時間がかかった [56]．
<!-- 確認：
- [56] の LIF は p. 3，578 倍とトレードオフは p. 10（Discussion）で確かめた
- [50] のニューロン数は発表要旨が読めず未確認（理研の資料に「860 億神経細胞からなるヒト規模脳シミュレーション」とあるが，同じ計算かは分からない）ので「ヒトの規模」とだけ書いた
- [54] の中身は電通大のプレスリリース（2025-11-18）だけで，本文は読んでいない．ニューロン数は題目の 900 万（プレスリリースは約 1,000 万）
- 富岳などでマウスの脳と身体のモデルを同時に動かした例 [6] もある（LIF 約 27 万個）．身体まで含める話は今回の流れから外した -->

### Multi-Compartment モデルとその計算コスト
<!-- 小林 [8] の序論 p. 4 第 2 段落〜p. 5 第 1 段落と，Yamaura ら [56] の Discussion に沿わせた -->
- 一方，ニューロンの空間的な形が，1 個のニューロンの計算能力に大きく関わっていることが分かってきた [8]．
- 例えば，ヒトの大脳皮質の錐体細胞の樹状突起は，XOR（排他的論理和）にあたる非線形な演算ができる [3]．大脳皮質のニューロンは，樹状突起に入る入力の時間的な順序を区別できる [4]．小脳のプルキンエ細胞では，どの枝に入力が集まるかによって樹状突起の計算が変わる [5]．
- ニューロンの形の変化は，脊髄小脳変性症のような神経変性疾患による運動失調とも関係している [8]．
- ニューロンの形を取り入れたモデルが Multi-Compartment モデル（区画モデル）である．ニューロンを電気的につながった複数の区画（コンパートメント）に分け，区画ごとに膜電位とイオンチャネルの状態変数を計算する．
- 例えば，海馬 CA3 の錐体細胞の Traub モデルは 19 区画からなり [11]，区画ごとに膜電位，Ca 濃度，ゲート変数 9 個を持つ．1 個のニューロンで約 200 個の状態変数を毎ステップ更新する．小脳の顆粒細胞のモデルには 600 区画のものもある [32]．
- そのため，区画モデルの計算量はシングルコンパートメントモデルの数十〜数百倍になる [8]．大規模なネットワークではニューロンを単純にし，区画モデルではネットワークを小さくする，というトレードオフがある [56]．
- 区画モデルでヒトの規模（約 860 億個 [55]）を計算するには，マウスの大脳皮質全体 [54] のさらに約 1 万倍の規模が必要で，次の世代のスーパーコンピュータが必要とされている [8]．
- 区画モデルに対応した最新のシミュレータ（GPU 対応のものを含む）[51][52] を使っても，大規模なネットワークで学習のような長い時間のシミュレーションをするには，計算時間がかかりすぎる [8]．
- したがって，ニューロンの形まで含めた大規模な脳シミュレーションを実現するには，1 個のニューロンの計算を速くしつつ，膜電位の応答と発火の時刻を正確に再現する方法が必要である．
<!-- 確認：
- [8] の該当箇所：形の重要性・刺激の順序の弁別・非線形な論理演算・神経変性疾患は p. 4 第 2 段落．数十〜数百倍と次の世代のスパコンは p. 4 第 2 段落と概要 p. 1 第 2 段落．最新のシミュレータでも長時間の計算が現実的でないことは p. 4 第 3 段落〜p. 5 第 1 段落
- 約 1 万倍は 860 億 / 900 万 ≈ 1.1 × 10^4 の計算
- 小林先生のインタビュー [57] には，ヒトの小脳を区画モデル約 100 万個で計算したこと，形まで考えてヒトの規模にするには富岳でも足りないこと，再現できたのは安静時の活動までであることが書かれている．元の論文が分かれば，それを引用して本文に足す
- Traub の状態変数（19 区画 × 11 = 209）は experiments/traub_surrogate/traub_mlp.py の数え方．元論文 [11] の数え方と合っているか確かめる -->

### 先行研究
<!-- それぞれ何ができて何が残ったか．速くする方法を「元のモデルを速く解く」と「元のモデルを置き換える（代理モデル）」の 2 つに分けた -->
**元のモデルを速く解く方法**
- 区画モデルは，区画どうしのつながりが強いと陽解法では時間刻みを非常に小さくする必要があるため，連立方程式を毎ステップ解く陰解法（Crank–Nicolson 法）で解かれてきた [8]．しかし陰解法はメモリの読み書きが多く，GPU ではメモリの転送速度が計算速度に追いつかない（メモリウォール [53]）[8]．
- 小林ら [8][33] は，発散しにくい陽解法（Runge–Kutta–Chebyshev 法）を使うことで連立方程式を解かずに済ませ，GPU 上でのメモリアクセスを減らして計算を速くした．この方法で，小脳の区画モデルのネットワークを現実的な時間で計算できた．
- 区画モデル向けのシミュレータも，GPU やスーパーコンピュータに対応してきている [51][52]．
- これらの方法は，元の微分方程式をそのまま解くので，1 ステップごとの計算の中身（チャネルの式）は変わらない．
- 元の式をそのまま AI 用のチップで解いた研究もある．Landsmeer ら [43] は，下オリーブ核の細胞を 3 区画の HH 型モデルで表したネットワークを，GPU，TPU などの AI 用チップで解いた．GPU と TPU では，CPU よりそれぞれ 28 倍，1,208 倍速くなった．
- ただし，Tensor Core が計算できるのは行列積だけである．ニューロンの状態の更新は要素ごとの計算で行列積を含まないため，GPU での計算は Tensor Core ではなく通常の演算器で行われた [43]．
- また，精度を落とした演算（Tensor Core の TF32 など）を使うと膜電位の誤差が大きくなり，今の形では脳シミュレーションに使えないと結論している [43]．

**元のモデルを置き換える方法（代理モデル）**
- 代理モデルとは，元のモデルと同じ入出力の応答を，より少ない状態変数や，より速い計算で再現するモデルである．
- 棟近 [15] は，SINDy（データから微分方程式をスパースに同定する手法）[16] と主成分分析を組み合わせ，HH モデルの 4 つの状態変数 $(V, m, h, n)$ を 2 つ $(V, g')$ に減らした．メモリは減ったが，同定した式の項が十分に減らず，1 ステップの計算量はかえって増えた．
- ニューラルネットワーク（NN）で区画モデルを再現する研究もある．Beniaguev ら [18] は，大脳皮質 5 層の錐体細胞の区画モデルについて，直前の一定時間に全シナプスへ入ったスパイクを入力とし，その時刻の細胞体のスパイクと膜電位を出力する NN を学習させた．再現には 5〜8 層の時間方向の畳み込み NN が必要だったが，NMDA 受容体を除くと隠れ層 1 つの NN で十分だった．この研究の目的は高速化ではなく，ニューロンの計算の複雑さを測ることである．
- Oláh ら [37] は，直前 64 ms の細胞体の膜電位と各シナプスへの入力を入力とし，次の時刻の膜電位を出力する NN（CNN-LSTM）で，大脳皮質のニューロンの区画モデルを置き換えた．予測した膜電位を次の時刻の入力に使って回しても，閾値以下の膜電位と発火を再現でき，学習していないシナプス入力にも汎化した．150 細胞の回路では，従来のシミュレータより 4 桁以上速く計算できた．
- Aguiar ら [17] は，エンコーダ，制御入力を受ける RNN，デコーダからなる NN で，HH 型モデルの任意の時刻の状態を出力する flow function を学習した．
- Burghi ら [34][35] は，膜電流を線形の状態空間モデルと NN で表すモデルを作り，実際の神経細胞の記録を予測した．学習方法として，教師強制などを比べている．
- NN の代理モデルを Tensor Core で計算した研究もある．Werneck ら [44] と dos Santos ら [45] は，活動電位の簡略モデル（FitzHugh–Nagumo モデル）などを NN で代理し，Tensor Core を使って推論した．長い時間回したときの誤差の積み重なりと安定性を比べている．
- NN を使わずに Tensor Core を使う方法として，de Oliveira ら [46] は，イオンチャネルをマルコフ連鎖の形で書いた心筋細胞のモデルを，Tensor Core で解いた．

**先行研究の検証データと評価方法**
<!-- 2026-12-10 追記．各研究が「何の入力で確かめ，何で測ったか」．学習と同じ分布の入力で確かめたか，違う入力（汎化）でも確かめたかを分けて書いた -->

| 文献 | 対象 | 学習の入力 | 検証・テストの入力 | 評価指標 | 予測値を次の入力に使ったか |
|---|---|---|---|---|---|
| 棟近 [15] | HH | 10 ms ごとに一様乱数 [0, 20] で変わる階段電流，900 ms | 定常電流 5, 10, 15 と，学習と同じ電流．学習・テストの分割なし | 膜電位の波形の目視．演算数・指数演算数・実時間 | 回した（同定した式を積分） |
| Brunton ら [16] | Lorenz 系，円柱後流など | 軌道のデータ（微分の推定に雑音を足した場合も） | 学習から外した初期値の軌道（円柱後流） | 軌道の誤差の時間変化，係数の誤差 | 回した |
| Aguiar ら [17] | HH 型（Pospischil 型，4 変数）と 2 細胞 | 100 ms ごとに一様乱数 [0, 1] µA で変わる階段電流，初期値も一様乱数，500 ms × 800 本 | 同じ作り方の軌道を 60/20/20% に分けたテスト（学習と同じ分布） | 1-ノルムの損失．図は学習より長い 1,000 ms まで | flow function なので時刻を直接出す |
| Beniaguev ら [18] | 大脳皮質 5 層錐体細胞の区画モデル | 全シナプスへのスパイク入力 | 学習と同じ作り方のテスト | スパイクの予測の AUC（0.991 以上をよい近似とする），細胞体の膜電位の RMSE（0.58〜0.71 mV），説明率 | 戻さない（入力はシナプス入力だけ） |
| Oláh ら [37] | 単一区画と区画モデル（NEURON） | 量子的なシナプス入力（興奮 2.5 nS，抑制 8 nS），1 kHz | 学習と違う入力：量子サイズ 0.1〜3.5 nS，入力の間隔 2〜10 ms，ランダムな重み，興奮・抑制の比 2:1 と 1:2 | 説明率，相関係数（0.77〜0.81），スパイクの precision・recall（窓 10 ms），時刻のずれ（0.24 ± 0.79 ms） | 回した（500 ms，最長 25 s） |
| Burghi ら [34] | HH のシミュレーションと，実際のカニの STG ニューロン | OU 過程の電流を注入（約 96 s，0.1 ms ごと） | 同じ標本で約 30 分後に取った別の試行（同じ型の刺激） | フィルタしたスパイク列どうしの比較 | 回した（記録した膜電位を入れない） |
| Burghi ら [35] | 実際の GM ニューロン 2 個を dynamic clamp でつないだ回路 | 平均が 0 でない OU 過程の電流（2 試行） | 1 試行の最後の 25%（学習と同じ OU） | スパイク列の修正コサイン類似度（教師強制 0.73，multiple shooting 0.8） | 回した |
| Landsmeer ら [43] | 下オリーブ核の HH 型モデル（3 区画，ギャップ結合） | （NN なし．式のまま解く） | 外部電流なしの自発振動．強い外部電流とパラメータのばらつきを足した負荷試験 | CPU（FP32）との細胞体の膜電位の差（10 s，1 ms ごと） | — |
| Werneck ら [45] | FitzHugh–Nagumo | 時刻，初期値，外部電流を入力にして，Euler 法（0.01 ms）の解に合わせる | 学習と別に作ったデータ 100,000 個 × 50 ms（パラメータ空間を均等に） | 平均絶対誤差，推論時間（TensorRT で最大 1.8 倍） | 1 ステップを学習した型（ITNN）だけ回した．誤差の積み重なりでずれる，不安定な平衡点に落ちる |
| de Oliveira ら [46] | マウス心室筋（Bondarenko モデル） | （NN なし．式のまま解く） | 初期値を少しずつ変えた 1,000〜100,000 個を 20 s | 倍精度の CPU との RMSE（10⁻³ 以下） | — |
| 小林ら [8][33] | 小脳の区画モデル（プルキンエ細胞など） | （NN なし．式のまま解く） | 細胞体への定電流 0.5〜3.0 nA を約 1 s（原著論文と同じ条件）と 0.1 nA．回路では苔状線維を 30 Hz / 5 Hz で発火 | 原著論文の図との目視，Crank–Nicolson 法との膜電位の平均二乗誤差（入力のある期間） | — |
| Kumbhar ら [51]，Abi Akar ら [52] | NEURON 互換のシミュレータ | （NN なし） | Traub など 5 つの回路 [51]．リング回路と 1 万結合の回路 [52] | NEURON と同じ結果になること [51]．単一細胞の膜電位，次にスパイク列（周波数と位相）を NEURON と比べた [52] | — |
| Jolivet ら [31] | ラット大脳皮質 5 層錐体細胞（in vitro の記録） | OU 過程の電流（相関時間 1 ms，平均 0〜650 pA，標準偏差 0〜350 pA，6.8 s ずつ）を 4 回ずつ注入．全体の約 2/3 | 残りの約 1/3（学習と別の電流．平均・標準偏差の組が違う） | Γ（窓 ±2 ms）を，同じ電流を繰り返し入れたときの細胞自身の Γ（固有の再現性 R = 0.22〜0.89）で割って平均した Γ_A | 単純なモデルを回して比べた |

- 検証の入力は，学習と同じ作り方（同じ分布）のものが多い [17][18][35]．学習と違う入力で汎化を確かめたのは Oláh ら [37]（シナプスの強さ・間隔・興奮と抑制の比）で，Jolivet ら [31] も平均・標準偏差の組が違う電流でテストした．
- 入力の種類は大きく 3 つある．(1) 階段・定電流 [8][15][17]，(2) OU 過程の電流 [31][34][35]，(3) シナプス入力（スパイク列）[18][37]．
- スパイク時刻の評価は，窓を決めて一致を数える方法が多い（Γ の窓 ±2 ms [31]，precision・recall の窓 10 ms [37]）．Jolivet らは，Γ が窓 2〜12 ms でほぼ変わらないこと（[31] 図 1A），予測の発火数が多すぎても Γ が高く出るので発火率も確かめる必要があること（[31] 図 1B），揺らぎの強い電流ほど細胞の発火の再現性が高く，定電流に近いと低いこと（[31] 図 3）を示した．
- 1 ステップの写像を学習して回すモデルでは，誤差の積み重なりで時刻がずれる，回すと発散するといった失敗が報告されている [45]．
<!-- 確認：
- [15][17] は references/reviews/ のまとめ（出典つき）から．[15] p.7 Algorithm 2，p.17 §4.4.1，表 4.2．[17] p.8–9 §4.1，図 2・3
- [16] は arXiv 版（1509.03580）の HTML．前半は本文，§4.3 の「学習から外した軌道」（図 10）と雑音の大きさは要約でしか確かめていない
- [18] の指標の値は bioRxiv 第 2 版の本文で確かめた（前回）．入力の詳細（シナプス数・発火率・時間）は今回本文に届かず未確認
- [37] Fig 1E–K，Fig 2A–D，Methods「Statistics」（窓 10 ms）は本文．80/10/10% の分割と速度の数字は要約だけ
- [34] は PNAS 版（PMC12358897）．LP の学習（図 3 の説明，約 96 s）と検証（図 3C，試行 2・3 は SI 図 S2）は本文．HH の学習（75 s × 3 本）と検証（ランプのオフセット −5 µA）と評価の式（式 17）は要約だけ
- [35] §2.2.1–2.2.4，§3.4.1，図 2・3 は本文．§3.4・§4 の一部は要約だけ
- [43] は arXiv HTML 版．モデルと積分（§III）は本文．検証（§V-A3，§VI-C 図 4，§VI-D）の数字は要約だけ
- [44]（Chaos 2026）は本文が読めず，表に入れていない．[45] は CinC 2025 の PDF 本文（p.1–4，図 1–4）で確かめた．対象は FitzHugh–Nagumo で合っていた
- [46] は CinC 2025 の PDF 本文（p.2 §2.3，p.3–4 表 1・2，p.4 の RMSE）
- [8] は博士論文 p.33 §3.2.7，p.34–35 図 3.4–3.6．[33] 本文は読んでいない
- [51] は本文に検証方法の記述がなく，要旨の「NEURON と同じ結果」だけ．[52] は §V-A3
- [31] は J Neurosci Methods の PDF 本文．p.418 §2.1 式 (1)，p.418–419 §2.2–2.3 式 (2)(3)・図 1–3，p.422 表 1・2，p.423 第 4 節
- [30] Kistler らの本文（比べた電流）は読めていない -->

**残された課題**
- 1 ステップずつ時間を進める代理モデルは，予測値を次の時刻の入力に使う [20]．1 ステップの誤差が小さくても，長い時間回すと誤差が積み重なり，発火の時刻がずれる [45]．
- 調べた範囲では，HH や区画モデルのような詳しいニューロンモデルの代理モデルについて，スパイク時刻の精度と GPU 上の速度を合わせて評価した研究は見当たらない．
<!-- 確認：
- [33] の中身は，小林 [8] の概要（p. 1）での説明に基づく．[33] 本文は読んでいない
- [18] Beniaguev：入出力と「5〜8 層」は Neuron 版の要旨（PubMed 34380016）と bioRxiv 第 2 版（2020-03-19）の本文で確かめた．[37] Oláh：入出力（直前 64 ms）と「4 桁以上」は eLife 版の本文（Europe PMC，PMC9640191）で確かめた
- [17] の対象は論文版の HH 型モデル（Pospischil 型 [12]，パラメータは [13]）．本研究の HH とは式が違う
- [44] は Google Scholar の要旨と抜粋でしか確かめていない．[45] は CinC 2025 の PDF 本文で確かめた（対象は FitzHugh–Nagumo）．[45] で Tensor Core を使うのは TensorRT による推論
- 「見当たらない」は，OpenAlex・arXiv・Google Scholar で調べた範囲の話（2026-12-02）．断定しない書き方にしている -->

### 本研究の方針
- 元のモデルの 1 ステップ（陽的オイラー法）を NN で置き換える．NN の計算は行列積なので，多数のニューロンをまとめて GPU で計算でき，Tensor Core（行列積専用の演算器）[38][39] も使える．
- 区画モデルの前に，区画が 1 つの HH モデル [10] で作り方を確かめる．本番は Traub の 19 区画モデル [11] である．
- 学習では正解の状態を入力に使う（教師強制）が，使うときは予測値を入力に使う [20]．この違いで誤差が積み重なる問題を，DAgger [28]（モデルを動かして実際に通った状態を集めて学習し直す方法）で抑える．

## 目的
- **小目的：** HH モデルの 1 ステップを NN で置き換え，予測値を次の時刻の入力に使って長時間回しても，スパイク時刻を再現できる作り方を見つける．
- **検証する仮説：**
  - 仮説 1（記憶）：HH は $(V, m, h, n)$ が分かれば次の状態が決まる．状態をすべて入力に使えば，RNN の隠れ状態（記憶）は要らない．
  - 仮説 2（分割）：HH の式の構造（速度定数・ゲート・膜電位）に沿って NN を分けると，精度が上がる．
- **達成目標：** 学習に使っていない電流で，スパイク時刻（±2 ms）がすべて一致する本数と，一致度 Γ [30][31] で評価する．

## 方法
### 対象モデル（Hodgkin–Huxley）
- 膜を RC 回路とみなし [9]，Na・K・リークの 3 つの電流で膜電位 $V$ を表す [10]．

$$
C_m \frac{dV}{dt} = I(t) - \bar g_{\mathrm{Na}} m^3 h (V - E_{\mathrm{Na}}) - \bar g_{\mathrm{K}} n^4 (V - E_{\mathrm{K}}) - g_L (V - E_L)
$$

$$
\frac{dx}{dt} = \alpha_x(V)(1 - x) - \beta_x(V)\,x \qquad (x = m, h, n)
$$

- $m, h, n$ はゲート変数，$\alpha_x, \beta_x$ は膜電位で決まる速度定数である．パラメータは静止電位 −65 mV の表記に合わせた（$C_m = 1\ \mu\mathrm{F/cm^2}$，$\bar g_{\mathrm{Na}} = 120$，$\bar g_{\mathrm{K}} = 36\ \mathrm{mS/cm^2}$，$E_{\mathrm{Na}} = 50$，$E_{\mathrm{K}} = -77\ \mathrm{mV}$ など．`src/neuron/hh.py`）．
- 陽的オイラー法 [27] で，時間刻み $\Delta t = 0.01$ ms で解く．

![HH モデルのシミュレーション](docs/images/hodgkin_huxley_simulation.png)

### 代理モデルが置き換えるもの
- オイラー法の 1 ステップ $(V, m, h, n)(t),\ I(t) \to (V, m, h, n)(t + \Delta t)$ を NN で置き換える．
- NN は状態の増分 $(\Delta V, \Delta m, \Delta h, \Delta n)$ を出し，それを今の状態に足して次の状態にする．
- 外から与えるのは入力電流 $I(t)$ と初期状態だけである．2 ステップ目からは，NN の予測した状態を次の時刻の入力に使う．

### 比べた 4 つのモデル（2×2）
- 記憶（RNN の隠れ状態）の有無と，NN を 1 個にするか HH の式に沿って 3 個に分けるかで，4 つのモデルを作った．

| | 記憶なし | 記憶あり（隠れ状態 $W_{hh}$）|
|---|---|---|
| **1 個** | A：Markov MLP（256×3） | B：RNN 1 個（128×2 + $W_{hh}$）[22] |
| **3 個に分割** | C：MLP 3 個（128×2 × 3） | D：RNN 3 個（隠れ状態 64 × 3） |

- 各 NN の入力と出力：

| モデル | NN | 入力 | 出力 |
|---|---|---|---|
| A，B | 1 個 | $V, m, h, n, I$ | $\Delta V, \Delta m, \Delta h, \Delta n$ |
| C，D | 1 個目（速度定数） | $V$ | $\alpha_m, \beta_m, \alpha_h, \beta_h, \alpha_n, \beta_n$ |
| | 2 個目（ゲート） | 速度定数 6 個，$m, h, n$ | $\Delta m, \Delta h, \Delta n$ |
| | 3 個目（膜電位） | $m, h, n, V, I$ | $\Delta V$ |

- D の 3 個目には，時刻 $t$ のゲート $m, h, n$ を入れる（3 つの RNN を同じ時刻の値で並列に動かす）．

![4 つのモデルの構成](docs/images/slide_architectures.svg)

### 教師データと学習
- 正解は HH の式から直接計算する．状態が分かれば，正解の 1 ステップ（オイラー法の増分）が計算できる．
- 学習に使う状態は，次の電流で HH を動かした軌道から集めた（`experiments/mlp3/currents.py`）．
  - 通常の電流：切り替わる一定の水準，OU 過程（平均に戻ろうとする揺らぎ）の揺らぎ，短いパルスを重ねたもの．
  - 苦手な電流：長い一定の電流や閾値付近の揺らぎなど，間違えやすい場面を多く含むもの．
- まず，教師の状態に小さな雑音を足して学習する [29]．少しずれた状態からも正しい 1 ステップを出せるようにするためである．ΔV は相対誤差で測る．
- 次に DAgger [28][36] を 3 回行う．モデルを動かして実際に通った状態を集め，そこでの正解を HH の式で付けて学習データに足し，学習し直す．
- 最適化は Adam [26] を使った．

### 評価
- **指標：** スパイク時刻が ±2 ms 以内ですべて一致した電流の本数と，スパイク時刻の一致度 Γ（coincidence factor）[30][31]．Γ は 1 なら完全に一致，0 なら偶然と同じ程度である．発散した本数も数えた．
- **モデルの選び方：** 各モデルの最良の設定は，検証用の 17 本の電流だけで選んだ．選び方は最終テストの前に決めて commit した（`results/final/selection.json`）．
- **最終テスト：** 54 本の電流で，4 つのモデルに 1 回だけ行った．閾値付近，過渡応答，追従，揺らぎ，学習範囲の外（各 10 本）と，OU 過程の電流 20 s [31]（4 本）である．
- **速度：** V100 GPU [38] で，CUDA Graph を使って 1 ステップの時間を測った．同時に計算するニューロン数 $B$ を変えた．

## 結果
### 4 モデルの最終テスト
- 4 つのモデルとも，54 本で発散はなかった．C（MLP 3 個）が，スパイク時刻がすべて一致した本数と Γ の両方で最も高かった．

| モデル | すべて一致した本数 | Γ |
|---|---|---|
| A：Markov MLP | 37 / 54 | 0.911 |
| B：RNN 1 個 | 38 / 54 | 0.936 |
| C：MLP 3 個 | **45 / 54** | **0.953** |
| D：RNN 3 個 | 30 / 54 | 0.786 |

![最終テストの Γ](results/final/fig_gamma_54.png)
<!-- 注意：
- B は seed 0 の値．seed 1・2 は検証で W_hh = 0 の重みが選ばれ，実質 Markov MLP になった（Γ 0.877）．A・C・D は seed 1 本なので，ばらつきは出せない
- 2026-12-10 に，採点とモデル選びからゆっくりしたランプと sin の電流を外すと決めた（HH 自身が非常に小さな雑音で発火の時刻を変えるため）．最終テスト 54 本の扱いは未決定．決まったらこの節を直す -->

### 電流のグループごとの結果
- グループごとの Γ：

| グループ | A | B | C | D |
|---|---|---|---|---|
| 閾値付近 | 0.982 | 0.975 | 1.000 | 0.712 |
| 過渡応答 | 1.000 | 1.000 | 1.000 | 1.000 |
| 追従 | 0.832 | 0.888 | 0.771 | 0.680 |
| 揺らぎ | 0.972 | 0.975 | 0.983 | 0.962 |
| 学習範囲の外 | 0.742 | 0.829 | 0.999 | 0.524 |
| OU 電流 20 s | 0.974 | 0.967 | 0.976 | 0.923 |

- C は，学習範囲の外で Γ 0.999 と，ほかのモデル（0.524〜0.829）より高かった．追従では C が 0.771 で，A・B より低かった．

### 計算速度
- 1 ステップの時間（µs，V100，CUDA Graph）：

| 同時に計算するニューロン数 $B$ | HH（陽的オイラー法） | Markov MLP 128×2 | MLP 3 個 |
|---|---|---|---|
| 1,024 | 200 | **76** | 197 |
| 65,536 | **272** | 1,574 | 4,305 |

- $B$ = 1,024 では代理モデルの方が速く，$B$ = 65,536 では HH が 5〜16 倍速かった．
- Tensor Core（fp16）を使うと，MLP は 1.6〜1.7 倍速くなった（Markov MLP 128×2：1,574 → 930 µs）．Γ の変化は，fp64 を fp32 にしただけで生じる差（最大 0.04）と同じ程度だった．

![計算速度](results/final/fig_c_speed.png)

## 考察
- **記憶が要らなかった理由：** HH は状態 $(V, m, h, n)$ をすべて入力に使えば次の状態が決まる（マルコフ性）．このため，隠れ状態に過去を覚えさせる必要がない．B で $W_{hh}$ が効いたのは seed 0 だけだった．
- **分割が MLP では効き，RNN では効かなかった理由：** C は最良，D は最下位だった．原因の候補はまだ絞れていない．C は学習範囲の外で Γ 0.999 と高く，HH の式の構造に沿って分けたことで，学習していない電流にも外れにくくなった可能性がある．
- **DAgger が効いた理由：** 教師の軌道だけで学習すると，予測値を入力に使ううちに少しずれた，教師が通らない状態で誤差が大きくなる [28][36]．DAgger はその状態を学習データに足す．教師強制などの学習法の比較 [35] とも合う．
- **速度：** $B$ が小さいときは，HH の要素ごとの小さな計算でカーネルを起動する手間が支配的である．$B$ が大きいときは，代理モデルの行列積の量（1 ニューロン・1 ステップあたり約 3.5 万 FLOP）が支配的になる [40]．小さな MLP の全層を 1 つのカーネルで計算する方法 [41] で改善できる可能性がある．
- **fp16：** 予測値を次の入力に使うと，小さな丸めの差もスパイク時刻のずれに育つ [42]．そのため fp32 でも Γ が最大 0.04 変わり，fp16 の差はその範囲に収まった．

## まとめと今後
- HH モデルの 1 ステップを NN で置き換え，MLP 3 個と DAgger で，学習に使っていない 54 本のうち 45 本でスパイク時刻をすべて再現した．仮説 1（記憶は要らない）は支持された．仮説 2（分割）は MLP では支持されたが，RNN では支持されなかった．
- HH は 1 ニューロンあたりの計算が軽いので，同時に計算するニューロンが多いと代理モデルより速い．代理モデルで速度の利点を出すには，1 ニューロンの計算が重い区画モデルで比べる必要がある．
- **今後：**
  - Traub の 19 区画モデルへの移植．区画ごとの Markov MLP と DAgger を使い，重みの共有の仕方（全区画で共有，チャネルの種類ごと，区画ごと）を比べている．
  - 元のモデルを GPU で解く方法 [33] との速度の比較．
  - 区画をまとめて状態を減らす代理モデル [18][37] で，さらに速くする．

## フォルダ構成

```
.
├── src/          研究コードのライブラリ部分
├── experiments/  実験スクリプト
├── data/         教師データ
├── results/      実験の出力
├── thesis/       卒業論文と発表スライド
├── docs/         README 用の図・設計メモ
├── notes/        勉強ノート
├── references/   関連論文と論文紹介
└── PROGRESS.md   進捗
```

## 実行方法

```bash
uv sync
```

## 参考文献
<!-- 形式：著者, 題目, 雑誌名, 巻, ページ, 年．リストの文献はすべて本文で引用する．使わなかったものは消して番号を詰める -->
<!-- ★ の付け方：references/ に PDF，または references/reviews/ にまとめがあるもの -->

<!-- 背景：脳とニューロンのモデル -->
[1] ★ 山﨑匡, 五十嵐潤, はじめての神経回路シミュレーション：1 ニューロンからヒト全脳モデルまで, 森北出版, 2021. サンプルコード：https://github.com/numericalbrainorg/snsbook
<!-- 使ったこと：本書のまえがき（脳はスパイクをやりとりするニューロンの巨大なネットワーク／全部は計測できない／だからシミュレーションで再現・予測する）が，README 冒頭と「背景」の最初の段落の流れにそのまま使える．ほかに，スパイクと脳の情報処理 pp. 56–61，Traub モデルと C 言語の実装 第 3 章（図 3.20 を再現，code/part1/multi/traub.c を src/neuron/traub.py に移植），GPU 並列化 第 15 章（Traub を多数並べて GPU で解く計画）．メモは references/reviews/hajimete_neural_circuit_sim/ -->

[2] E. R. Kandel ら, カンデル神経科学 第 2 版, メディカル・サイエンス・インターナショナル, p. 57, 2022.
<!-- 使ったこと：前の版でヒトの脳のニューロン数（約 10^11 個）の出典にしていた．今は [55] の 860 億個に置き換えたので，本文では引用していない．使わないなら消して番号を詰める -->

[3] A. Gidon et al., Dendritic action potentials and computation in human layer 2/3 cortical neurons, Science, 367(6473), pp. 83–87, 2020. doi: [10.1126/science.aax6239](https://doi.org/10.1126/science.aax6239)
<!-- 使ったこと：樹状突起が XOR のような非線形演算をする例．Multi-Compartment モデルが必要な理由 -->

[4] T. Branco, B. A. Clark, M. Häusser, Dendritic discrimination of temporal input sequences in cortical neurons, Science, 329(5999), pp. 1671–1675, 2010. doi: [10.1126/science.1189664](https://doi.org/10.1126/science.1189664)
<!-- 使ったこと：樹状突起が入力の時間順序を弁別する例．[3] と並べて引用 -->

[5] ★ G. Cirtala, E. De Schutter, Branch-specific clustered parallel fiber input controls dendritic computation in Purkinje cells, iScience, 27(9), 110756, 2024. doi: [10.1016/j.isci.2024.110756](https://doi.org/10.1016/j.isci.2024.110756)
<!-- 使ったこと：ゼミで紹介した論文．Purkinje 細胞の枝ごとの入力が樹状突起の計算を変える（空間形状が計算に効く例）．背景で [3][4] と並べるか，考察の Multi-Compartment への展望で使う -->

[6] ★ Y. Kuniyoshi et al., Embodied bidirectional simulation of a spiking cortico-basal ganglia-cerebellar-thalamic brain model and a mouse musculoskeletal body model distributed across computers including the supercomputer Fugaku, Frontiers in Neurorobotics, 17, 1269848, 2023. doi: [10.3389/fnbot.2023.1269848](https://doi.org/10.3389/fnbot.2023.1269848)
<!-- 使ったこと：富岳を使ったマウス全脳と身体の分散シミュレーション．大規模脳シミュレーションの現状と計算資源の重さの例（出典不明のスライドに載っていた脳モデルの図を調べたもの．references/reviews/survey_kuniyoshi2023_figure.md） -->

[7] T. Kobayashi et al., Development of a lightweight and customizable biophysical neuron simulator, 2024. https://researchmap.jp/tairakobayashi/presentations/48836360
<!-- 使ったこと：マウス脳規模の Multi-Compartment モデルは富岳でも扱いきれない，の出典．計算コストを下げる動機 -->

[8] ★ 小林泰良, 空間形状を持つニューロンモデルを用いた神経回路シミュレーション研究, 博士論文, 電気通信大学大学院 情報理工学研究科, 2022.
<!-- 使ったこと：序論 pp. 3–5 の流れ（計算神経科学 → 富岳でのヒトの規模のシミュレーションはシングルコンパートメント → 形の重要性 → 区画モデルは数十〜数百倍の計算量で次の世代のスパコンが必要 → 最新のシミュレータでも長時間の計算は現実的でない，メモリウォール）を背景に使った．数十〜数百倍は p. 4 第 2 段落と概要 p. 1 第 2 段落（前の版の「p. 17」は誤り）．時間計算量の評価方法（T × c_step × f(B) の分解，B を変えた計測）を Traub の計画に取り入れた -->

[9] 宮川博義, 井上雅司, ニューロンの生物物理 第 2 版, 丸善出版, 2013.
<!-- 使ったこと：膜を RC 回路とみなす説明（卒論の基礎知識の節） -->

[10] ★ A. L. Hodgkin, A. F. Huxley, A quantitative description of membrane current and its application to conduction and excitation in nerve, The Journal of Physiology, 117(4), pp. 500–544, 1952. doi: [10.1113/jphysiol.1952.sp004764](https://doi.org/10.1113/jphysiol.1952.sp004764)
<!-- 使ったこと：代理モデルの対象．式・パラメータは src/neuron/hh.py．代理モデルの作り方を確かめる段階のモデル -->

[11] ★ R. D. Traub, R. K. S. Wong, R. Miles, H. Michelson, A model of a CA3 hippocampal pyramidal neuron incorporating voltage-clamp data on intrinsic conductances, Journal of Neurophysiology, 66(2), pp. 635–650, 1991.
<!-- 使ったこと：本番の対象（CA3 錐体細胞，19 区画）．[1] の C 言語版を NumPy に移植．速度比較はこのモデルで行う -->

[12] M. Pospischil et al., Minimal Hodgkin–Huxley type models for different classes of cortical and thalamic neurons, Biological Cybernetics, 99(4–5), pp. 427–441, 2008.
<!-- 使ったこと：flow function 論文 [17] の実験で使っている HH 型モデルの形．論文コードを動かしたときの対象モデル（本研究の HH とは式が違うので直接比べられない理由） -->

[13] A. G. Giannari, A. Astolfi, Model design for networks of heterogeneous Hodgkin–Huxley neurons, Neurocomputing, 496, pp. 147–157, 2022.
<!-- 使ったこと：[12] のパラメータの出典（flow function 論文の設定） -->

[14] R. Sepulchre, G. Drion, A. Franci, Excitable behaviors, Emerging Applications of Control and Systems Theory, Springer, pp. 269–280, 2018.
<!-- 使ったこと：flow function 論文の導入で引用されている，スパイキング系は連続と離散の性質をあわせ持つという説明．背景で「なぜスパイクの再現が難しいか」に使える -->

<!-- 先行研究：代理モデル -->
[15] ★ 棟近春樹, Hodgkin-Huxley モデルの計算コスト削減を目指したサロゲートモデルの開発, 卒業論文, 山口大学 理学部 物理・情報科学科, 令和 6 年度.
<!-- 使ったこと：直接の先行研究．SINDy + 主成分分析で HH の状態変数を 4 → 2 に減らしたが，式の項が増えて時間計算量はかえって増えた．本研究の評価条件（教師電流・評価電流・演算回数の数え方）はこの卒論に合わせた -->

[16] S. L. Brunton, J. L. Proctor, J. N. Kutz, Discovering governing equations from data by sparse identification of nonlinear dynamical systems, Proceedings of the National Academy of Sciences, 113(15), pp. 3932–3937, 2016.
<!-- 使ったこと：[15] が使った SINDy の原論文 -->

[17] ★ M. Aguiar, A. Das, K. H. Johansson, Learning flow functions of spiking systems, Proceedings of the 6th Annual Learning for Dynamics and Control Conference (L4DC), PMLR 242, pp. 591–602, 2024.
<!-- 使ったこと：flow function（encoder + control-RNN + decoder）で HH の代理モデルを作った先行研究．論文コードを学内サーバで動かした（results/flow_learning/）．比較候補の 3 パターンの 1 つ -->

[18] D. Beniaguev, I. Segev, M. London, Single cortical neurons as deep artificial neural networks, Neuron, 109(17), pp. 2727–2739, 2021.
<!-- 使ったこと：1 個のニューロンの入出力を5〜8 層の時間方向の畳み込み NN（TCN）で再現した先行研究．NN でニューロンを代理できる根拠 -->

[19] R. T. Q. Chen, Y. Rubanova, J. Bettencourt, D. Duvenaud, Neural ordinary differential equations, Advances in Neural Information Processing Systems (NeurIPS), 31, 2018.
<!-- 使ったこと：Neural ODE．微分方程式の右辺を NN にする別の作り方として検討した（本研究は Euler の 1 ステップを NN に置き換える方を選んだ）．考察で触れるなら使う -->

[20] ★ K. S. Narendra, K. Parthasarathy, Identification and control of dynamical systems using neural networks, IEEE Transactions on Neural Networks, 1(1), pp. 4–27, 1990. doi: [10.1109/72.80202](https://doi.org/10.1109/72.80202)
<!-- 使ったこと：学習時に正解を入力する series-parallel 型（教師強制）と，自分の予測値を次の時刻の入力に使う parallel 型の区別の出典．教師強制だけでは，予測値を入力に使って回したときに崩れる，という本研究の問題設定の根拠 -->

<!-- 方法：RNN と学習 -->
[21] 巣籠悠輔, 詳解ディープラーニング 第 2 版：TensorFlow/Keras・PyTorch による時系列データ処理, マイナビ出版, pp. 255–277, 2019.
<!-- 使ったこと：RNN の勉強と sin 波の実験（第 5 章 pp. 255–277）．NumPy 版 RNN の設計はこの章に合わせた -->

[22] J. L. Elman, Finding structure in time, Cognitive Science, 14(2), pp. 179–211, 1990.
<!-- 使ったこと：Elman 型 RNN（隠れ状態を次の時刻に持ち越す）．モデル B（RNN 1 個，W_hh）と D（RNN 3 個）の形 -->

[23] P. J. Werbos, Backpropagation through time: What it does and how to do it, Proceedings of the IEEE, 78(10), pp. 1550–1560, 1990.
<!-- 使ったこと：BPTT．NumPy で自作した逆伝播の根拠 -->

[24] ★ Z. C. Lipton, J. Berkowitz, C. Elkan, A critical review of recurrent neural networks for sequence learning, arXiv:1506.00019, 2015.
<!-- 使ったこと：ゼミで紹介した RNN の総説（10/16）．RNN・LSTM の背景説明 -->

[25] A. M. Saxe, J. L. McClelland, S. Ganguli, Exact solutions to the nonlinear dynamics of learning in deep linear neural networks, International Conference on Learning Representations (ICLR), 2014.
<!-- 使ったこと：W_hh を直交行列で初期化した根拠 -->

[26] D. P. Kingma, J. Ba, Adam: A method for stochastic optimization, International Conference on Learning Representations (ICLR), 2015.
<!-- 使ったこと：最適化に Adam を使った根拠 -->

[27] 峯村吉泰, C と Java で学ぶ数値シミュレーション入門, 森北出版, pp. 155–157, 2008.
<!-- 使ったこと：陽的オイラー法の説明（pp. 155–157）．HH・Traub の数値計算と，代理モデルが置き換える 1 ステップ -->

<!-- 方法：予測値を入力に使って回すときのための学習 -->
[28] ★ S. Ross, G. J. Gordon, J. A. Bagnell, A reduction of imitation learning and structured prediction to no-regret online learning, Proceedings of the 14th International Conference on Artificial Intelligence and Statistics (AISTATS), PMLR 15, pp. 627–635, 2011.
<!-- 使ったこと：★ 学習で最も効いた考え方．教師の軌道だけで学習すると，予測値を入力に使って回すうちに少しずれた「教師が通らない状態」で誤差が膨らむ（共変量シフト）．DAgger は，今のモデルを，予測値を入力に使いながら回して実際に通った状態を集め，そこでの正解を付けて学習データに足し，学習し直すことを繰り返す．HH は状態が分かれば正解の 1 ステップを式から計算できるので，エキスパートの役を HH の式がそのまま務める．実装は hh_improve.py（--dagger，--dagger-n 256，--dagger-ms 1000 など），experiments/mlp3，hh_rnn3.py．最終テストに選んだ A（r8_mlp_hd_w256）と C（m3_hdf）は DAgger 3 回．Traub の学習（traub_mlp.py）にも移した．まとめは references/reviews/dagger/ -->

[29] A. Sanchez-Gonzalez et al., Learning to simulate complex physics with graph networks, Proceedings of the 37th International Conference on Machine Learning (ICML), PMLR 119, pp. 8459–8468, 2020.
<!-- 使ったこと：入力の状態に雑音を足して学習し，予測値を入力に使って回したときのずれに強くする考え方の出典（摂動した状態での事前学習）．Traub の計画の「入力の雑音と多段の損失を比べる」 -->

<!-- 評価：スパイク時刻の一致度 Γ，OU 電流 -->
[30] W. M. Kistler, W. Gerstner, J. L. van Hemmen, Reduction of the Hodgkin-Huxley equations to a single-variable threshold model, Neural Computation, 9(5), pp. 1015–1045, 1997.
<!-- 使ったこと：coincidence factor Γ（スパイク時刻の一致度）の定義．評価の主な指標 -->

[31] R. Jolivet et al., A benchmark test for a quantitative assessment of simple neuron models, Journal of Neuroscience Methods, 169(2), pp. 417–424, 2008.
<!-- 使ったこと：Γ の使い方と，OU 過程で揺らぐ電流での評価（モデル予測コンテスト）．テスト電流の OU と Γ の正規化はこれに合わせた -->

<!-- 背景：区画モデルの規模の例（棟近 [15] の引用から） -->
[32] K. Dover et al., FHF-independent conduction of action potentials along the leak-resistant cerebellar granule cell axon, Nature Communications, 7, 12895, 2016. doi: [10.1038/ncomms12895](https://doi.org/10.1038/ncomms12895)
<!-- 使ったこと：600 区画の小脳顆粒細胞モデル．棟近 [15] はこのモデルで代理モデルのメモリ量を見積もった．背景で「区画モデルは区画数が多く重い」ことの具体例に使える．番号は本文を書くときに並べ直す -->

<!-- 小林先生の博士論文の関連論文から -->
[33] T. Kobayashi, R. Kuriyama, T. Yamazaki, Testing an explicit method for multi-compartment neuron model simulation on a GPU, Cognitive Computation, 15(4), pp. 1118–1131, 2023（オンライン公開 2021）. doi: [10.1007/s12559-021-09942-6](https://doi.org/10.1007/s12559-021-09942-6)
<!-- 使ったこと：区画モデルを GPU で陽的に解く研究（小林先生の博士論文 第 3 章の元論文）．Traub の速度比較で，元のモデルを GPU で並列化して解く方法と比較相手の根拠にする -->

<!-- Learning flow functions [17] を引用している論文から -->
[34] T. Burghi, M. Ivanova, E. O. Morozova, H. Wang, E. Marder, T. O'Leary, Rapid, interpretable data-driven models of neural dynamics using recurrent mechanistic models, Proceedings of the National Academy of Sciences, 122(32), e2426916122, 2025. doi: [10.1073/pnas.2426916122](https://doi.org/10.1073/pnas.2426916122)
<!-- 使ったこと：膜電流を線形の状態空間モデル＋NN で表す Recurrent Mechanistic Models（RMM）．教師強制と multiple shooting で数秒〜数分で学習し，実際の神経細胞の記録を予測した．NN によるニューロンの代理モデルの近い先行研究．膜電位の式の形を残して電流を NN にする設計は，本研究のハイブリッド（cl_p_mlp）や分割型に近い -->

[35] T. Burghi, K. Schapiro, M. Ivanova, H. Wang, E. Marder, T. O'Leary, Quantitative prediction of intracellular dynamics and synaptic currents in a small neural circuit, Frontiers in Computational Neuroscience, 19, 1515194, 2025. doi: [10.3389/fncom.2025.1515194](https://doi.org/10.3389/fncom.2025.1515194)
<!-- 使ったこと：[34] の続報．教師強制・multiple shooting・generalized teacher forcing を速さと精度で比べ，収縮条件（ずれた軌道が戻る性質）があればこれらの学習方法が使えることを示した．教師強制だけでは予測値を入力に使って回したときに崩れるという本研究の問題と同じ論点で，DAgger [28] や，予測値を入力に使って回したときの損失での微調整と並べて引用できる．考察の「長時間回しても発散しない理由」にも使えるかもしれない -->

<!-- DAgger [28] を引用している論文から -->
[36] A. Venkatraman, M. Hebert, J. A. Bagnell, Improving multi-step prediction of learned time series models, Proceedings of the AAAI Conference on Artificial Intelligence, 29(1), 2015. doi: [10.1609/aaai.v29i1.9590](https://doi.org/10.1609/aaai.v29i1.9590)
<!-- 使ったこと：DaD（Data as Demonstrator）．時系列モデルを自分の予測で回し，ずれた状態から正しい軌道に戻るデータを足して学習し直す．DAgger を時系列の多段予測に使った手法で，本研究の DAgger の使い方とほぼ同じ構図．方法（学習）で [28] と並べ，考察で「なぜ DAgger が効いたか」の根拠にする -->

<!-- 区画モデルの代理モデル -->
[37] V. J. Oláh, N. P. Pedersen, M. J. M. Rowan, Ultrafast simulation of large-scale neocortical microcircuitry with biophysically realistic neurons, eLife, 11, e79535, 2022. doi: [10.7554/eLife.79535](https://doi.org/10.7554/eLife.79535)
<!-- 使ったこと：大脳皮質の錐体細胞の区画モデルを NN（CNN + LSTM）で置き換え，回路全体のシミュレーションを大きく速くした．本研究の最終目標（区画モデルの代理モデルで速くする）に最も近い先行研究．背景（先行研究）と，Traub での速度比較の考察で使う -->

<!-- Tensor Core と速度の評価 -->
[38] NVIDIA, NVIDIA Tesla V100 GPU Architecture, Whitepaper, 2017. https://images.nvidia.com/content/volta-architecture/pdf/volta-architecture-whitepaper.pdf
<!-- 使ったこと：学内サーバの GPU（V100）の仕様．Tensor Core は第 1 世代で，入力は FP16 のみ（足し合わせは FP32）．理論性能は FP16 の Tensor Core で約 125 TFLOPS，FP32 で約 15.7 TFLOPS．速度の評価の実験環境と，理論性能との比較に使う．引用するときはアクセスした日付を書く -->

[39] S. Markidis, S. W. D. Chien, E. Laure, I. B. Peng, J. S. Vetter, NVIDIA Tensor Core programmability, performance & precision, IEEE International Parallel and Distributed Processing Symposium Workshops (IPDPSW), pp. 522–531, 2018. doi: [10.1109/IPDPSW.2018.00091](https://doi.org/10.1109/IPDPSW.2018.00091)
<!-- 使ったこと：Tensor Core の使い方（WMMA・cuBLAS・CUTLASS）と速さ，FP16 で計算したときの誤差とその減らし方．代理モデルの行列積を Tensor Core に載せる根拠と，精度が落ちる理由の説明に使う -->

[40] S. Williams, A. Waterman, D. Patterson, Roofline: an insightful visual performance model for multicore architectures, Communications of the ACM, 52(4), pp. 65–76, 2009. doi: [10.1145/1498765.1498785](https://doi.org/10.1145/1498765.1498785)
<!-- 使ったこと：計算の速さを決めるのが演算かメモリ転送かを見分けるルーフラインモデル．HH の 1 ステップや小さな MLP はメモリ転送で律速されやすい．速度の評価で，代理モデルと元のモデルの速さの差を説明する土台 -->

[41] T. Müller, A. Evans, C. Schied, A. Keller, Instant neural graphics primitives with a multiresolution hash encoding, ACM Transactions on Graphics, 41(4), pp. 1–15, 2022. doi: [10.1145/3528223.3530127](https://doi.org/10.1145/3528223.3530127)
<!-- 使ったこと：幅 64〜128 の小さな MLP の全層を 1 つの GPU カーネルで計算する fully fused MLP（tiny-cuda-nn）．大量の点に同じ小さな MLP を掛ける計算で，Markov MLP（A）や MLP 3 個（C）を Tensor Core で速くする方法の根拠．速度の評価と今後に使う -->

[42] M. Hopkins, M. Mikaitis, D. R. Lester, S. B. Furber, Stochastic rounding and reduced-precision fixed-point arithmetic for solving neural ordinary differential equations, Philosophical Transactions of the Royal Society A, 378(2166), 20190052, 2020. doi: [10.1098/rsta.2019.0052](https://doi.org/10.1098/rsta.2019.0052)
<!-- 使ったこと：ニューロンモデルの ODE を低い精度の演算で解いたときの誤差と，確率的丸めによる改善．V100 の Tensor Core（FP16）で代理モデルを回したとき，発火時刻がどれだけずれるかを議論する根拠 -->

<!-- Tensor Core でニューロンを式のまま解いた研究 -->
[43] L. P. L. Landsmeer, M. Engelen, R. Miedema, C. Strydis, Tricking AI chips into simulating the human brain: A detailed performance analysis, Neurocomputing, 598, 127953, 2024. doi: [10.1016/j.neucom.2024.127953](https://doi.org/10.1016/j.neucom.2024.127953)（arXiv:2301.13637）
<!-- 使ったこと：下オリーブ核の HH 型モデル（細胞あたり 3 区画，ギャップ結合）を，GPU（Tensor Core）・TPU・IPU・GroqChip で式のまま解いた．12.5 万細胞で CPU 比 GPU 28 倍・TPU 1,208 倍．状態の更新は要素ごとの計算なので Tensor Core はほぼ使われず，TF32 など精度を落とした演算では誤差が出て「今の形では脳シミュレーションに使えない」と結論している．背景（式のままでは発火の計算を Tensor Core に載せられない）と，本研究の新しさ（式を NN の行列積に置き換えて Tensor Core に載せる）の根拠．考察では，本研究の fp16 での Γ の低下（fp32 のばらつきと同程度）と比べる -->

<!-- NN の代理モデルを Tensor Core で計算した最も近い先行研究（dos Santos らのグループ）．中身は Google Scholar の要旨・抜粋でしか確かめていないので，本文を読んで直す -->
[44] Y. B. Werneck, B. M. Rocha, R. S. Oliveira, R. W. dos Santos, Neural network surrogates for action potentials, Chaos: An Interdisciplinary Journal of Nonlinear Science, 36(5), 053136, 2026. doi: [10.1063/5.0322725](https://doi.org/10.1063/5.0322725)
<!-- 使ったこと：FitzHugh–Nagumo（活動電位の 2 変数の簡略モデル）を，順伝播 NN・PINN・RNN で代理し，長時間回したときの誤差の積み重なりと安定性を比べた．Tensor Core による速度向上は小さいという趣旨の記述がある．本研究に最も近い先行研究．違い：本研究は HH（4 変数）と Traub の区画モデルが対象，スパイク時刻（Γ）で評価，DAgger で予測値を入力に使って回すときの誤差の積み重なりを抑える，記憶の有無 × 分割の 2×2 で比べる -->

[45] Y. B. Werneck, B. M. Rocha, R. S. Oliveira, R. W. dos Santos, Neural network models as surrogates of classical ordinary differential equations for reduced-order single-cell electrophysiology, Computing in Cardiology, 52, 2025. doi: [10.22489/cinc.2025.404](https://doi.org/10.22489/cinc.2025.404)
<!-- 使ったこと：単一細胞の電気生理の ODE を NN で代理し，TensorRT で Tensor Core を使って推論した．「発火の式を NN に置き換えて Tensor Core で計算する」という本研究の発想の先行例．[44] と並べて引用し，本研究の新しさを「区画モデルまで含めた生物物理モデル」「スパイク時刻の精度」「DAgger」に絞って書く根拠にする -->

<!-- 比較用：NN を使わずに Tensor Core を使う方法 -->
[46] J. V. C. de Oliveira, J. M. Gomes, M. Lobosco, R. W. dos Santos, Solving cardiac electrophysiology models based on the Markov-chain formulations with Tensor Cores, Computing in Cardiology, 52, 2025. doi: [10.22489/cinc.2025.176](https://doi.org/10.22489/cinc.2025.176)
<!-- 使ったこと：イオンチャネルをマルコフ連鎖（チャネルの状態どうしの遷移）の形で書くと，膜電位を固定すれば状態の更新が「遷移行列 × 状態ベクトル」の線形な計算になるので，式のまま Tensor Core で解いた（NN を使わない方法）．
本研究でこの方法を取らない理由（本文を読んで確かめる）：
1. 対象の式の形が違う．HH と Traub は HH 型のゲート（m, h, n などが互いに独立に開閉する式）で書かれている．マルコフ連鎖の形に書き直すと状態の数が増え（HH の Na チャネルは m^3 h が 8 状態になる），計算はかえって増える．マルコフ連鎖の方法が得をするのは，もともとマルコフ連鎖で書かれた重い心筋モデルのとき
2. 遷移行列が細胞ごとに違う．遷移の速さは膜電位で決まるので，細胞ごと・時刻ごとに別の小さな行列になる．全細胞で同じ重みを使う NN の行列積（大きな 1 つの行列積）より，Tensor Core の効率が上がりにくい
3. 計算そのものは減らない．速度定数の exp などの非線形な計算は要素ごとに残り，Tensor Core に載るのは線形の部分だけ．本研究は 1 ステップ全体を行列積に置き換えるので，非線形な部分も含めて Tensor Core に載る
4. 発展性が違う．本研究の方法は，区画をまとめて状態を圧縮する代理モデル [18][37] にそのまま広げられる．マルコフ連鎖の方法は元の式の形に縛られ，状態の数は減らせない -->

<!-- 低い精度（fp16）で代理モデル・時間発展を回すときの根拠 -->
[47] A. Kashi, H. Lu, W. H. Brewer, D. Rogers, M. A. Matheson, M. A. Shankar, F. Wang, Mixed-precision numerics in scientific applications: survey and perspectives, The Journal of Supercomputing, 82(5), 287, 2026. doi: [10.1007/s11227-026-08264-4](https://doi.org/10.1007/s11227-026-08264-4)
<!-- 使ったこと：科学技術計算での混合精度の総説．
- §2.5：代理モデルを低い精度で使う手順（重みの固定・層の融合・量子化）．実際には 16 bit までで 2〜4 倍程度の速さ．AI で低い精度が使えるのは，1 つの層で大量のパラメータが同じように使われ丸め誤差が打ち消し合うから．FP16 では値の範囲が狭く不安定になる例（Tu ら 2024）
- §2.6：入力の不確かさの範囲なら低い精度の誤差は許容できる．基準からの差で表すと相対誤差が小さくなる．仮数部（精度）が大事
- §3.10：陽的な時間発展に低い精度を使うのは難しい．重い計算だけ低い精度にして高い精度で補正する方法
- §7：メモリ転送で律速される計算では，速さの上限はビット数の比（fp32 → fp16 で 2 倍），実際は 2 倍程度
本研究では，Tensor Core（fp16）で MLP が 1.6〜1.7 倍速くなった実測が文献の目安どおりであることと，fp16 の精度の判断基準の根拠に使う -->

[48] L. Saffin, S. Hatfield, P. Düben, T. Palmer, Reduced-precision parametrization: lessons from an intermediate-complexity atmospheric model, Quarterly Journal of the Royal Meteorological Society, 146(729), pp. 1590–1607, 2020. doi: [10.1002/qj.3754](https://doi.org/10.1002/qj.3754)
<!-- 使ったこと：気象モデルの簡略化した部分（パラメタリゼーション）を低い精度で計算した．低い精度で回した集団の分布が倍精度の集団と見分けられなければ，その精度で使ってよいという基準．前の時刻の値で入ったり切れたりする計算（対流のスイッチ）があると，ある時刻で結果が急にずれる．温度を K ではなく ℃ で表すなど，変数の表し方で改善した（[47] §2.2 で紹介）．本研究では，fp16 の Γ の分布が fp32 の丸めのばらつきと見分けられないことを精度の判断基準にする根拠と，発火の閾値がスイッチと同じ働きをして丸めの差がスパイク時刻のずれになる説明に使う -->

[49] M. Klöwer, S. Hatfield, M. Croci, P. D. Düben, T. N. Palmer, Fluid simulations accelerated with 16 bits: Approaching 4x speedup on A64FX by squeezing ShallowWaters.jl into Float16, Journal of Advances in Modeling Earth Systems, 14(2), e2021MS002684, 2022. doi: [10.1029/2021MS002684](https://doi.org/10.1029/2021MS002684)
<!-- 使ったこと：浅水方程式を 16 bit で時間発展させ，A64FX で 3.6 倍速くした．増分を状態に足す計算で FP16 では扱いにくい非正規数が出たので，変数に定数を掛けて大きさを変えた．足し算の丸め誤差を次の足し算で補う補償加算で誤差の積み重なりを抑えた（和だけ FP32 で取る方法の 2.75 倍に対して 3.6 倍）（[47] §2.2 で紹介）．本研究では，状態の更新（V += ΔV など）を FP32 のまま行う理由と，ゲートの小さな増分が FP16 の正規数の下限（約 6×10^-5）を下回る問題の対策の根拠に使う -->

<!-- 小林 [8] の序論が引用している元論文（背景で使う） -->
[50] 五十嵐潤, 山浦洋, 野村昂太郎, 山﨑匡, 富岳コンピュータによるヒト規模大脳皮質-小脳-視床回路シミュレーションに向けて, 第 44 回日本神経科学大会 シンポジウム, 神戸国際会議場, 2021 年 7 月 30 日.
<!-- 使ったこと：富岳でヒトの規模の全脳シミュレーションを行った（2021 年）．使われているのはニューロンの形を考えないシングルコンパートメントモデル（[8] p. 4 第 1〜2 段落での紹介）．背景「脳シミュレーションとその計算コスト」で使う．学会のシンポジウム発表で論文ではないので，書誌は [8] の文献リスト [14] のとおりに書いた．発表の要旨が手に入れば中身を確かめる -->

[51] P. Kumbhar, M. Hines, J. Fouriaux, A. Ovcharenko, J. King, F. Delalondre, F. Schürmann, CoreNEURON: An optimized compute engine for the NEURON simulator, Frontiers in Neuroinformatics, 13, 63, 2019. doi: [10.3389/fninf.2019.00063](https://doi.org/10.3389/fninf.2019.00063)
<!-- 使ったこと：区画モデルの標準的なシミュレータ NEURON の計算部分を，CPU と GPU 向けに最適化したもの．[8]（p. 4 第 3 段落）が「最新のシミュレータを使っても，大規模なネットワークで長い時間の計算は現実的でない」と述べるときの例．背景「Multi-Compartment モデル」で使う．Traub の速度比較の相手の候補にもなる -->

[52] N. Abi Akar, B. Cumming, V. Karakasis, A. Küsters, W. Klijn, A. Peyser, S. Yates, Arbor — A morphologically-detailed neural network simulation library for contemporary high-performance computing architectures, 27th Euromicro International Conference on Parallel, Distributed and Network-Based Processing (PDP), pp. 274–282, 2019. doi: [10.1109/EMPDP.2019.8671560](https://doi.org/10.1109/EMPDP.2019.8671560)
<!-- 使ったこと：区画モデルのネットワークを，スーパーコンピュータや GPU で計算するためのシミュレータ．[51] と並べて，[8] の「最新のシミュレータ」の例として使う -->

[53] P. Machanick, Approaches to addressing the memory wall, Technical report, School of IT and Electrical Engineering, University of Queensland, 2002.
<!-- 使ったこと：メモリの転送速度がプロセッサの計算速度に追いつかない「メモリウォール」問題．[8]（p. 5 第 1 段落）は，区画モデルを陰解法で解くとメモリアクセスが多く，この問題に直面すると述べている．背景「Multi-Compartment モデル」と，速度の考察（ルーフライン [40]）で使う．書誌は [8] の文献リスト [25] のとおり．元の資料は確かめていない -->

<!-- 背景：区画モデルでの大規模な脳シミュレーション（2025 年） -->
[54] R. Kuriyama, K. Akira, L. Green, B. Herrera, K. Dai, M. Iura, G. Gouaillardet, A. Terasawa, T. Kobayashi, J. Igarashi, A. Arkhipov, T. Yamazaki, Microscopic-level mouse whole cortex simulation composed of 9 million biophysical neurons and 26 billion synapses on the supercomputer Fugaku, Proceedings of the International Conference for High Performance Computing, Networking, Storage and Analysis (SC '25), ACM, 11 pages, 2025. doi: [10.1145/3712285.3759819](https://doi.org/10.1145/3712285.3759819)
<!-- 使ったこと：電通大（山﨑）と Allen 研究所（Arkhipov）のグループが，形を持つ区画モデル（イオンチャネル 15 種類）でマウスの大脳皮質全体（約 900 万ニューロン，260 億シナプス，86 領域）を富岳で計算した．Allen 研究所のデータから Brain Modeling ToolKit で回路を作り，電通大のシミュレータ Neulite で計算．山口大学も協力し，小林 [8] も著者．背景で「富岳でもシングルコンパートメントモデル [8][50]」を書き直す材料：区画モデルでもマウスの大脳皮質全体までは届いたが，富岳の全系規模で，ヒトの規模（約 10^11 個 [2]）にはまだ遠い．計算時間（実時間の何倍か）は本文で確かめる．
確認：書誌は電通大のプレスリリース（2025-11-18）の【発表情報】．中身はプレスリリースだけで，本文は読んでいない．ニューロン数はプレスリリースでは約 1,000 万，題目では 900 万．オープンアクセス（OpenAlex）だが ACM が自動取得を拒否したので PDF はまだない -->

<!-- 背景：ヒトの脳のニューロン数 -->
[55] S. Herculano-Houzel, The human brain in numbers: a linearly scaled-up primate brain, Frontiers in Human Neuroscience, 3, 31, 2009. doi: [10.3389/neuro.09.031.2009](https://doi.org/10.3389/neuro.09.031.2009)
<!-- 使ったこと：ヒトの脳のニューロン数（約 860 億個）の出典．図 1 にヒトの脳（1,508 g，860 億個）の写真があり，出典を書けば自由に使える（PDF の記載）．背景「脳のシミュレーション」と「Multi-Compartment モデルとその計算コスト」 -->

<!-- 背景：京でのヒトの規模の小脳シミュレーション -->
[56] H. Yamaura, J. Igarashi, T. Yamazaki, Simulation of a human-scale cerebellar network model on the K computer, Frontiers in Neuroinformatics, 14, 16, 2020. doi: [10.3389/fninf.2020.00016](https://doi.org/10.3389/fninf.2020.00016)
<!-- 使ったこと：京の全 82,944 ノードで，ヒトの規模の小脳（680 億ニューロン）を計算した．ニューロンは conductance-based LIF（シングルコンパートメント，p. 3）．実時間の 578 倍の時間がかかった（p. 10）．Discussion（p. 10）で「大規模なネットワークは単純なニューロン，区画モデルは小さなネットワーク」というトレードオフを述べている．背景「全脳シミュレーションの現状」と「Multi-Compartment モデルとその計算コスト」 -->

<!-- 背景の流れ（論文ではない） -->
[57] 山口大学理学部, Interview：神経回路シミュレーションで迫る脳機能（小林泰良 助教）, 山口大学理学部サイト「研究の今」, 2026 年 5 月 11 日. https://www.yamaguchi-u.ac.jp/sci/blog/now-research/11781/（2026 年 12 月 11 日閲覧）
<!-- 使ったこと：背景の流れ（脳の仕組みの解明 → シミュレーションの利点 → ヒトの規模の全脳シミュレーション（形なし）と，マウスの大脳皮質（形あり）→ 形まで考えてヒトの規模にするには富岳でも足りない → 安静時の活動の再現にとどまる）．病気の仕組みの解明への期待の出典．学部のサイトの記事なので，数字の根拠には使わず，元の論文が分かれば置き換える -->
