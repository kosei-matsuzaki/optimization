# 実験ガイド — ディレクトリ構造・実行・条件・評価基準

ディレクトリ構成、実行コマンド、実験条件、ベンチマーク関数、評価方法論、結果の見方をまとめる。提案手法は [mceso.md](mceso.md)、比較手法は [baselines.md](baselines.md)、工夫・フラグの履歴は [history.md](history.md)、Results UI は [web.md](web.md) を参照。

---

## ディレクトリ構成

```
optimization/
├── core/                       # 研究コア（ベンチマーク・最適化手法・実験・可視化）
│   ├── __init__.py             # 主要クラス/関数の公開API再エクスポート（visualize除く）
│   ├── benchmarks.py           # BBOB 24関数（ioh 経由、dim 2/3/5/10/20）+ カスタム(2D) + CEC2022(10D / 20D)
│                               #  + CEC2013 niching(N04-N20) + GECCO'2024 MMO suite(M**、external/ を読む)
│   ├── optimizers/             # 手法ごと1ファイル（__init__.py で全クラス再エクスポート）
│   │   ├── base.py             # OptimizeResult, BaseOptimizer
│   │   ├── cmaes.py            # CMA-ES（best-anchored restart）
│   │   ├── mceso.py            # MC-ESO（提案手法）+ _MCESOState
│   │   ├── pso.py / de.py / savoa.py  # PSO・DE・SaVOA baseline
│   │   ├── lshade_port.py      # L-SHADE（論文どおりの numpy 移植。登録名 L-SHADE）
│   │   ├── lshade.py           # L-SHADE（mealpy wrapper。登録名 L-SHADE-mealpy、参照用）
│   │   ├── restart_cmaes.py    # IPOP/BIPOP-CMA-ES（pycma wrapper）
│   │   └── …                   # ハイブリッド・niching 系ほか（一覧は baselines.md）
│   ├── runner.py               # 複数run の実験実行・統計サマリー
│   └── visualize.py            # 関数地形図・収束曲線・各種 GIF の生成
├── web/                        # Results UI（Flask）→ docs/web.md
├── main.py                     # 本番実験エントリーポイント（GitHub Actions 経由）
├── quick_check.py              # ローカル軽量確認スクリプト
├── run.sh                      # 実験管理 CLI
├── scripts/                    # 集計・検査ツール（下の「評価の分析・自動化」。一時停止路線は scripts/niching/）
├── analysis/                   # 測定結果の控え（テーマ別サブディレクトリ、analysis/README.md）
├── docs/                       # ドキュメント（本ディレクトリ）
├── external/                   # 外部由来のベンチマーク実装（vendored、pip 依存ではない）
│   └── mmo2024/                #  GECCO'2024/'2025 MMO suite（CC BY-SA 4.0, Ali Ahrari）
│       ├── python_code/        #   参照実装 ProblemMM.py + data/
│       └── docs/               #   競技仕様書 TR2024001 と 2024 の結果資料（テキスト）
├── runs/                       # 共有する結果（git 管理）。results/ から ./run.sh publish で数値だけ写す
│   └── <run 名>/                #  result.json ＋ dim{N}/{summary,wilcoxon}.csv.gz ＋ stats/*.csv.gz（図は無い）
└── results/                    # この PC だけの結果（git 管理外。図もここ）
    └── YYYYMMDD_HHMMSS_<commit>/
        ├── dim2/
        │   ├── {Func}_landscape.svg   # 関数地形（2D等高線 + 3D表面）
        │   ├── {Func}_convergence.svg # 全手法の収束曲線比較
        │   ├── {Func}_{Method}_*.webp # 探索軌跡・評価点蓄積・集団推移アニメ
        │   ├── summary.csv            # 関数・手法別の統計量
        │   ├── wilcoxon.csv           # MC-ESO vs 各手法の検定結果
        │   └── stats/{Func}.csv       # per-run 詳細統計
        └── dim3/                      # 3D 版（3D scatter / 3D アニメ）
```

結果はすべて `results/YYYYMMDD_HHMMSS_<commit>/` に自動バージョン管理される。`results/` は git 管理外なので **PC ごとに別**。他の PC と共有したい run は `./run.sh publish results/<run>` で `runs/` に数値だけ（CSV は gzip）写して commit / push する。Results UI は `results/` と `runs/` の両方を一覧に出し（共有ぶんには「共有」の印）、同じ名前ならこの PC の `results/`（図がある方）を開く。`runs/` の run は UI から名前変更・削除できない（git で扱う）。

### 新しい手法を追加する

`core/optimizers/` に新しいファイル（例 `myopt.py`）を作り `BaseOptimizer` を継承したクラスを定義し、`core/optimizers/__init__.py` で再エクスポートしたうえで、quick で回すなら `quick_check.py` の `_OPTIMIZERS`、GitHub Actions（`main.py`）で回すなら `main.py` の `_BASE_OPTIMIZERS` に追記する（2 つの登録表は別物）。

---

## 依存ライブラリ

```
numpy
matplotlib
cma        # pycma（CMA-ES / IPOP / BIPOP）
mealpy     # L-SHADE
ioh        # BBOB / CEC2022 ベンチマーク関数（IOH Experimenter）
```

---

## コマンド一覧（run.sh）

実験の実行・管理はすべて `run.sh` 経由で行う。**手法の検証・評価は quick（n_runs=20 / max_evals=5000 / `--all`）で統一する**。`trigger`（GitHub Actions, n=100）は裏で補助的に回す実験で、手法評価の根拠には使わない。

| コマンド | 説明 |
|---|---|
| `./run.sh quick --all` | **手法評価の標準コマンド**。**2 次元 BBOB-24（F01-F24）のみ**を n_runs=20 / max_evals=5000 で評価（`--all` 自体は「選択中の `--dim` の F01-F24」を意味し、`--dim` 既定が 2 なので 2D になる） |
| `./run.sh quick --all --custom` | BBOB-24 に Custom 11（C01-C11, 2D 限定）を追加。多峰・多解など**特定目的の参照時のみ**使う |
| `./run.sh quick --funcs C01-Himmelblau,C02-SixHumpCamel` | Custom 単独に絞り込んだ集中確認 |
| `./run.sh quick --funcs F08-Rosenbrock,F10-EllipsoidalRot` | 任意関数に絞り込んだ集中検証（デバッグ用）。**`--funcs` 単独は quick-12 サブセットの中を絞るだけ**で、quick-12 外の BBOB 関数（例 F02）は警告なしに落ちる。quick-12 外を指名するときは `--all --funcs ...` にする（Custom C01-C11 だけは dim2 なら `--funcs` 単独で選べる） |
| `./run.sh quick --suite niching --n-runs 20` | **低次元多峰の評価**。CEC2013 niching の 2D/3D サブセット（N04-N10）を各関数の次元で回す（`--dim` は無視）|
| `./run.sh quick --suite niching --suite-budget` | 同上を**競技の公式予算**（MaxFEs 5e4 / 2e5 / 4e5）で回す。文献値と比べたいときだけ使う |
| `./run.sh quick --all --dim {2\|3\|5\|10\|20} --max-evals <2500×d>` | **次元スケーリング計測**（BBOB-24 を各次元で）。現状把握のスナップショット用。採否判定は 2D が主対象 |
| `./run.sh quick --n-runs 5 --max-evals 3000` | パラメータを上書きしてローカル確認 |
| `./run.sh quick --all --viz` | 図（landscape / convergence / アニメーション）も描く。**既定では描かない** — 判定は `summary.csv` / `wilcoxon.csv` の 3 指標で行うので図は不要で、図は 1 run あたり約 500 MB かかる（2026-09-08 時点で `results/` は 5.5 GB、うち数値は 2.8 MB だった）。**進捗報告の資料を作るときだけ付ける。** UI は図が無くても `summary.csv` から関数一覧を作る |
| `./run.sh quick --all --jobs 16` | **(関数 × 手法) を 16 プロセスに分けて並列に回す**。各 run は seed 固定なので、数値は `--jobs 1` と同じ（実行時間の列 `time_s` / `mean_time_s` だけが違う。2026-10-09 に 7 手法 × 4 関数 × 5D で確認）。図を描かないときはワーカーが図用の履歴（集団のスナップショット等）を捨ててから返すので、10D でもメモリに収まる。大量の手法を回すとき用 |
| `./run.sh publish results/<run> [--note TEXT]` | run の数値を git 管理の `runs/` に写す（上の「ディレクトリ構造」） |
| `./run.sh quick --all --noise gauss_sev` | **ノイズ評価モード**（診断用）。noisy f をアルゴリズムに見せ、指標は真値で再採点（下記） |
| `./run.sh ui` | Results UI を起動 → http://localhost:8080 |
| `./run.sh trigger` | GitHub Actions ワークフローをトリガー（**補助実験**, n=100。評価には使わない） |
| GitHub Actions `Run Optimization` を **`mode: niching`** で dispatch（ref = `research-loop`） | **CEC2013 niching の正規予算比較**（`scripts/niching/niching_baseline.py --evals-frac 1.0`、既定 15 seed）。関数ごとに 1 ジョブの matrix（N04-N10）で、壁時計は最も遅い関数で決まる。**ローカルでは回さない**（1 関数 1 seed で 7 手法が最大 6 分、7 関数 × 15 seed は数時間）。成果物は `niching-fullbudget-<関数>` アーティファクトの CSV で、集計は `scripts/niching/fullbudget_rank.py`。`mode: bbob`（既定）と main への push は従来どおり `main.py` |
| `./run.sh download` / `./run.sh download <RUN_ID>` | 完了済みワークフロー結果をダウンロード |
| `./run.sh status` / `./run.sh status <RUN_ID>` | ワークフロー実行の状態を表示 |
| `./run.sh list` | ローカル結果一覧 + リモート実行履歴（最新5件） |

```bash
# 手法の検証・評価（標準）
./run.sh quick --all             # n_runs=20 / max_evals=5000 / 2D BBOB-24 のみ
./run.sh quick --all --custom    # 多峰・多解など特定目的の参照時のみ Custom を追加
./run.sh ui                      # 結果を Results UI で確認

# 補助実験（裏で回す。評価には参照しない）
./run.sh trigger          # n=100 ワークフローを投入
./run.sh download         # 完了後にダウンロード
```

> **実行ルール**: `quick_check.py` はローカル専用スクリプトで、`python3 quick_check.py` を直接呼ばず `./run.sh quick` を使う。手法評価は**原則 2 次元 BBOB-24（`--all`）・n_runs=20・max_evals=5000** で実施し、quick-12 サブセットでの判定は行わない。Custom（C01-C11）は多峰・多解など特定目的を確認したいときにのみ `--custom` で追加参照する（採否判定は原則 BBOB-24 で決める）。`main.py`（補助実験）はローカルでは実行せず GitHub Actions 経由のみ。

### ノイズ評価モード（`--noise`, 診断用）

`./run.sh quick --noise {gauss_mild|gauss_sev|cauchy}` で BBOB-noisy 流の評価ノイズを掛けて頑健性を測る（`core/benchmarks.py: NOISE_MODELS / make_noisy_func`、採点は `core/runner.run_experiment`）。

- **アルゴリズムには noisy f のみを見せ、報告される全指標（SR / evals_succ / Wilcoxon / summary.csv）は訪問点の真値で再採点する**（COCO-noisy 慣行。観測 min で採点するとノイズ下裾を拾った見かけ成功が混ざるため）。
- ノイズは乗法型でスケール不変: `gauss_mild` = f·exp(0.01·N)、`gauss_sev` = f·exp(1.0·N)、`cauchy` = 確率 0.2 で f×(1+|Cauchy|) の上方スパイク。**真値 f ≤ 1e-8 はノイズ無効**（最終ターゲットが測定可能のまま残る、BBOB-noisy 慣行）。
- ノイズ RNG は (関数, モデル, run) の CRC32 seed で optimizer seed と独立・再現可能。
- **位置づけは診断**: noiseless の標準評価（SR@1e-10 死守ルール等）とは独立で、採否判定には使わない。`result.json` に `"noise"` フィールドが記録される。

### 評価の分析・自動化

**一時停止中の多解（niching）路線のスクリプトは `scripts/niching/` にある（削除はしていない。路線を再開するときはここから呼ぶ）。**
2026-09-28 その180 に 11 本（`analyze_hunts` / `blocked_inventory` / `depth_breadth` / `e44_clamp_audit` / `e44_niching_clamp` /
`e54_release_probe` / `fullbudget_rank` / `hunt_confound` / `reseed_to_landing` / `resel_rule` / `trim_loss`）を移し、
2026-10-08 に残りの 4 本（`hunt_coverage` / `niching_baseline` / `diagnose_niching` と `scripts/metrics/report_set_quality`）を移した。
移設に合わせて `sys.path` の起点（`parents[2]`）とスクリプト間の import（`scripts.niching.*`）を直した。過去の `prereg.md` や作業ログに残る
`scripts/<名前>.py` のコマンド行は当時の記録として読む（タグ `archive/multisolution-2026-09-29` 側のパス）。
**`scripts/` 直下に残すのは現行の単一解テーマが呼ぶもの**
（`analyze_quick` / `loop_status` / `check_doc_links` / `check_doc_size` / `scan_silent_null` / `measure_channel_signals`）
**＋ 判定ゲート自体の検出力を測る 2 本**（`gate_power` / `e47_analyze` ＝ **BBOB-24 dim2 の腕の判別可能性**を測る道具なので、
単一解テーマの判定ゲートの問いが使う）。下表のパスは移設後のもの。

| ツール | 用途 |
|---|---|
| `scripts/analyze_quick.py <run_dir> [--baseline <dir>] [--baseline-method <name>] [--dim N] [--ref <name>]` | quick 結果（`summary.csv`/`wilcoxon.csv`）を規定の **3 指標**（SR / `evals_succ_mean` / Wilcoxon）に集計し、SR@1e-10 主指標・関数別の改善/悪化・SR@1e-10 非回帰チェック・判定を出力。SR@1e-10 非回帰チェックは2モード: `--baseline <旧run_dir>`（cross-run, 同名 MC-ESO を run 間で差分） / `--baseline-method <名前>`（within-run, 同一 run 内の元版と差分。**改変 MC-ESO と元 MC-ESO の 2 手法のみ**を `--methods "MC-ESO,<元名>"` で回したとき用）。CSV を手で読む代わりにこれで報告する。`--ref` は reference 手法名（既定 `MC-ESO`） |
| `scripts/single/cec_panel.py --dim N --panel <run…> --arms <run…> [--base MC-ESO] [--drop …]` | 固定した比較手法のパネル（既定 ＋ 比較手法を 1 度だけ回した run）に、別の run の腕を既定と差し替えて入れたときの CEC 順位。腕ごとに比較手法を回し直さずに済む |
| `scripts/single/combo_table.py --runs <dim ディレクトリ…> --block "<組み合わせ>,<部品>,…" [--block …] [--json PATH]` | 組み合わせと部品を並べる表（輪講 2026-12-04 の配布資料 Table 5 と同じ定義）: Solved ＝ 中央値の誤差 ≤ 1e-8 の関数数、Best / Worst ＝ ブロック内で平均誤差が最小 / 最大の関数数（同着は全員に数え、ブロック全員の同着は除く）、Rank ＝ ブロック内の CEC 順位の平均。`--runs` は束ねるので、同じ instance・seed・予算で別に回した手法も 1 つのブロックに入れられる。ブロックを比較手法のパネルにすれば、その中での CEC 順位にもなる |
| サブエージェント `experimenter`（`.claude/agents/`） | 「比較手法設定 → `./run.sh quick` 実行 → monitor → `analyze_quick.py` で分析 → 判定を返す」一連を独立コンテキストで完結。手法ブラッシュアップ中に本会話を汚さず評価を回すためのもの（評価専任・コードは変更しない） |
| `scripts/niching/diagnose_niching.py [--evals N] [--seeds N] [--eps 1e-1,1e-3,1e-5] [--funcs ...] [--csv PATH] [--fast-scoring]` | CEC2013 niching で MC-ESO の **visited（走行中に触れた大域最適）と reported（報告集合の大域最適）を分けて数える**。`visited ≫ reported` なら記録の問題（追加評価ゼロで直る）、`visited ≈ reported` なら探索の問題。`distinct` は報告集合の rho 分離点数（重複報告の検査）、`blocked` はそのうち eps を外して 0 点になる数。**`--eps` はカンマ列を取り、すべて同じ run から採点する**（精度水準を増やしても再最適化は起きない）。**visited は eps に強く依存するので 1 水準だけで判断しないこと**（2026-08-31 の測定は ε=1e-4 単独で「Vincent は探索が届いていない」と誤結論した）。`--variant` は診断用の変種（`core/optimizers/mceso_*.py`、本体は不変）を選ぶ。**`--variant fast` は既定値を渡すだけの no-op で base と同一**なので対照に使わない。**`--fast-scoring` は `visited` を `visited_fast()`（厳密等価、近似ではない）で採点し、reselect 列を落として -1 を書く**。素の採点は履歴全点に O(n²) の greedy を掛けるので、**N09-Vincent3D では 1 run 401 秒のうち 98.5% が採点**（最適化は 6.2 秒）になり、このフラグで 2 腕 × 15 seed が 118 秒に落ちる。**報告規則（resel 列）を見たいときだけ外す** |
| `scripts/niching/hunt_confound.py [--func NAME] [--ref LABEL] [--metric pr\|visited\|loss\|distinct\|landed\|hunts\|blocked] LABEL=CSV ...` | `diagnose_niching.py` の CSV を複数取り、**共通 seed で対応のある Wilcoxon**（w/t/l・p・A12）を eps 水準ごとに並べる。**`--metric` は検定をかける列を選ぶ（既定 `pr`）**。表の他の列は常に平均が並ぶので、**問いの棄却条件が PR 以外の列で書かれているときは必ずこれを合わせること**（その68 の棄却条件は `visited` ＝ 被覆の天井で書かれていた）。PR の隣に **hunt 数と診断カラム（visited / distinct / landed / blocked）を必ず表示する**ので、「PR の差が hunt 数の差ではないか」「どの成分が動いて PR が動いたのか」をその場で読める。予算違いの run を並べて hunt 数を揃えるのが本来の用途（2026-09-03 の `sigma_only` 交絡テスト）で、成分の機序を読む用途は 2026-09-04 その40〜その42 **その81 から、eps 水準ごとに `PR = 被覆 − 報告損失`（`PR` / `visited/K` / `(visited − reported)/K`）の 3 成分すべてに対応のある検定をかけた成分分解表を常時印字する。**`PR` は恒等式でこの 2 成分の差なので、**PR が動かないことと成分が動かないことは別の主張**であり、hunt 本数を動かす腕では成分が両方動いて PR だけ止まることがある（その80 の `basin_reset`、その81 の吸収率の表）。 |
| `scripts/niching/niching_baseline.py [--funcs ...] [--methods ...] [--seeds N] [--evals-frac F ...] [--report-rule current\|reselect\|history\|both\|all] [--csv PATH]` | CEC2013 niching の**手法横断の順位表**（関数 × 手法 × 精度水準の peak ratio）。`--report-rule` が**報告規則**を切り替える: `current` は各手法の `final_solutions`（従来の表）、`reselect` は**その run 自身の履歴**から rho 貪欲に選び直した集合（cap = max(100, 2K)、**追加評価ゼロ**、`diagnose_niching.reselect_from_history` を共用）。**`both` は同一の run を両方の規則で採点する**ので、ペアリングが厳密で追加コストは採点分だけ。`history` は評価履歴全体（上限なし。合法な報告ではなく、あらゆる報告規則の上限）、`all` は `both` に `history` を足す（`--help` による）。**選び直しは手法非依存の後処理なので、1 手法だけに与えて比較してはいけない**（2026-09-03 その28）。`--evals-frac` が 1.0 未満の run は狙いを定めるための道具で、公表用の比較ではない |
| `scripts/niching/fullbudget_rank.py [--pair A,B] [--levels pr_1e-1,...] CSV [CSV ...]` | `niching_baseline.py` の CSV（正規予算の matrix ジョブが吐く `analysis/hm/fullbudget_*.csv`）を読み、**判定水準のみ（PR@1e-3 / PR@1e-5）**で (a) 関数ごとの手法順位と (b) **対応のある MC-ESO 対 NMMSO**（seed 対の w/t/l・両側 Wilcoxon・A12）を出す。棄却条件が平均ではなく**符号**（Shubert 2 関数で MC-ESO ≥ NMMSO）で書かれているため、1/10 予算の参照表（`status.md` 由来）をスクリプト内に定数で持ち、**held / FLIPPED を明示する**。**NM-Restart の N06/N08 行は落として、落としたことを刷る**（その28: restart 回数 1）。`--pair A,B` は対比する 2 手法を差し替える（その51 は `MC-ESO-rel,MC-ESO`、その53 は `MC-ESO-rel6,MC-ESO-rel`）。**`--levels` は刷る精度水準を広げる**（既定は判定水準の 2 つのまま。profile の**形**を読む回だけ 5 水準を刷る ―― 刷ることと順位の根拠にすることは別。1/10 予算の参照ブロックは `pr_1e-3` が含まれるときだけ出る） |
| `scripts/check_doc_links.py` | `README.md` ＋ `docs/*.md` の**相互参照アンカーが実在する見出しを指しているか**を GitHub の slug 規則で検査する（壊れていれば非ゼロ終了）。**docs を統合・移動したあとに 1 回走らせる** —— リンクは押すまで壊れて見えないので、その88 は 2 本を目で見つけて次のサイクルまで放置し、その90 が全 51 本を検査したら**畳んだログ節を指す参照を含めて 6 本**壊れていた |
| `scripts/check_doc_size.py` | **docs の行数が上限を超えていないか**を検査する（上限の表はスクリプト内の `CAPS` が正。超えていれば非ゼロ終了）。commit 前に走らせる。2026-09-29 に `acceptance_topology.md` が 15,037 行まで育ったのを受けて置いた |
| `scripts/niching/resel_rule.py CSV [CSV ...]` | `niching_baseline.py --report-rule both` の CSV を読み、**(a) 順位が規則で動くか**（精度水準ごとに両規則の順位を並べ、変化の有無を明示）と **(b) 利得が eps=1e-1 に集中するか**（手法 × 精度水準の対応のある利得、w/t/l・Wilcoxon p・A12。両規則が同一 run を採点しているのでペアは厳密）を出す。**結論（その28）: 利得は全手法で 1e-1 に集中し、eps ≤ 1e-3 では上位 2 位が全関数で不変。以後、手法の判定に PR@1e-1 を使わない** |

---

## 実験条件（評価の標準）

手法の検証・評価は以下の条件（quick デフォルト）で統一する。

| 設定 | 値 |
|---|---|
| 試行回数 | **20 run**（seed = 0, 100, 200, ..., 1900） |
| 評価上限 | **5,000 回/run** |
| 成功判定 | best f ≤ 1e-4 |
| 次元数 | **2次元 BBOB-24（F01-F24）が判定の主対象**。Custom（C01-C11）は `--custom` で追加する特定目的の参照用。3次元（BBOB 24関数）・CEC2022 hold-out（dim10）は汎化確認用。**次元スケーリング計測用に BBOB は dim 2/3/5/10/20 を `--dim` で選択可**（`_build(d)` を各次元でレジストリ化。eval 予算は次元比例 `2500×d` を目安＝ d2=5000 / d3=7500 / d5=12500 / d10=25000 / d20=50000。採否判定は従来どおり 2D を主対象とし、**5D / 10D は必ず併記する**（2026-09-27 のユーザー決定。2D の SR@1e-10 を下げる変更は高次元で上がっても採用しない）） |
| sigma0（CMA-ES 系） | `0.2 × (hi - lo)` |

> 補助的に GitHub Actions で n=100 の実験（`./run.sh trigger`）も回しているが、手法の検証・評価では参照しない。評価の根拠は常に上記 quick n=20 の結果とする。

---

## ベンチマーク関数

### BBOB 24 関数（主スイート）

**BBOB（Black-Box Optimization Benchmarking）ノイズなし版全 24 関数**を使用する。BBOB は Hansen et al. (2009) が提案した連続最適化の標準ベンチマークスイートであり、GECCO の COCO ワークショップで毎年使用されている。関数は `ioh` ライブラリ（instance=1。`./run.sh quick --instance N` で変えられる。run i の seed は 100·i で、`--seed-offset K` で K + 100·i にずらせる。`--instances 1-5` は run i に instance（リストの i mod k 番目）を割り当てて複数 instance に run を散らす（COCO と同じ考え方。seed は変えない。ピーク位置に依る pr_* と optima rate だけは既定の instance を基準にしたまま）。どれも特定の instance に合わせ込まないための検証用、2026-10-13 追加）経由で取得し、`f(x) − f_opt` に正規化することでグローバル最小値を常に 0 とする。探索範囲はすべての関数で **[-5, 5]^d**。

> **なぜ BBOB か**
> - 手作りの個別関数ではなく、査読済みスイートによる客観的な比較が可能
> - 5 つの難易度グループが問題の特性を体系的にカバー（分離可能・条件数・多峰性・弱構造）
> - インスタンス変換（シフト・回転）が適用されており、座標軸や原点への過適合を防ぐ
> - 既発表の CMA-ES, PSO, GA 等の結果と直接比較できる

#### 分類の 2 軸: 公式グループ（category）と形状タグ（tags）

各関数には **2 通りの分類**を付与している（`core/benchmarks.py`）。

- **`category`（BBOB 公式 5 グループ）**: Hansen et al. の原著グループ（separable / moderate-cond / ill-cond / multimodal / weak-structure）をそのまま採用。**既発表結果との比較可能性**を保つための単一軸ラベルであり変更しない。
- **`tags`（形状タグ）**: 公式グループ名は 1 軸しか表さないため、関数の**実際のランドスケープ形状**が読み取れない（例: F02 は "separable" グループだが本質的難しさは悪条件、F03 は "separable" グループだが本質は多峰）。これを補うため、形状を**直交する複数軸**で記述するタグを別途付与する。`SHAPE_TAGS` が唯一の定義元で、`summary.csv` の `tags` 列（`|` 区切り）に出力され、Results UI の「形状タグ別」内訳と各関数のツールチップに表示される。

形状タグの軸（各関数は該当するタグを複数持つ）:

| 軸 | 値 |
|---|---|
| modality（峰性） | `unimodal` / `multimodal` / `multi-global`（大域最適解が複数） |
| separability（分離性） | `separable` / `non-separable` |
| conditioning（条件数） | `well-conditioned` / `moderate-cond` / `ill-conditioned` |
| structure（大域構造・多峰時のみ） | `global-structure` / `weak-structure` |
| landscape（局所形状） | `smooth` / `linear` / `asymmetric` / `plateau` / `bent-valley` / `sharp-ridge` / `rugged` / `deceptive` / `boundary-optimum` / `needle` |
| suite-shape（CEC2022 構成） | `hybrid` / `composition` |

| FID | 関数名 | グループ | 形状タグ | 主な難しさ |
|---|---|---|---|---|
| F01 | Sphere | separable | unimodal, separable, well-conditioned, smooth | 最も単純。アルゴリズムの健全性確認 |
| F02 | Ellipsoidal (sep.) | separable | unimodal, separable, **ill-conditioned** | 軸方向に強い条件数（形状は悪条件単峰） |
| F03 | Rastrigin (sep.) | separable | **multimodal**, separable, global-structure | 分離可能な多峰性（形状は多峰） |
| F04 | Büche-Rastrigin | separable | **multimodal**, separable, global-structure, asymmetric | 非対称な多峰性 |
| F05 | Linear Slope | separable | unimodal, separable, linear, boundary-optimum | 最適解が境界上 |
| F06 | Attractive Sector | moderate-cond | unimodal, non-separable, asymmetric, moderate-cond | 非対称な単峰性 |
| F07 | Step Ellipsoidal | moderate-cond | unimodal, non-separable, plateau, moderate-cond | 段差状の不連続性（階段プラトー） |
| F08 | Rosenbrock | moderate-cond | unimodal, non-separable, bent-valley | バナナ型の曲がった谷 |
| F09 | Rosenbrock (rot.) | moderate-cond | unimodal, non-separable, bent-valley | Rosenbrock に回転を適用 |
| F10 | Ellipsoidal (rot.) | ill-cond | unimodal, non-separable, ill-conditioned | 高条件数、軸非整合 |
| F11 | Discus | ill-cond | unimodal, non-separable, ill-conditioned | 1次元のみ強く伸びた形状 |
| F12 | Bent Cigar | ill-cond | unimodal, non-separable, ill-conditioned, bent-valley | 曲がった葉巻型の谷 |
| F13 | Sharp Ridge | ill-cond | unimodal, non-separable, ill-conditioned, sharp-ridge | 鋭い稜線（非平滑） |
| F14 | Different Powers | ill-cond | unimodal, non-separable, ill-conditioned | 次元ごとに異なるべき乗 |
| F15 | Rastrigin (rot.) | multimodal | multimodal, non-separable, global-structure | 局所解が密、回転あり |
| F16 | Weierstrass | multimodal | multimodal, non-separable, global-structure, rugged | 高度に多峰・不規則（rugged） |
| F17 | Schaffer F7 | multimodal | multimodal, non-separable, global-structure, moderate-cond | 中程度の多峰性 |
| F18 | Schaffer F7 (ill) | multimodal | multimodal, non-separable, global-structure, ill-conditioned | F17 に高条件数を追加 |
| F19 | Griewank-Rosenbrock | multimodal | multimodal, non-separable, global-structure, bent-valley | Rosenbrock 谷を含む複合地形 |
| F20 | Schwefel | weak-structure | multimodal, **separable**, weak-structure, deceptive | 大域構造が弱く欺瞞的（大域は境界寄り。座標独立で分離可能だが公式グループは weak-structure） |
| F21 | Gallagher 101 peaks | weak-structure | multimodal, non-separable, weak-structure | 101 個のガウス峰が散在 |
| F22 | Gallagher 21 peaks | weak-structure | multimodal, non-separable, weak-structure | F21 より峰が少なく深い |
| F23 | Katsuura | weak-structure | multimodal, non-separable, weak-structure, rugged | フラクタル的な地形 |
| F24 | Lunacek bi-Rastrigin | weak-structure | multimodal, non-separable, weak-structure, deceptive | 二重ファネルで大域が欺瞞的 |

**太字**は公式グループ名からは読めない、形状タグで補正される特性（F02=悪条件、F03/F04=多峰）。

### Custom 関数（2-D）

BBOB がカバーしない **多大域最適解**・**deceptive 2-D 多峰** 系の古典的テスト関数を補完。MC-ESO の「ニッチ系統共存」と「広域 spillover」の挙動を BBOB の回転・シフトに依らない素のランドスケープで検証する目的。各関数は `f(x) − f_opt` で正規化し最小値を 0 とする。

> **位置づけ**: Custom は評価の**主対象ではない**。標準の手法評価は 2 次元 BBOB-24（F01-F24）で行い、Custom は多峰・多解性能など**特定の目的を重視して確認したいときにのみ** `./run.sh quick --all --custom`（または `--funcs C01,...` で単独）で参照する。採否の判定は原則 BBOB-24 で決める。

| ID | 関数名 | 探索域 | カテゴリ | 形状タグ | 主な難しさ |
|---|---|---|---|---|---|
| C01 | Himmelblau | [-5, 5]² | multi-optima | multi-global, multimodal, smooth | 大域最適解が **4 箇所**（ニッチ性能の直接評価） |
| C02 | Six-hump Camel | [-2, 2]² | multi-optima | multi-global, multimodal, smooth | 大域最適解が **2 箇所** |
| C03 | Shubert | [-10, 10]² | multi-optima | multi-global, multimodal, rugged | 大域最適解が **18 箇所**（積形式・約760 局所解） |
| C04 | Five-well Potential | [-20, 20]² | deceptive-2d | multimodal, deceptive | 5 つの井戸（うち1つが大域）|
| C05 | Eggholder | [-512, 512]² | deceptive-2d | multimodal, rugged, deceptive, boundary-optimum | 極めて鋭い多峰・大域は境界近傍 |
| C06 | Michalewicz (m=10) | [0, π]² | deceptive-2d | multimodal, plateau, deceptive | 平坦域に細い谷、急峻 |
| C07 | Bukin N.6 | [-15, 15]² | deceptive-2d | multimodal, sharp-ridge, deceptive | y = 0.01x² の極細谷、gradient 不連続 |
| C08 | Styblinski-Tang | [-5, 5]² | deceptive-2d | multimodal, deceptive | 4 局所解、3 つが大域に近い深さ |
| C09 | Easom | [-100, 100]² | deceptive-2d | unimodal, plateau, needle | 広大な平坦域中の鋭い単一峰（needle-in-haystack）|
| C10 | Schaffer N.2 | [-100, 100]² | deceptive-2d | multimodal, rugged | 同心円状の多峰、原点中心 |
| C11 | De Jong F5 (Shekel's foxholes) | [-65.536, 65.536]² | deceptive-2d | multimodal, plateau, deceptive | 5×5 格子の25局所解 |

### CEC2013 niching（N04-N10 ＋ 合成関数 N11-N20）

多解探索を分野の土俵で測るためのスイート。Li, Engelbrecht & Epitropakis (2013) の CEC'2013 niching competition ベンチマークのうち、**2D/3D の 7 関数（F4-F10）を自前で実装**した（`core/benchmarks.py:_NICHING_SPECS`）。**合成関数 F11-F20 は `ioh` 経由で診断用に登録している**（下記）。式は参照実装 `github.com/mikeagn/CEC2013` の `matlab/niching_func.m`、f_goptima / rho / 大域解数 / MaxFEs は同梱の `get_fgoptima` / `get_rho` / `get_no_goptima` / `get_maxfes` から取った。

公式スイートは**最大化**問題。ここでは `f_goptima - f_raw(x)` として登録するので他スイートと同じく 0 へ最小化し、**`sr_1e-1` 〜 `sr_1e-5` 列がそのまま競技の精度水準 ε に一致する**。

| 名前 | dim | 大域解数 K | rho | 公式 MaxFEs | 探索域 |
|---|---|---|---|---|---|
| N04-Himmelblau | 2 | 4 | 0.01 | 5e4 | [-6, 6]² |
| N05-SixHumpCamel | 2 | 2 | 0.5 | 5e4 | [-1.9, 1.9]²（下記） |
| N06-Shubert2D | 2 | 18 | 0.5 | 2e5 | [-10, 10]² |
| N07-Vincent2D | 2 | 36 | 0.2 | 2e5 | [0.25, 10]² |
| N08-Shubert3D | 3 | 81 | 0.5 | 4e5 | [-10, 10]³ |
| N09-Vincent3D | 3 | 216 | 0.2 | 4e5 | [0.25, 10]³ |
| N10-ModRastrigin2D | 2 | 12 | 0.01 | 2e5 | [0, 1]² |

公式スイートからの逸脱は 3 つ。いずれも意図的で、論文に書くときはそのまま明示する。

- **F1-F3（1 次元）は未実装**。この repo は dim=1 を通せない（pycma は N≥2、可視化も 2D/3D 前提）。
- **F11-F20（合成関数）は 2026-09-06 に登録した（診断用）**。「shift / rotation データファイルが要る」という以前の記述は誤りで、**既存依存の `ioh` が CEC2013 niching 20 問すべてを持っている**（`ioh.ProblemClass.CEC2013`、id 1101-1120。その70 で 5 通り照合済み）。下表のとおり `_NICHING_IOH_SPECS` として登録され、`NICHING_BENCHMARKS_BY_NAME` から `scripts/` の全スクリプトが引ける。**評価範囲の規則は変えていない** —— 本文の評価基準（BBOB-24 dim2 での判定、niching は N04-N10）はそのままで、これらは**ゴールの対象集合を替えるかの判断材料を測るための診断登録**。
**合成関数 F11-F20（`core/benchmarks.py:_NICHING_IOH_SPECS`、`ioh` 経由。診断用）。**
すべて箱 [-5, 5]^D、f_goptima = 0、rho = 0.01。**rho / MaxFEs / K は公式表からハードコードする**
（`prob.rho` を読まないこと —— ioh は Vincent で 0.19 を返すが公式は 0.2、その70）。

| 名前 | ioh id | dim | K | 公式 MaxFEs | 公式番号 |
|---|---|---|---|---|---|
| N11-CF1-2D | 1111 | 2 | 6 | 2e5 | F11 |
| N12-CF2-2D | 1112 | 2 | 8 | 2e5 | F12 |
| N13-CF3-2D | 1113 | 2 | 6 | 2e5 | F13 |
| N14-CF3-3D | 1114 | 3 | 6 | 4e5 | F14 |
| N15-CF4-3D | 1115 | 3 | 8 | 4e5 | F15 |
| N16-CF3-5D | 1116 | 5 | 6 | 4e5 | F16 |
| N17-CF4-5D | 1117 | 5 | 8 | 4e5 | F17 |
| N18-CF3-10D | 1118 | 10 | 6 | 4e5 | F18 |
| N19-CF4-10D | 1119 | 10 | 8 | 4e5 | F19 |
| N20-CF4-20D | 1120 | 20 | 8 | 4e5 | F20 |

**可視化は D≠2/3 で自動的に抜ける**（`core/visualize.py` の 7 か所が早期 return）ので、
5D 以上を回しても図は出ない。`core/runner.py` の PR 採点は距離と rho だけなので次元非依存。

- **N05 の探索域**は公式が x₁∈[-1.9, 1.9] / x₂∈[-1.1, 1.1] の非対称ボックス。`BenchmarkFunction.bounds` が全軸共通の 1 レンジしか持たないため x₂ を [-1.9, 1.9] に広げた。大域解 2 個は変わらず（公式帯の外では f が増えるので最大値は増えない）、距離も歪まないので rho ベースの計数は保たれるが、**探索体積が公式の 1.7 倍**なので公式 F5 の公表値とは直接比較できない。

### GECCO'2024 / '2025 MMO suite（Ahrari+、16 問 × D ∈ {2,5,10,20} × PIN 1..15）

**GECCO の niching 競技が CEC2013 から移った先の suite**（CEC2013 が PR 0.85 前後で飽和したため）。
参照実装を `external/mmo2024/python_code/`（CC BY-SA 4.0, Ali Ahrari）に、仕様書と競技結果を
`external/mmo2024/docs/` に置いてある。**`requirements.txt` の依存ではなく vendored なコード**で、
取得経路は `.github/workflows/run.yml` の `mode: fetch_refs`（配布元の Google Drive はサンドボックスから
到達できない）。到達水準は [related_work.md](related_work.md)、測定は
git タグ `archive/multisolution-2026-09-29` の `docs/acceptance_topology.md` その91 の節（要約は [archive/multisolution.md](archive/multisolution.md)）。

| 項目 | 値 |
|---|---|
| 問題 | PID 1-16（群 A = 1-8 は MMO 固有の難しさ、群 B = 9-16 は大域最適化の難しさも載せる） |
| 大域解数 K | 群 A は **20**、群 B は **10** |
| 次元 | D ∈ {2, 5, 10, 20}（**全問 fully scalable**） |
| instance | PIN = 1..15（1 組 1 run。競技は 16 × 4 × 15 = 960 run） |
| 探索域 | [−5, 5]^D |
| 予算 | **`floor(50000 × D)`**（D=10 で 50 万） |
| 公表指標 | PR と static F1 を ε_f = 1e-1..1e-5 の **5 水準**で出し、その平均（**MPR** は PR 側の 5 水準平均） |

**呼び方**: `core.benchmarks.niching_by_name("M13-D10-PIN01")` ＝ `M{PID:02d}-D{dim:02d}-PIN{pin:02d}`。
**960 問を事前構築せず名前から都度作る**（`make_mmo2024(pid, dim, pin)`）。CEC2013 の名前も同じ関数で引ける。
`scripts/niching/hunt_coverage.py` は `NICHING_BENCHMARKS_BY_NAME` ではなくこの関数を使うので、`--null` と
`--hv` はそのままこの suite に当たる（`--funcs M09-D10-PIN01,...` と渡す）。
**`scripts/niching/niching_baseline.py` も その106 で `niching_by_name()` に直したので同じく当たる**
（それまでは辞書を直接引いていて `KeyError` になった。最適化 run を回す経路はこちらだけ）。
**`--null --pop-sigma <P>`**（その97）は同じ per-draw ダンプを、σ0 を `--sigma-ratio × span` ではなく
**P 点 population の最近傍距離の半分**に取って書き出す ＝ その95 の `split` 腕の規則。
**始点ストリームと CMA seed は `--null` の既定と同一**なので、保存済みの等方ダンプと **draw 番号で厳密に対**にできる。
**`--null --descent-start <S>`**（その100、既定 0 ＝ 従来と同一）は draw 番号 S から `--descents` 本を引く。
**draw k は k だけの閉じた形**（始点 `default_rng(1_000_000 + k)`、CMA seed `k + 1`）なので、
**`--descent-start 200 --descents 200` は 400 draw run の draws 200-399 と完全に同一**になり、
保存済みの 200 draw ダンプに連結して本数を増やせる（**引き直しは不要 ＝ 費用は増分だけ**）。
**`--pop-sigma` との併用は拒否する**（block 境界がずれて保存ダンプとの対が壊れるため）。**元コードは f\* が非ゼロの最小化**なので wrapper が f\* を引いて
本リポジトリの「最適値 0」規約に合わせている。**`data/*.csv` を相対パスで読む**ため
`__init__` と `form()` だけ `contextlib.chdir` で包んである（`func_eval` はファイルを触らない）。

**判定の主対象ではない。** [CLAUDE.md](../CLAUDE.md) の評価基準（BBOB-24 dim2 / quick n=20）は変わらない。

### CEC2022（hold-out）

BBOB とは独立した CEC2022 12 関数（`ioh` 経由、dim=10。`--suite cec2022 --dim 20` で 20 次元も回せる（2026-10-13 追加）。CEC2022 のシフト・回転のデータは 10 と 20 次元にしか無く、5・15 次元は作れない）を hold-out スイートとして用意。BBOB の変換に対して開発された MC-ESO の機構が汎化するかの検証に使い、**CEC2022 用にハイパーパラメータを再調整しない**。

出典: BBOB は Hansen et al. (2009)。Custom 関数は Surjanovic & Bingham のテスト関数集および Tomitomi3 (Qiita) の整理を参照。

---

## 評価方法論

> **評価の鉄則**: 手法を比較・評価する際は必ず以下の **3 指標**（SR / 評価回数 / 統計検定）を揃えて報告する。単一指標（SR のみ等）での判定は不可。評価は**原則 2 次元 BBOB-24（F01-F24）全関数**で実施し、関数別の改善・悪化を列挙して regression を見落とさない。Custom（C01-C11）は多峰・多解など特定目的の参照用で、採否判定の主対象にはしない。

### 1. SR（Success Rate, 多段報告）

BBOB は `f − f_opt` 正規化により最適値が 0。**最高精度 SR@1e-10 を主指標**として 0 への到達率で評価し、補助的に SR@1e-2 / 1e-4 / 1e-7 も併記して精度階層全体の挙動を確認する。BBOB 標準の ECDF 表示に倣い、各関数で `SR@10^k` (k = -1, -2, -3, -4, -5, -7, -10) を `summary.csv` の `sr_1e-1, ..., sr_1e-10` 列で参照可能。

### 2. 平均評価回数（Evals to target）

成功 run のみを対象とした目標到達評価回数の**平均** `evals_succ_mean`（失敗 run は集計から除外、ERT のような max_evals ペナルティ補正は行わない。全 run 失敗時は `---`）。成功 run のみを対象とするため評価回数のばらつきは小さく外れ値は生じにくいので、中央値ではなく**平均で評価する**（ランキングもこの平均値で算出）。SR が同等なら少ない評価回数が優位。**必ず SR と併せて読む**: 成功率が低い手法では少数の成功 run だけで平均が決まる点に注意。`summary.csv` には参考用に中央値 `evals_succ_med` と、旧来の `ert`（失敗 run を max_evals でペナルティ計上した BBOB 標準値）も併記。

### 3. 統計的優位性（Wilcoxon 符号順位検定）

MC-ESO（V1）を reference とし、各手法を seed-paired で比較。`wilcoxon.csv` に関数 × 比較対手の p 値を保存。

- `p_value_two_sided`: 二側 p 値（差があるか）
- `p_value_ref_better`: 片側 p 値（MC-ESO が比較対手より優れているか）
- 有意水準 α=0.05。p < 0.05 で「有意差あり」と判定し、A12 で効果量（negligible/small/medium/large）も併記。
- 判定は **quick n=20** で行う。n=20 は標本数が限られ signal-to-noise が高くないため、僅差・単一関数の有意差は効果量（A12）と関数別の方向性も併せて慎重に解釈する。

### 4. 参考: CEC 式の平均誤差の順位（2026-10-13 追加）

CEC の競技の慣例に合わせた順位。関数ごとに、run ごとの最終誤差 f − f*（**1e-8 未満は 0**）の平均で手法に順位をつけ（同着は平均順位）、関数をまたいで平均する。精度の閾値を問わず誤差の大きさで比べるので、SR@1e-10 とは別の面を見る（2026-10-12 の 10D・34 手法では SR@1e-10 が 2 位の MC-ESO がこの順位では 9 位）。計算は `core/run_data.py` の `cec_mean_errors` / `cec_ranks`（run ごとの `dim{N}/stats/{関数}.csv` から）。`scripts/analyze_quick.py` の [5] と Results UI のランキングの「CEC 順位」列が同じ関数を使う。**判定は従来どおり 3 指標で行い、これは併記する参考値**。

### 多解（MMO）報告

大域最適解が複数ある関数（C01 Himmelblau=4 / C02 Six-hump=2 / C03 Shubert=18）では、SR（= 1 つでも到達したか）に加え、MC-ESO の「並行的な多解探索」能力を直接計測する。指標は走行後に `history_x`（全評価点）と `benchmark.optima_pos`（既知の全大域最適解座標）から後付け計算され、**最適化器は一切変更しない**（＝ SR は定義上不変）。`core/runner.py:optima_found_mask` / `peak_metrics` が正準実装。

- **Peak Ratio (`pr_1e-2`, `pr_1e-4`)** — 既知 K 個の大域最適解のうち、`f ≤ tol` かつ最近傍割当で半径内に評価点が落ちた解の割合（run 平均）。各評価点は最近傍の最適解 1 つにのみ帰属させ、近接最適解（Shubert は最小間隔 ~0.88）での二重カウントを防ぐ。
- **MMO Success Rate (`mmo_sr_1e-2`, `mmo_sr_1e-4`)** — K 個**すべて**を見つけた run の割合。
- `n_optima` 列に K を記録。`summary.csv` の `mean_optima_found` / `mean_optima_rate` は従来からの `tol=1e-4` 単一値（後方互換）。
- 注意: 発見は**時間的**（走行中にいずれかの世代で訪れた）で、厳密な「同時保持」ではない。

### 多解報告（CEC2013 ルール, niching スイート）

上の Custom 向け PR は**全評価点** (`history_x`) から後付けで数えるため、密にサンプルするだけの手法（ランダム探索・多点 restart）を過大評価する。niching スイートでは競技の規則どおり、**run が「解」として報告した集合だけ**を採点する（`core/runner.py:niching_peak_metrics`）。

- **報告集合** = 最終集団 ＋ restart 系手法の各 restart の best（`OptimizeResult.final_solutions`）。MC-ESO は生存ホスト＋永続系統アーカイブ、NM-Restart / IPOP / BIPOP / CMA-ES は restart best ＋最終集団、集団を持たない場合は best 1 点。f の良い順に `max(100, 2K)` 点で打ち切る。
- **計数** (`count_goptima`) は公式 `how_many_goptima` と同じ順序: 報告集合を f 順に並べ、既採用点から rho より遠い点だけを seed として拾い、**その後で**精度 ε 内かを判定する。良いが不正確な点がニッチを塞ぐ挙動まで含めて再現する（冗長な報告を罰するのがこの指標の要点）。
- **GECCO'2024 suite（`M**`）だけは rho ではなく最近傍で数える** (`count_goptima_nn`、その106)。この suite は **rho を配布しておらず**、PR を「目標精度 ε_f 以内で発見された大域最小の割合」と**目的関数空間だけで**定義している（`external/mmo2024/docs/competition_setup_TR2024001.txt` §4）。したがって `niche_rho is None` の benchmark は、`f ≤ ε` の報告点を**最近傍の最適に帰属**させ相異なる最適の数を返す経路に落ちる（`core/runner.py:_niching_counts`）。**`scripts/niching/hunt_coverage.py --null` の着地帰属と同じ規則**なので、手法の実測と null の上限が同じ土俵に載る。CEC2013（`N**`）の rho 経路は一切変わらない。
- 列は `cec_pr_{ε}` / `cec_sr_{ε}`（ε = 1e-1 … 1e-5）、その平均 `cec_pr_mean` / `cec_sr_mean`、報告点数 `n_reported`、`cec_k`。`scripts/analyze_quick.py` が `[1b]` 節で集計する。
- **手法の判定に `cec_pr_1e-1` を使わない**（2026-09-03 その28）。報告規則を全手法で揃えると **N07 で 7 手法中 7 手法が PR@1e-1 = 1.00 に張り付く**一方、**eps ≤ 1e-3 では上位 2 位が全 5 関数で一切動かない**。1e-1 は探索の質ではなく**報告規則の質**を測っている。1e-1 / 1e-2 は参考値として併記してよいが、順位の根拠にしない。**判定は ε ≤ 1e-3 で行う。**

#### precision / F1（`cec_pre_{ε}` / `cec_f1_{ε}` / `cec_f1_mean`）

PR は **recall だけ**の指標である。K 個のうち何個を当てたかしか見ないので、**採点上限 `max(100, 2K)` まで報告点を水増しする代償がゼロ**になる。precision（報告点のうち大域最適だった割合）と、その調和平均 F1 を同じ報告集合に対して併記する。

- run ごとに比を取ってから平均する（平均の比ではない）。報告点の多い run を少ない run で相殺できないようにするため。
- **PR と F1 で順位が変わる**（2026-09-05、niching 7 関数 × 15 seed × 5000 評価、`results/20260905_125927_f1metric_quick/`）。ε=1e-3 の平均で NMMSO 0.56 → 0.52 とほぼ不変な一方、MC-ESO 0.37 → 0.13、NM-Restart 0.48 → 0.21、MAP-Elites 0.04 → 0.01。NMMSO は発見したモード数だけを報告する（K=4 の N04 で 4 点）が、他手法は K に関係なく集団サイズ分（約 30 点）を出すため。
- **K の小さい関数で PR は飽和する。** N04（K=4）/ N05（K=2）は 7 手法中 5 手法が PR = 1.00 で並ぶが、F1 は NMMSO 0.99 / 0.67 に対し MC-ESO 0.17 / 0.13 と分離する。

#### 報告集合の rho 重複（2026-09-05）

MC-ESO の報告集合は**同じ盆地の重複が半分以上**を占める。報告集合に rho-greedy フィルタ（f の良い順に、既採用点から rho より遠い点だけ残す）をかけると、**PR は全関数で完全に不変のまま** precision だけが上がる（10 seed、ε=1e-3）:

| 関数 | 報告点数 | precision | F1 | → | 点数 | precision | F1 |
|---|---|---|---|---|---|---|---|
| N05-SixHumpCamel | 28.6 | 0.07 | 0.13 | | 3.5 | **0.85** | **0.88** |
| N06-Shubert2D | 27.6 | 0.14 | 0.17 | | 11.5 | **0.49** | **0.26** |
| N07-Vincent2D | 30.6 | 0.15 | 0.14 | | 13.3 | **0.53** | 0.19 |
| N10-ModRastrigin2D | 31.1 | 0.18 | 0.26 | | 18.9 | 0.34 | 0.38 |
| N04-Himmelblau | 29.7 | 0.10 | 0.17 | | 20.9 | 0.14 | 0.23 |

追加評価はゼロ（純粋な後処理）で、報告集合の規則は競技が許す範囲内。**N06 では重複除去後の MC-ESO の F1 0.26 が NMMSO の 0.03 を上回る。** N04 だけは重複が少なく（29.7 → 20.9）precision がほとんど上がらない ＝ 重複ではなく最適解から外れた点が多い、別の失敗。

#### rho 依存性（2026-09-05、測定済み・問題なし）

分野では PR の niche 半径依存が批判されている（[related_work.md](related_work.md)）が、**この設定では効かない**。同じ run を rho × {0.5, 1, 2} で採点しても PR はほぼ動かない（10 seed、ε=1e-3。最大の変化は N07-Vincent2D の NMMSO が 2rho で 0.68 → 0.61、他は 0.00〜0.03）。**半径非依存の指標（Robust PR / HVPI）を導入する動機は、現時点では実測上ない。**

> **SR@1e-10 は絶対死守**: 多解探索の改善でも SR@1e-10 を下げる構成は採用しない。最低 1 解は深精度到達を保証する。

---

## 結果の見方（可視化）

**2026-10-09 から、図の主役は Results UI の対話的な図**（収束・探索の様子・MC-ESO の内部。[web.md の「図（関数ビュー）」](web.md)）。run は図の材料として小さなデータだけを必ず書く:

- `dim{N}/curves/{Func}.json.gz` — 手法ごとの f − f* の中央値と四分位（間引いた評価回数の格子、log10）。1 関数数 KB。`publish` で `runs/` にも入る。
- `dim{N}/mceso_runs.csv` — MC-ESO 系の手法の run ごとの要約（ルート、確定時点、スピルオーバー・盆地乗換えの回数、経路ごとの評価の割合、集団サイズ）。

全評価点・集団・内部状態の時系列は保存しない。UI がその run を同じ seed で**再実行**して出す。

**計算環境の記録（`env.json`、2026-10-09 から）**: run は**同じマシンでは bit 単位で再現するが、マシンが違うと再現しない**（線形代数ライブラリと CPU の命令で固有分解の末尾の bit が変わり、そこから探索の経路が分かれる。[findings.md](findings.md) の macOS とクラウドの不一致、2026-10-08 の既定値の 2D が正準環境 93.33% / この Windows PC 94.0%）。そこで quick は run ごとに `env.json`（OS、CPU、Python / numpy / scipy の版、BLAS / LAPACK、`OPENBLAS_CORETYPE`、ホスト名と、数値に効く項目だけのハッシュ `fingerprint`）を書き、`publish` は `runs/` にも写す（`core/env_info.py`）。**別の環境の run どうしの差には環境の差が混ざる**ので、比べるのは同じ `fingerprint` の run の中で。2026-10-08〜09 にこの PC で回した run には後から書いた（`backfilled` 欄つき）。

以下の画像は `--viz` を付けたときだけ作られる（論文用の静止画が要るとき向け）。`results/YYYYMMDD_<commit>/dim{N}/` 以下に**関数 × 手法ごとの個別ファイル**として保存される。静的図は SVG（ベクター）、アニメーションは WebP（GIF より 30〜50% 小容量、非対応環境では GIF フォールバック）。

### ファイル命名規則

```
dim{N}/
  {Func}_landscape.svg          — 2D 等高線 + 3D サーフェス（関数依存のみ、2D 関数のみ）
  {Func}_convergence.svg        — 全手法の収束曲線比較
  {Func}_{Method}_evals.webp    — 評価点蓄積アニメ（単一手法、2D のみ）／ _evals_failed.webp
  {Func}_{Method}_runs.webp     — 探索軌跡アニメ（単一手法、2D のみ）
  {Func}_{Method}_population.webp / _population_failed.webp
  {Func}_{Method}_3devals.webp  — 3D 評価点蓄積（3D 関数のみ）／ _3dpopulation.webp
  {Func}_{Method}_outbreak_dyn.svg  — アウトブレイク内部動態（MC-ESO 系手法のみ）／ _outbreak_dyn_failed.svg
  stats/{Func}.csv
  summary.csv
  wilcoxon.csv
```

### 可視化タイプ一覧

| タイプ | 説明 |
|---|---|
| `landscape` | 2D 等高線 + 3D サーフェス（関数形状のみ） |
| `convergence` | 全手法の収束曲線を 1 枚に比較 |
| `evals` / `evals_failed` | 評価点の蓄積アニメ（ベスト/ワースト run） |
| `runs` | 1 フレーム=1run の探索軌跡アニメ |
| `population` / `population_failed` | 集団配置の推移アニメ |
| `3devals` / `3dpopulation` | 3D 関数用の評価点・集団アニメ |
| `outbreak_dyn` / `outbreak_dyn_failed` | 4 段の SVG（x 軸は評価回数で共通）: ①歩幅 σ（全体の σ / 宿主の σ の中央値と四分位 / 子ごとの σ）、②最良値 f − f*、③系統の数、④停滞カウンタとスピルオーバーの閾値（300 × D/2）。2 軸グラフはやめた |

### 画像の読み方

- **`landscape.svg`** — 左: 2D 等高線（暗い = f が低い = 最適解に近い）+ 黄丸 = 真の最適解。右: 3D サーフェスプロット。
- **配色（2026-10-09 から）** — Results UI と揃えている。手法の色は**手法ごとに固定**で、MC-ESO は深緑、主比較 7 手法（CMA-ES / IPOP / BIPOP / DE / L-SHADE / PSO / SaVOA）に 1 色ずつ、それ以外の手法は灰色の「その他」（`core/visualize.py` の `_METHOD_COLOR`。並びは dataviz の配色検査を通したもの）。地形は 1 色相の濃淡（濃いほど f が低い）、★（白抜き・赤）が大域最適。ラベルは日本語（CJK フォントが無い環境では豆腐になる）。
- **`landscape.svg`** — 左: 2D 等高線（濃いほど f が低い）＋ ★ = 大域最適。右: 3D 曲面（log(1 + f − f_min)）。
- **`convergence.svg`** — x 軸: 評価回数、y 軸: f − f*（対数）。線は**全 run の中央値**、帯は四分位（色の付く手法のみ）。点線が SR の主指標の閾値 1e-10。f − f* = 0 は 1e-12 に描く。
- **アニメーション（runs）** — 点: 評価点、細線: 最良点の更新軌跡、● 緑 = 最終最良点が f − f* ≤ 1e-4、✕ 赤 = 未到達。
- **アニメーション（population）** — 点: 集団、円: 宿主ごとの σ（MC-ESO のみ）。右上の「広がり」は集団の座標の最大幅（収束すると ★ に重なって見えなくなるため）。
- **3D アニメーション** — 色は 1 色相（青）で、**濃いほど f が低い / 最適解に近い**。カメラが 30°→210° 回転。
