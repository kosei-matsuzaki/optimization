# CLAUDE.md

MC-ESO（提案手法）と既存最適化手法を BBOB 等のベンチマークで比較する研究プロジェクト。
本ファイルは作業時に遵守するルールをまとめる。コード・構成の詳細は領域別ドキュメント（`docs/`）を参照。

## ドキュメント（領域別 docs/）

詳細は `docs/` 配下に領域別で分割している（`README.md` はリンクのみ）。作業対象の領域に入る**前に該当ドキュメントを参照**し、変更後は**該当ドキュメントを更新**すること。記述とコードが常に一致した状態を保つ。

| ドキュメント | 範囲 |
|---|---|
| [README.md](README.md) | プロジェクト概要 ＋ 各 docs へのリンクのみ |
| [docs/mceso.md](docs/mceso.md) | 提案手法 MC-ESO（`core/optimizers/mceso.py`）のコンセプト・アーキテクチャ・パラメータ・新規性 |
| [docs/baselines.md](docs/baselines.md) | 比較対象の既存手法（`core/optimizers/` の CMA-ES / IPOP・BIPOP / PSO / DE / L-SHADE / SaVOA） |
| [docs/experiments.md](docs/experiments.md) | ディレクトリ構造・実行方法（run.sh）・実験条件・ベンチマーク関数（`core/benchmarks.py`）・評価基準・結果の見方 |
| [docs/related_work.md](docs/related_work.md) | 多峰（niching）分野の関連研究・標準ベンチマーク・指標・先行例の整理 |
| [docs/history.md](docs/history.md) | 試した工夫・フラグ・ablation 記録（採用 / 不採用とその理由） |
| [docs/findings.md](docs/findings.md) | 現テーマ（単一解性能）の確定した測定結果（基準値・関数別の内訳・環境と再現性） |
| [docs/research_loop.md](docs/research_loop.md) | 研究ループの運用・方針欄・測定ジョブのキュー・作業ログ |
| [docs/archive/](docs/archive/) | 一時停止・終了した路線の要約（全文は git タグ `archive/*`） |
| [docs/web.md](docs/web.md) | Results UI（Flask アプリの構成・アーキテクチャ・ルート/API） |
| [docs/report.html](docs/report.html) | **非専門家向けの現況レポート**（この分野の予備知識なしで読める説明。Artifact として公開してある）。**俯瞰ルーチンが status.md を書き直したあとに同じ内容へ更新する**。数値は必ず status.md か記録に載っているものだけを載せる ＝ レポートは翻訳であって出典ではない |

- 更新対象の振り分け: 提案手法 MC-ESO の変更 → `docs/mceso.md`、ベースライン手法の変更 → `docs/baselines.md`、ベンチマーク関数・実行・条件・評価基準の変更 → `docs/experiments.md`、試行錯誤・フラグの追加削除 → `docs/history.md`、関連研究の調査結果 → `docs/related_work.md`、web 配下の変更 → `docs/web.md`、プロジェクト概要・docs リンク構成の変更 → ルート `README.md`。**現況・結果の数字が変わったら `docs/report.html` も更新する**（俯瞰ルーチンの担当。留保の節は読みやすさのために弱めない）。

## 実行ルール

### main.py（本番実験）

- `main.py` の実行はこのローカル PC 上では行わない。
- 実行は必ず **GitHub Actions workflow** 経由で行う。
- コードの変更後は、リモートのワークフローをトリガーして結果を確認する。

### quick_check.py / run.sh（ローカル確認・実験管理）

- `quick_check.py` はローカルでの軽量動作確認専用スクリプト。
- **`./run.sh quick` はユーザーから「検証して」「比較して」「分析して」などの明示的な指示があった場合のみ実行する。コード変更後の自動動作確認目的では実行しない。**
- `./run.sh quick` を使うこと。`python3 quick_check.py` を直接呼ばない。
- 実験管理は `run.sh` で行う（trigger / download / quick / stop / list / status / ui / loop / publish の 9 個。末尾の `case` 文）。
- 結果はすべて `results/YYYYMMDD_HHMMSS_<commit>/` にバージョン管理される。`results/` は PC ごと（git 管理外）。他の PC と共有する run は `./run.sh publish results/<run>` で `runs/`（git 管理、数値のみ・CSV.gz）に写して commit する。
- 手法の検証・比較・分析は「比較手法設定 → `./run.sh quick` 実行 → monitor → `scripts/analyze_quick.py` で 3 指標分析 → 判定」の順で行う。比較手法は `--methods` で必要分だけに絞る（不要なベースラインを回さない）。詳細は [docs/experiments.md の評価の分析・自動化](docs/experiments.md#評価の分析自動化) を参照。

## Claude の構成（`.claude/`）

`.claude/agents/`・`.claude/commands/`・`.claude/skills/` は**版管理下にある**（`.claude/` 配下の他はローカル状態なので ignore）。エージェントやコマンドを足したら commit すること。

| コマンド | 中身 | 使いどき |
|---|---|---|
| `/status` | `./run.sh loop` の要約 | 現況を知りたいとき。判断待ち事項が最初に出る |
| `/professor` | `professor` エージェント | 方針を決める前、路線に踏み込む前、手が動いているのに前進感がないとき |
| `/summary` | `librarian` エージェント | 記録が実態からずれた疑いがあるとき。**主張せず条件つきで記述するだけ** |
| `/tidy` | `curator` エージェント | `scripts/` や `analysis/` が散らかったとき、路線を畳んだ直後、マージ前 |
| `/docs-check` | `docs-keeper` エージェント | コード変更後、マージ前、記述が古い疑いがあるとき |
| `/merge-loop` | `research-loop` → `main` | 1 日 1 回を目安 |
| `/slides` | `slide-designer` エージェント | スライド（`presentation/`）を作る・直す・レビューするとき |

**スライドの作成・修正は `.claude/skills/slide-design/SKILL.md` の規約に従う**（ユーザーの指示を整理したもの。デッキ固有の数値は各デッキの `build/DESIGN.md`）。デザイン・構成・文章について今後のスライド全般に当てはまる指示を受けたら、その都度 SKILL.md を更新して commit する。

エージェントの役割は意図的に分けてある。`professor` は**判断する**（意義・新規性・弱点）、`librarian` は**記述するだけ**（推奨も順位づけもしない）、`curator` は**片付ける**、`docs-keeper` は**記述とコードを一致させる**。判断と記述を同じ担当に混ぜると、記録が主張に寄って読めなくなる。

## 研究ループの役割分担

2026-09-29 から運用 A（判断は対話、重い測定はクラウド）。詳細は [docs/research_loop.md](docs/research_loop.md)、現況は [docs/status.md](docs/status.md)（毎回上書き）。

| 役割 | 担当 | 頻度 | 権限 |
|---|---|---|---|
| 決定 | ユーザー | 随時 | `docs/research_loop.md` の「方針」欄。**すべてに優先**。既定値の採用を承認する |
| 設計・判定 | この Claude Code セッション | 随時 | 診断・腕の実装・3 指標での判定・**測定ジョブを書く**・記録の統合。既定値の変更はユーザーの承認後 |
| 測定 | クラウド execute ルーチン | 1 時間ごと（ジョブが無ければすぐ終了する。作業中のジョブがあれば何もせず終了する。2026-10-13 から） | 測定ジョブの先頭を書かれたとおりに回して記録する。**問いの選択・並べ替え・腕の作成・既定値の変更・採否の判断は禁止** |
| 現況まとめ | クラウド review ルーチン | 週 1 回 | `status.md` と `report.html` を書き直す。測るべきものは status.md に提案するだけ。**実験とキューの編集はしない** |

- クラウドの環境が**正準環境**（ローカルの macOS では base が再現しない。2026-09-29 に確認。numpy は同じ 2.4.6 なので原因は未特定で、線形代数ライブラリの差が候補）。ローカルの quick の結果は、同じ run の中の base と腕の比較にだけ使う。

## ファイルを増やすときの規約

自動サイクルが 1 時間ごとに書き込むので、放置すると生データがリポジトリを埋める（実際に差分の 99.7% が機械の吐いた CSV になった）。

- **行単位の生 CSV は `.csv.gz`。** 生のまま置いてよいのは数百行までの集計結果。
- **数値は必ず `docs/` に書き出してから commit する。** CSV は再解析用の控えであって、結論の置き場ではない。
- **路線を畳んだら、その生データも消す。** 結論は docs にあり、git 履歴からも取り出せる。
- `analysis/` はテーマごとにサブディレクトリを切る。**トップレベルには置かない。**
- 閉じたテーマのスクリプトは `scripts/<theme>/` へ移す。`scripts/` 直下は現行のキューが呼ぶものだけ。
- `research-loop` は 1 日 1 回を目安に `main` へマージする（`/merge-loop`）。溜めると差分が読めなくなる。
- **docs には行数の上限がある**（`scripts/check_doc_size.py` の `CAPS` が正。例: status 120 / research_loop 300 / findings 400 / その他 1000）。**commit 前に走らせ、超えたら統合してから commit する。** 2026-09-29 に `acceptance_topology.md` が 15,037 行まで育ち、誰も読めなくなった。
- **路線を一時停止・終了したら、docs は要約だけ `docs/archive/` に残し、全文は git タグ（`archive/<路線名>-<日付>`）で固定して作業ツリーから外す。**

## Git

- **`git push` はユーザーから明示的に指示されるまで行わない。**
- コミットまでは行ってよいが、push は必ず指示を待つこと。

## 研究上の考慮事項

### 提案手法の価値・意義の評価

- 実装・変更を行う前に、その手法が**研究として価値・意義があるか**を検討する。
- 以下の観点から評価する:
  - 既存手法との差別化（新規性）
  - 実験的な裏付けの有無（再現性・公平な比較）
  - 対象問題における理論的・実用的な意義
  - 関連研究との位置づけ
- 意義が不明確な場合は実装前にユーザーに確認する。
- MC-ESO の既存手法との差別化・新規性の現状整理は [docs/mceso.md](docs/mceso.md)、過去に試した工夫の採否は [docs/history.md](docs/history.md) を参照（同じ検証の再実施を避ける）。

### 手法比較・評価の基準（遵守ルール）

指標の定義・読み方の詳細は [docs/experiments.md の評価方法論](docs/experiments.md#評価方法論) を参照。作業時に必ず守るルールは以下:

- 手法を比較・評価する際は、必ず **3 指標**（SR / 平均評価回数 `evals_succ_mean` / Wilcoxon 検定）を揃えて報告する。単一指標（SR のみ等）での判定は不可。
- **v3（2026-10-13〜）の改善は CEC 式の平均誤差の順位を主に見る**（ユーザー決定。SR@1e-10 は深すぎ、特定の関数で数値が良くなりがちなため）。順位は相対指標なので、既定・腕と比較手法（ELSHADE-SPACMA・LSHADE-SPACMA・EBOwithCMAR・L-SHADE・IPOP-CMA-ES）を同じ run に並べて `scripts/analyze_quick.py` の [5] で出す。SR@1e-2/1e-4/1e-7/1e-10 は併記する。
- **特定のベンチマークに合わせ込まない**（ユーザー決定 2026-10-13）: 腕の調整は `--instances 1-5` で複数 instance に run を散らして測り、採用の前に調整に使っていない instance（6〜10）と別 seed（`--seed-offset`）で確かめる。20D も見る。
- 2026-10-12 までの主指標は SR@1e-10 だった（v2 までの採否はそれで決めた）。
- **評価は BBOB-24（F01-F24）で集計・判定する**。**関数別の改善・悪化を必ず列挙**する（regression の見落としを防ぐ）。
- **Custom ベンチ（C01-C11）は評価の主対象ではない**。多峰・多解性能など特定の目的を重視して確認したいときにのみ `--custom` で追加参照する（判定の採否は原則 BBOB-24 で決める）。
- Wilcoxon は `MC-ESO` を reference とし α=0.05、A12 効果量も併記。

### 評価範囲・実行コマンドの基準（判定は quick n=20 / eval=5000 で統一）

- **手法の検証・評価はすべて `./run.sh quick --all --n-runs 20 --max-evals 5000` で行う**（quick のデフォルトが n_runs=20 / max_evals=5000 なので `--all` だけで可）。`--all` は **2 次元 BBOB-24（F01-F24）のみ**を回す。quick-12 サブセットでの判定は不可。
- **5 次元・10 次元・20 次元の BBOB-24 も見る**（`--all --dim 5 --max-evals 12500` / `--dim 10 --max-evals 25000` / `--dim 20 --max-evals 50000`、予算は `2500×D`。20D と公式予算 10000·D はクラウドのキューで）。2026-09-27 のユーザー決定「2D の SR@1e-10 を下げる変更は高次元で上がっても採用しない」は、v3 では 2D の CEC 式の順位を下げないことの歯止めとして読む（明示の撤回が無いので、2D の SR@1e-10 の大きな悪化も併せて報告する）。
- **Custom ベンチ（C01-C11）を確認したい場合のみ `--all --custom` を使う**（多峰・多解など特定目的の参照用。判定の採否は原則 BBOB-24 で決める）。Custom 単独は `--funcs C01,C02,...` で選択できる。
- **GitHub Actions の `./run.sh trigger`（n=100）は裏で補助的に回す実験であり、手法の検証・評価では参照しない。** 評価の根拠は常に上記 quick n=20 の結果とする。
- 結果は `results/YYYYMMDD_HHMMSS_<label>_quick/dim{N}/{summary,wilcoxon}.csv` から 3 指標を集計して報告する。
- ベンチマーク関数・指標カラムの詳細は [docs/experiments.md](docs/experiments.md) を参照。
