# 研究ループ（2026-09-29 から 運用 A）

このファイルは、クラウドの測定ルーチンと対話セッションの間の引き継ぎ書である。**上限 300 行**（`scripts/check_doc_size.py` が検査する）。

- 現在のテーマは **MC-ESO の単一解性能（1 つの最適解をどれだけ精度よく速く見つけるか）の向上**。
- 確定した測定結果は [findings.md](findings.md)、手法の工夫の採否は [history.md](history.md)、いま何が言えるかは [status.md](status.md)。
- 一時停止中の多解路線（peak ratio）は [archive/multisolution.md](archive/multisolution.md) に要約がある。全文は git タグ `archive/multisolution-2026-09-29`。

---

## 運用（2026-09-29 のユーザー決定 ＝ 案 A）

| 役割 | 担当 | 頻度 | やること | やらないこと |
|---|---|---|---|---|
| **決定** | ユーザー | 随時 | 下の「方針」欄に書く。**すべてに優先する**。既定値の採用を承認する | — |
| **設計・判定** | 対話セッション（Claude Code） | 随時 | 診断・腕の実装・判定・既定値の変更案。**下の「測定ジョブ」を書く**。記録の統合と docs の上限の維持 | ユーザーの承認なしに既定値を変えない |
| **測定** | クラウドの測定ルーチン | 1 時間ごと（キューが空ならすぐ終了する。作業中のジョブがあれば何もせず終了する。2026-10-13 のユーザー指示） | 「測定ジョブ」の先頭を、書かれたとおりに回して集計し、結果を記録する。**正準環境**（ローカルの macOS では base が再現しない。原因は未特定） | 問いを選ぶ・並べ替える・腕を作る・既定値を変える・採否を判断する |
| **現況まとめ** | クラウドの俯瞰ルーチン | 週 1 回 | [status.md](status.md) と [report.html](report.html) を書き直す。次に測るべきものを status.md に**提案**する | 実験。キューの編集 |

**なぜこの形にしたか**: 旧運用（6 時間ごとに 1 問を自律で選んで測る）は、判断の絡む手法開発に向かなかった。
テーマ切替後の 6 サイクル（その177〜その182）のうち、手法の実験は 1 回だけだった。
しかも両ルーチンは既定値の変更を禁じられていたので、改良を採用する経路がそもそも無かった。
いまは判断を対話で速く回し、重い測定と正準環境での再現だけをクラウドに任せる。

---

## 方針（ユーザーが書く欄）

**この欄はユーザーが書く。すべてに優先する。**
09-08 / 09-11 の決定（多解路線の指示）は路線の一時停止に伴いアーカイブへ移した（[archive/multisolution.md](archive/multisolution.md)）。

### 2026-11-09（ユーザー決定）— `v5_wg15` を既定に／どんどん進める

1. **`v5_wg15`（停滞の波の λ を波の予算で 1.5·D² 世代以上回せる大きさに。`wave_gen_floor=1.5`）を既定にしてよい。** 10D 以下は前の既定と bit 一致、15D・20D が上がる。旧既定は `MC-ESO-v4`、以後の腕は `v6_*`（新既定の上）。
2. **どんどん進める。** 次は Gallagher（F21 / F22）と CEC2022 に向けた腕。10-13・10-14 の決定は引き続き有効。

### 2026-10-30（ユーザー決定）— `v4_k50fR_r50` を既定に／v5 として改善を続ける

1. **`v4_k50fR_r50`（隔離 50%・予報の子のルート限定・乗換え後の延命・回復 50）を既定にしてよい。** 資料（web・README など）もすべて更新する。旧既定は `MC-ESO-v3`、以後の腕は `v5_*`（新既定の上）。
2. **その後 v5 としてさらに改善に取り組む。** 10-13・10-14 の決定（CEC 順位を主に、合わせ込まない、既存手法へ寄せていかない）は引き続き有効。

### 2026-10-14（ユーザー決定）— 既存手法は「考え方」を参考にし、探索を丸投げしない

1. **既存手法（CMA-ES・DE など）の考え方を MC-ESO の機構に取り込むのはよい。切り替えの判断だけ MC-ESO が行い、残りの探索を既存手法に任せる（終盤を丸投げする）方向は取らない。** 予算を分け与える分不利で、大きな性能改善につながらないため。
2. **（2026-10-15 補足、ユーザー）pycma の波などを使うなということではない。** CMA-ES が得意な場面で引用するのは構わない。問題は研究の進め方で、**改良を重ねるごとに既存手法へ寄せていく（予算や局面を既存手法に渡す範囲を広げていく）ことは避ける。** 改良は MC-ESO 自身の機構（感染のチャネル・学習共分散・スピルオーバーなど）の側で行う。
   - これに従い、外部委譲を広げる v3 の腕（CMA 株の並走 `strain_*`、試し打ち `probe_*`、引き渡しの拡張）は畳む。既定の停滞時の波・封じ込めは残す（外す必要はない）。

### 2026-10-13（ユーザー決定）— `v2_scan2d` を既定に／v3 は CEC 順位を主に／特定のベンチマークに合わせ込まない

1. **`v2_scan2d` を既定にしてよい**（10D の一般化の検証の結果が出てから実装し、資料を更新する）。
2. **v3 としての改善は CEC 順位（run ごとの誤差、1e-8 未満は 0、の平均による順位）の改善を主に意識する。** SR@1e-10 は深すぎ、特定の関数で数値が良くなりがちなため。
3. **特定のベンチマークに特化しない**: 複数 instance での検証、20D より上での検証などを行う。

（対話セッションの運用案。上の決定の実装）v3 の腕は `--instances` で調整用 instance（1〜5）に run を散らして測り、CEC 順位は既定・腕と比較手法（ELSHADE-SPACMA・LSHADE-SPACMA・EBOwithCMAR・L-SHADE・IPOP-CMA-ES）を同じ run に並べて出す。5D / 10D / 20D を見て、採用の前に調整に使っていない instance（6〜10）と別 seed で確かめる。3 指標の報告は続ける。

### 2026-10-05（ユーザー決定）— 論文は手法の改良で書く／ablation と分析は進めてよい／ルーチンの間隔を一時的に短くする

1. **論文の主題は「診断」にしない。** MC-ESO の改良（性能の向上）を主題にする。負ける機序の測定は、改良の根拠として使う。
2. **ablation などの分析の実験は進めてよい。** professor の指摘（2D の勝ちがどの部品から来ているかが未測定）を受けて、2D の部品ごとの ablation をジョブ 1 に置いた。
3. **測定ルーチンの間隔を一時的に 2 時間ごとにする**（キューの 1〜3 が済むまで。済んだら 6 時間ごとに戻す）。

### 2026-09-29（ユーザー決定）— 運用を A に切り替える／docs の巨大化を止める

1. **運用を上の表のとおりに切り替える。** 手法の設計・判定は対話セッションで行い、クラウドは測定の代行と週 1 回の現況まとめに絞る。
2. **docs に行数の上限を設ける**（`scripts/check_doc_size.py`。上限は同スクリプトの表が正）。上限を超えたら、対話セッションが統合してから commit する。
3. **一時停止中の多解路線の記録（約 14,000 行）は、要約 [archive/multisolution.md](archive/multisolution.md) ＋ git タグ `archive/multisolution-2026-09-29` に置き換えた。** 09-27 の決定「後で論文化・再開できる形で消さない」は、タグで全文を固定することで守っている。

### 2026-09-27（ユーザー決定・最優先）— テーマを単一解性能の向上に切り替える。多解の路線は一時停止
**この項目は下の 09-08 / 09-11 の決定すべてに優先する。矛盾する箇所はこちらが勝つ。**
[status.md](status.md) の「ユーザーの判断を仰ぐこと」(1)(2) への回答を兼ねる。
**決定は 3 点:**
1. **主テーマを「MC-ESO が 1 つの最適解をどれだけ精度よく速く見つけるか」の向上に切り替える。** 実験と手法提案はこれを中心に行う。
   ゴール文は下の「この研究のゴール」に書き直した。
2. **09-08 の案 (C)「MC-ESO の変種を新しく作らない」は撤回する。** MC-ESO 本体の改良・新しい機構の提案を解禁する。
   採否は CLAUDE.md の規則どおり、**3 指標（SR / `evals_succ_mean` / Wilcoxon ＋ A12）を揃え、SR@1e-10 を下げる構成は採用しない。**
   09-11 の決定 (3) の「採用すると比較手法が変わる」という代償は、MC-ESO が再び提案手法になったので適用しない。
3. **多解（niching / peak ratio）の路線は一時停止する。** キューから外し、新しい測定も論文化の作業もしない。
   結論は [acceptance_topology.md](acceptance_topology.md) と [status.md](status.md) に残っているので消さない（後で論文化・再開できる形で置いておく）。
   **09-08 / 09-11 の方針のうち、新 suite・CEC2013・Score・peak ratio に関する指示は、この路線を再開するまで効力を止める。**
**評価の条件:**
- **判定の主対象は従来どおり 2 次元 BBOB-24**（`./run.sh quick --all`、n=20、5000 評価）。
- **5 次元・10 次元の BBOB-24 も必ず併記する**（`--dim 5 --max-evals 12500` / `--dim 10 --max-evals 25000`。予算は [experiments.md](experiments.md) の目安 `2500×D`）。
  高次元は伸びしろが最も大きい（10D の SR@1e-10 は 35% 程度という記録がある）ので、**改善の対象に含める**。
  **2D で SR@1e-10 を下げる変更は、高次元で上がっても採用しない。**
- **比較対象は CMA-ES / IPOP-CMA-ES / BIPOP-CMA-ES / DE / L-SHADE**（`--methods` で絞る）。高次元ではこれらと同じ条件で並べた比較がまだ無い。
- **関数別の改善・悪化を必ず列挙する。**
- **pin（CLAUDE.md の SR@1e-10 93.5% ／ evals 798）はこの環境で再現しない**（92.08% ／ 677.7）。
  **対照は同じ環境で測り直した base にすること。** pin の数値自体は書き換えない。
**進め方:**
- **最初は現在地の測定から入る**（2D の基準の測り直し、5D/10D での各手法との比較）。どの関数・次元で負けているかが分かるまで、新しい機構を作らない。
- **次に失敗の診断をする。** 負けている関数ごとに、失敗の型（精度が足りない／別の盆地に収束する／評価回数が多い）を分ける。
- **改善案は [history.md](history.md) を照合してから出す。** 同じ工夫の再検証を避けるため（V2a の UCB チャネル配分、チャネル比のスケジューラ、`migratory` などは不採用の記録がある）。
- **先行研究の調査は引き続き実装前に行う**（手順 3）。新規性の基準は 09-08 の決定 (1)（組み合わせで見る）をそのまま使う。
- 1 回の計算が 40 分に収まらない場合は、次元・関数・手法で分割してよい（分割したと書く）。

---

## この研究のゴール（毎回、着手する問いをここに照らすこと）

**MC-ESO が 1 つの最適解を見つける精度と速さを、既存手法（CMA-ES 系・DE 系）より高める。**

- **主指標**: v3（2026-10-13〜）から CEC 式の平均誤差の順位（ユーザー決定）。SR@1e-2 / 1e-4 / 1e-7 / 1e-10、`evals_succ_mean`（比べる手法どうしで同じ関数集合を平均する）、Wilcoxon（MC-ESO を reference、α=0.05）＋ A12 を併記する。2026-10-12 までの主指標は SR@1e-10。
- **判定**: 調整は `--instances 1-5`、採用の前に instance 6-10 と別 seed（`--seed-offset`）で確かめる。2D / 5D / 10D（予算 `2500×D`）はローカル、20D 以上はクラウド。**2D の CEC 順位を下げる変更は採用しない**（2D の SR@1e-10 の大きな悪化も併せて報告する）。
- **比較対象**: 標準の 16 手法パネル（[baselines.md](baselines.md)）。CEC 順位は 10 手法パネル（`scripts/single/cec_panel.py`）で出す。
- **現在地**: 2026-11-09 から既定は `wave_gen_floor=1.5` を入れた版（[findings.md](findings.md) の 9〜11 節）。パネル CEC 順位は 2D 4.44（10 手法中 2 位）・5D 4.12（1 位）・10D 4.25（1 位）・20D 4.15（8 手法中 5 位）、SR@1e-10 は 2D/5D/10D で 1 位、CEC2022 は 10D 10 位・20D 11 位。v6 の候補 `v6_sf5` は採否待ち（[status.md](status.md) の判断 (1)）。対照 `ctl_sepipop` が 20D と 10D 確認で既定を上回るのが最大の弱点（j68 で分解する）。
- **判定の注意**: `best_f` の Wilcoxon で large が出ても、SR が 100% の関数では主指標の何桁も下の差であることが多い（F06 がその例）。それだけを改善対象の根拠にしない。

**占有されている領域（単一解テーマ）**
- MC-ESO の部品は個別にはどれも既存（学習 C の rank-μ ＝ CMA-ES、リスタートでの C リセット ＝ IPOP/BIPOP、複数分布から子を作って選択に任せる ＝ DE/EDA（Sun et al. 2005））。主張できるのは組み合わせ（瞬時 EMNA 共分散と累積 CMA 共分散の同一世代並走）と次元ゲートだけ。
- 代理モデル支援の多目的 CMA-ES（Appl. Soft Comput. 2025）が、演算子のアンサンブルから候補を作り代理モデルで 1 つを選ぶ。MC-ESO の主張は「判別器を置かず、実評価の選択に裁定させる」側に置くこと。
- 2026 年の CMA-ES 変種・ハイブリッド総説（`10.1007/s11831-026-10557-z`）は未確認（クラウド環境から読めない）。通るまで「新規」「初めて」と書かない。
- **複数の手法の生成器を 1 つの共有集団で併用する骨格は占有されている**（2026-10-06 調査）。AMALGAM-SO（Vrugt, Robinson & Hyman, IEEE TEC 2009: CMA・GA・PSO・DE が同じ集団から子を作る。子の数は成功の度合いでリスタート間に再配分、選択は親子 2N からの上位選択）、HMHH（Grobler, Engelbrecht, Kendall ら, CEC 2010 / Inf. Sci. 2015: GA・PSO・DE・CMA-ES が共通の親集団を使い、新解が対応する親を置き換える）、MOS（LaTorre ら 2011）、LSHADE-SPACMA（2017）、UMOEAs（2014）、PAP（2010）。勢いのチャネル（PSO 型）を足すと「CMA＋DE＋PSO」と読まれ、HMHH との距離が縮む。この調査で見つからなかったのは、配分を成功率で学ばず地形の特徴で決める点、最悪 25% の枠に限り元の宿主とだけ比べる入れ替え、2 系統の共分散の同一世代並走。主張するなら AMALGAM-SO / HMHH との比較が要る。 **最も近いのは EA4eig（CEC 2022 優勝）**: 共有集団で CoBiDE・IDEbd・CMA-ES・jSO を併用し、枠ごとに貪欲に置換する。MC-ESO との差は配分の決め方（成功率のルーレット 対 地形ルーター）にほぼ限られる（[related_work.md](related_work.md)）。
- BBOB f24 の欺瞞ファネルは探索空間の約 70% を占める。再起動系はこの関数を解いていない（唯一 45% を出すのは再起動を持たない DE）。F24 の対策として再起動の腕を作らない。

---

## 測定ジョブ（上から実行する）

**書くのは対話セッション。** 各ジョブは、コマンド・集計・記録先まで書き切る。測定ルーチンが判断を足さなくて済むようにするため。
ジョブを取ったら行末に `(claimed YYYY-MM-DD HH:MM UTC)` を書いて即 push する。終えたらジョブを消し、下の「作業ログ」に結果を書く。
**標準の集計**: `scripts/analyze_quick.py` の [1] 全体表（SR@1e-2 / 1e-4 / 1e-7 / 1e-10、`evals_succ_mean` は比べる手法の両方で成功のある関数だけで平均）、関数別の SR@1e-10 の変化（全関数）、Wilcoxon の有意な関数（両方向、A12 つき）、参考として [5] CEC 式の平均誤差の順位（2026-10-13 追加）。

**2026-11-09 から `MC-ESO` は新しい既定（旧 `v5_wg15` ＝ 10-30 の既定 ＋ `wave_gen_floor=1.5`）。** 前の既定は `MC-ESO-v4`、その前は `MC-ESO-v3`。`v5_*` と `ctl_*` は `MC-ESO-v4` の上、`v3_*` / `v4_*` は `MC-ESO-v3` の上で走る（記録した数値が再現する）。`v6_*` は新しい既定の上。j47 / j49 / j57 のパネルの `MC-ESO` は 10-30 より前の既定なので、新しい既定のパネル順位は同じ run に入れた `MC-ESO`（または bit 一致の腕）を `cec_panel.py` の腕として読む。2D / 5D / 10D（予算 2500·D）では新しい既定は `MC-ESO-v4` と bit 一致（パネル順位 2D 4.44・5D 4.12 / 4.15・10D 4.25 / 4.46）、20D は 4.15。

**j68 の共通事項（2026-12-22）**: 腕 `v6_noscan`（走査なし）・`v6_nowave`（停滞の波なし ＝ 封じ込めの引き渡しも止まる）・`v6_core`（両方なし）は新しい既定の上（`quick_check.py`）。`ctl_sepipop` と `IPOP-CMA-ES` は `cma` ライブラリ系なので run 間で決定的でない（規則のとおり 1 関数 5pt の揺れを差の証拠にしない）。**4 本とも `./run.sh publish results/<run>` で `runs/` に写して commit する**（ジョブをまたいで束ねて集計するため。per-run stats を `analysis/` に複製しなくてよい）。組み合わせ表は `python scripts/single/combo_table.py --runs <dim ディレクトリ…> --block "<組み合わせ>,<部品>,…" [--block …] --json <出力>`（列は Solved ＝ 中央値の誤差 ≤ 1e-8 の関数数・Best / Worst ＝ ブロック内で平均誤差が最小 / 最大の関数数・Rank ＝ ブロック内の CEC 順位の平均）。関数 shard に分けたときは j61 (a20) と同じく行連結してから集計する。採否・解釈の判断はしない。

1. **【j68 (a10) 既定の分解 10D】** `./run.sh quick --all --dim 10 --max-evals 25000 --n-runs 20 --instances 1-5 --methods "MC-ESO,v6_noscan,v6_nowave,v6_core,ctl_sepipop,IPOP-CMA-ES" --jobs 4`（label `j68_a10`）。**集計**: 標準の集計（Wilcoxon の reference は `MC-ESO`）、全 24 関数の平均誤差を 6 手法で並べる（`errs_*.txt` の体裁）、パネル CEC 順位（`cec_panel.py --dim 10 --panel analysis/single/j49/j49_p10`、j67 と同じく `MC-ESO` を `newdef_MC-ESO` に改名した控えを `--arms` に。`IPOP-CMA-ES` の行はパネルの同名手法の再走なので参考）、組み合わせ表 `--block "MC-ESO,v6_core,ctl_sepipop,IPOP-CMA-ES" --block "MC-ESO,v6_noscan,v6_nowave,v6_core"`（`--json analysis/single/j68/combo_j68_a10.json`）。**検算**: この run の `MC-ESO` が j67 (a) の 10D 調整（`analysis/single/j67/summary_j67_a10_dim10_all24.csv`）の `MC-ESO` と 45 列 × 24 関数で一致するか。**記録**: `analysis/single/j68/`。 (claimed 2026-12-21 16:30 UTC)

1. **【j68 (a20) 既定の分解 20D】** `./run.sh quick --all --dim 20 --max-evals 50000 --n-runs 20 --instances 1-5 --methods "MC-ESO,v6_noscan,v6_nowave,v6_core,ctl_sepipop,IPOP-CMA-ES" --jobs 4`（label `j68_a20`）。40 分に収まらなければ j61 (a20) と同じく関数で 3 shard（F01-F08 / F09-F16 / F17-F24）に分けて連結してよい。**集計**: (a10) と同じ。パネル CEC 順位は j66 (a20) と同じパネル・同じ手順（`cecpanel_j66_a20.txt` の体裁、8 手法）。組み合わせ表は `--json analysis/single/j68/combo_j68_a20.json`。**検算**: `MC-ESO` が j66 (a20)（`analysis/single/j66/summary_j66_a20_dim20_all24.csv`）の `MC-ESO` と一致するか。**F06-F14（悪条件・回転の単峰）と F21・F22 を必ず並べる**（`ctl_sepipop` が既定に勝っていた関数と、波の代償の関数）。**記録**: `analysis/single/j68/`。

1. **【j68 (h20) 20D 確認用 instance の比較手法パネル】** `./run.sh quick --all --dim 20 --max-evals 50000 --n-runs 20 --instances 6-10 --seed-offset 7 --methods "MC-ESO,v6_sf5,RCMAES,LSHADE-SPACMA,IPOP-CMA-ES,EBOwithCMAR,L-SHADE,ELSHADE-SPACMA" --jobs 4`（label `j68_h20`）。40 分に収まらなければ関数で shard に分けてよい（20D・18 手法の 1 プロセスは j61 (m2) で OOM。8 手法は j61 (a20) で通った）。**集計**: 標準の集計、パネル CEC 順位は組み合わせ表で出す ＝ `--block "MC-ESO,RCMAES,LSHADE-SPACMA,IPOP-CMA-ES,EBOwithCMAR,L-SHADE,ELSHADE-SPACMA" --block "v6_sf5,RCMAES,LSHADE-SPACMA,IPOP-CMA-ES,EBOwithCMAR,L-SHADE,ELSHADE-SPACMA"`（Rank の列が 7 手法パネルでの順位。`--json analysis/single/j68/panel_j68_h20.json`）。調整 instance のパネル（j47、8 手法で `v4_pace` を含む）とは手法の数が違うと書き添える。**F07・F09・F21・F22 を必ず並べる**。**検算**: `MC-ESO` と `v6_sf5` が j67 (a20ho)（`analysis/single/j67/summary_j67_a20ho_dim20_all24.csv`）の同名の行と一致するか。**記録**: `analysis/single/j68/`。

1. **【j68 (k10) 輪講の組み合わせ表を正準環境で取り直す】** `./run.sh quick --all --dim 10 --max-evals 25000 --n-runs 20 --instances 1-5 --methods "LSHADE-SPACMA,L-SHADE,CMA-ES,EA4eig,jSO,EA4eig-Simpl,CoBiDE" --jobs 4`（label `j68_k10`）。(a10) と同じ instance・seed・予算なので束ねられる。**集計**: 標準の集計（[1] 全体表と [5] run 内 CEC 順位）、組み合わせ表を (a10) の run と束ねて `--runs runs/<j68_a10>/dim10 runs/<j68_k10>/dim10 --block "LSHADE-SPACMA,L-SHADE,CMA-ES" --block "EA4eig,jSO,CMA-ES,EA4eig-Simpl,CoBiDE" --block "MC-ESO,v6_core,ctl_sepipop,IPOP-CMA-ES"`（`--json analysis/single/j68/combo_j68_k10.json`）。輪講の値（`presentation/20261204/figs/data/combo_results.json`、Windows ローカル・instance 既定）と並べて書く。**記録**: `analysis/single/j68/`。

**対話セッションでやること（測定ルーチンは取らない）**: いまは無し。

---

## 規則

**測定**
- 単一 seed で結論を出さない。集計から落ちた関数を必ず報告する（24/24 そろったかを書く）。
- 3 指標をそろえる。`evals_succ_mean` は、比べる手法の両方で成功のある関数だけで平均する。
- 比較手法（`cma` ライブラリ系）は run 間で決定的でない。MC-ESO は決定的。比較手法の 1 関数 5pt の揺れをコード差の証拠にしない。

**リポジトリに残すもの**
- 行単位の生 CSV は `.csv.gz`。生のまま置いてよいのは数百行までの集計結果。出力は `analysis/<テーマ>/<ジョブ名>/`。
- 数値は必ず docs に書き出してから commit する。`analysis/` はファイル数 約 400 を上限とする。
- **docs の行数の上限**は `scripts/check_doc_size.py` の表が正。commit 前に実行し、超えていたら作業ログに 1 行書く（統合は対話セッションが行う）。

**MC-ESO を壊さない**
- `SR@1e-10` を下げる構成は採用しない。既定値を変えるのはユーザーの承認を得た対話セッションだけ。
- 診断用の変種は既定値を変えない引数として足し、`quick_check.py` に腕として登録する。

**ブランチ**
- 測定ルーチンは `research-loop` に積み、各回の最初に `git merge --no-edit origin/main` で main を取り込む。衝突したら解決せずに止める。
- 対話セッションの作業は main から切ったブランチで行い、ユーザーがマージする。

---

## 作業ログ

### 2026-11-12 j67（v6 の 3 本目、`switch_floor_after` の K=4/6 の感度・15D・20D 確認用 instance）を完走 — 要約は [history.md の v6 の節](history.md)。全文（環境・検算・関数別の平均誤差・per-run 一致）は `git show 258a580:docs/research_loop.md`、数値の控えは `analysis/single/j67/`

### 2026-11-11 j66（v6 の 2 本目 `switch_floor_after`、5D/10D・2D・20D・CEC2022）を完走 — 要約は [history.md の v6 の節](history.md)。全文（環境・検算・関数別の平均誤差・per-run 一致）は `git show dd51c4b:docs/research_loop.md`、数値の控えは `analysis/single/j66/`

### 2026-11-09 j65（v6 の 1 本目 `pace_final`、5D/10D・2D・20D・CEC2022）を完走 — 要約は [history.md の v6 の節](history.md)。全文（環境・検算・関数別の平均誤差）は `git show 00d3c31:docs/research_loop.md`、数値の控えは `analysis/single/j65/`

### 2026-11-05 j64（v5 の 4 本目、g=1.5）を完走 — 要約は [history.md の v5 の節](history.md)。全文は `git show d94979f:docs/research_loop.md`、数値の控えは `analysis/single/j64/`

### 2026-10-30〜11-01 j62・j63（v5 の 2・3 本目）を完走 — 要約は [history.md の v5 の節](history.md)。全文（環境・検算・関数別の平均誤差）は `git show d7302bb:docs/research_loop.md`、数値の控えは `analysis/single/j62/`・`analysis/single/j63/`

### 2026-10-29〜30 j61（v5 の 1 本目・`ctl_plainwave` の初の正しい測定・手法解説ページの 18 手法 run (m)/(m2)）を完走 — 要約は [history.md の v5 の節](history.md)。全文は `git show 258a580:docs/research_loop.md`、数値の控えは `analysis/single/j61/` と `runs/20261029_*_j61_*`

### 2026-10-23 j60 (c20) CEC2022 20D を完走 — 3 腕すべてがパネル内 CEC 順位で基準 8.17 を下回る（最良 `v4_k50fR_r50` 5.92）が比較手法 5 つに届かず、20D では `recover_age=50` も効く（2D の bit 一致と違う）。Wilcoxon は 12 関数で基準が腕に勝った関数 0
### 2026-10-23 j60 (d2 / d2ho / c10) 2D の 2 設定と CEC2022 10D を完走 — 2D では `recover_age=50` が 1 セルも効かず（`v4_k50_r50` は既定と bit 一致、`v4_k50fR_r50` は `v4_k50fR` と bit 一致）、`fR` を含む 2 腕のパネル CEC 順位は 4.44（基準 4.52）／SR@1e-10 は調整 94.8%（基準 94.4%）・hold-out 94.4%（基準 94.6%）。CEC2022 10D はパネル順位で 3 腕すべてが基準 6.62 を下回る（`v4_k50fR_r50` 5.54 が最良）が、13 手法の run 内順位では基準 8.83・腕も 6.29〜7.92 で比較手法（ARRDE 4.00・LSHADE-SPACMA 4.54・L-SHADE 4.96）に届かない。**CEC2022 20D はキューへ書き戻した**
### 2026-10-23 j59 (a10 / a10ho) 10D の 2 設定を完走 — パネル CEC 順位は調整・hold-out ともに 6 腕中 5 腕が基準（4.62 / 4.75）を下回り（最良は `v4_k50fR` 4.21 / 4.46、どちらでも `v4_k50f_np` だけが基準より上）、SR@1e-10 は調整で基準 64.2% に並ぶのが `v4_k50_r50` `v4_k50fR_r50np` の 2 腕・上回る腕なし、hold-out では 4 腕が基準 63.3% を上回る（最良 `v4_k50fR_r50` `v4_k50fR_r50np` 63.8%）
### 2026-10-23 j59 (a5 / a5ho) 5D の 2 設定を完走 — 調整 instance ではパネル CEC 順位で基準 4.06 を下回る腕はゼロ（最良 `v4_k50_r50` / `v4_k50fR_r50` / `v4_k50fR_r50np` 4.12）、hold-out でも 6 腕すべてが基準 4.10 以上。SR@1e-10 は調整で `v4_k50f_np` 78.3% / `v4_k50f_r50` 77.9% / `v4_k50fR_r50` 76.9% が基準 76.7% 以上、hold-out では `v4_k50fR` 77.1% だけが基準 76.7% を上回る
### 2026-10-23 j59 (a20) 20D を完走 — パネル CEC 順位は 6 腕すべて基準 5.81 を下回る（`v4_k50f_r50` 4.56 が最良）、SR@1e-10 も 6 腕すべて基準 35.4% 以上（`v4_k50fR` / `v4_k50f_r50` 37.5%）。F21/F22 の低下は 6 腕すべてで残った

