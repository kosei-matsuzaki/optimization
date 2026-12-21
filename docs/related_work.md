# 関連研究 — 低次元多峰（multimodal / niching）

調査日 2026-08-30。目標を「低次元多峰性」に設定するにあたり、多解探索（niching）分野の標準ベンチマーク・指標・SOTA と、MC-ESO の各機構に対する先行研究を洗い出した。MC-ESO 側の現状は [mceso.md](mceso.md)、採否の履歴は [history.md](history.md) を参照。

---

## 分野の構図

多峰最適化（MMO）は「1 回の run で複数の大域解を得る」問題設定で、niching はそのための多様性維持機構の総称。系統は 5 つ:

| 系統 | 代表 | 機構 |
|---|---|---|
| 古典 niching | fitness sharing (Goldberg & Richardson 1987), crowding (De Jong 1975 / Thomsen 2004), clearing (Pétrowski 1996), speciation | niche 半径で適応度を割る・近傍と置換する |
| 位相ベース | [HillVallEA](https://arxiv.org/pdf/1810.07085) (Maree+ 2018), NBC/NEA2 (Preuss) | 2 点間の線分をサンプリングして「間に山があるか」で basin を判定（hill-valley 検定）。半径パラメータが要らない |
| 斥力・タブー | [RS-CMSA-ES](https://direct.mit.edu/evco/article/25/3/439/1047/Multimodal-Optimization-by-Covariance-Matrix-Self) (Ahrari+ 2017), RS-CMSA-ESII (2021) | 発見済み解を taboo 点として部分集団を反発させる |
| 逐次 niching | Beasley+ 1993, sequential niching memetic (2011) | 1 解を見つけたら landscape を derating して再探索 |
| 多目的変換 / 代理モデル | MOMMOP, SAKT-MMEA (2023), [BSP-SMs-NEA](https://www.sciencedirect.com/science/article/abs/pii/S2210650225000641) (2025), [APDMMO](https://arxiv.org/pdf/2503.18066) (GECCO 2025) | 多解性を第 2 目的に変換 / 高価な評価を代理モデルで置換 |

DE 系の最近の総説は [Advancements in Multimodal Differential Evolution](https://arxiv.org/abs/2504.00717)（Chauhan+ 2025、2017-2024 を対象）。挙がっている未解決課題は多様性と収束の両立・スケーラビリティ・**niching パラメータ依存の削減**。

---

## 標準ベンチマークと指標 — 本プロジェクトの設定と食い違う

| 項目 | 分野の標準 | 本プロジェクト |
|---|---|---|
| ベンチ | [CEC2013 niching](https://titan.csit.rmit.edu.au/~e46507/cec13-niching/competition/cec2013-niching-benchmark-tech-report.pdf) 20 問（1D-20D、大域解 1〜216 個）。GECCO 2024/2025 は Ahrari+ の[新 tunable suite](https://dl.acm.org/doi/10.1145/3638529.3654016)（16 問、scalable composite）に移行 | BBOB-24（大域解 1 個）＋ Custom C01-C11（2D、多解は C01/C02/C03 のみ）|
| 予算 | 2D の易しい問題で 5e4 評価、難問は 2e5〜4e5 | 2D で **5e3 評価**（1/10）|
| 精度 | 精度水準 ε は 1e-1〜1e-5。**ε ≥ 1e-5 なら結果は ε に依存しない**とされ、それより深い精度は測らない | 主指標 **SR@1e-10** |
| 指標 | PR（発見した大域解の割合）、SR（全解発見率）、static F1（報告解のうち真の大域解の割合との調和平均）、**dynamic F1 = F1 を予算で積分した anytime 指標**（GECCO 2018 以降） | SR@各精度 / evals_succ_mean / Wilcoxon ＋ PR・MMOsr（後付け計算）|

指標側の批判も出ている。[Zhang & Wang 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11505590/)（Biomimetics）は「PR は出力の冗長性に無関心」として F 値（precision/recall の調和平均）を推し、さらに**解の抽出そのものに niche 半径やピーク高さの事前知識が要る**点を問題にして hill-valley ベースの peak identification（HVPI）を提案している。Robust Peak Ratio（半径設定を不要にする非二値の成功判定）も提案済み。

**帰結**: 「低次元多峰」を主軸に据えるなら、CEC2013 niching（低次元サブセット）の導入は実装以前に必要。いまの Custom 3 問（C01/C02/C03）では分野の土俵に乗らない。→ 2026-08-30 に 2D/3D サブセット N04-N10 を導入済み（[experiments.md](experiments.md#cec2013-nichingn04-n10--合成関数-n11-n20)）。一方、予算と精度の設定は分野と真逆で、そこは**あえてずらした設定として主張できる**（下記「空き地」）。

---

## 到達水準

GECCO'17 niching 競技（CEC2013 ベース）の上位は RS-CMSA が平均 PR **0.856**、RLSIS 0.822、NEA2+ 0.810。[HillVallEA](https://arxiv.org/pdf/1907.10988)（AMaLGaM-Univariate 核）は 0.847 で僅差 2 位相当。その後 RS-CMSA-ESII が過年度優勝手法を上回ると報告している。つまり **CEC2013 は上位手法が PR 0.85 前後で飽和**しており、新 suite（GECCO 2024）はこの飽和を解消するために作られた。

**新 suite の到達水準（2026-09-08 に取得した競技結果、`external/mmo2024/docs/gecco2024_results_deck.txt`）。**
MPR（5 水準 1e-1..1e-5 の平均 PR）を D 別に見ると **D=2 で 0.984（TRDE-LR）、D=5 で 0.844、D=10 で 0.651、D=20 で 0.476（いずれも 3 手法中の最良）** ＝ **飽和解消は効いており、次元が上がるほど headroom が残る。** 総合 Score（PR と static F1 の平均）は TRDE-LR 0.703 / RR-CMA-ES 0.653 / N-DAM-CMA-ES 0.057。**問題ごとの値はこの資料には無い**（上記「未読・未確認」）。

**【2026-09-12 の俯瞰で位置づけを訂正】**[Cano+ 2022 "Out of the Niche"](https://www.mdpi.com/2227-7390/10/9/1494)（Mathematics 10:1494）は multistart 直接探索で複数大域解を狙う路線を示している。本プロジェクトの NM-Restart 下限ベースライン（[baselines.md](baselines.md)）と同じ発想で、低次元では強い比較相手になる。
**ここまでが 2026-08-30 の記述で、「比較相手の候補」としてしか書かれていなかった。これは過小評価だった** —— 同論文の主張は「直接探索の多スタートが**大多数の場合に最先端 niching 手法との比較に耐える**（見つけた大域最適の数でも評価回数でも）」で、**その106 以降この研究が積み上げてきた主張（多スタート null が niching 手法に勝つ）を現象としては占有している。**
**同じ現象はビット列領域でも公表済み** —— [Lobo & Bazargani, *When Hillclimbers Beat Genetic Algorithms in Multimodal Optimization*, Evolutionary Computation 30(4):535-559, 2022](https://direct.mit.edu/evco/article-abstract/30/4/535/111270/When-Hillclimbers-Beat-Genetic-Algorithms-in)。
**【2026-09-13 その119 で訂正】OA 版は在る: [arXiv:1504.06859](https://arxiv.org/abs/1504.06859)（v2, 2022-06-09）。**
その118 は「arXiv にも題名一致の preprint が見つからない」と記録したが**誤り**で、題名は完全一致する。**本文はまだ未取得**（この環境は `arxiv.org` も egress 403）。
**抄録で確定している範囲**（その119 が検索経由で確認）: 対象は**ビット列領域の multimodal problem generator**、
理論解析は **"uniformly distributed equal-height instances"** に対する multistart next ascent hillclimbing の平均時間、
結論は「niching と交配制限を入れた EA は hillclimbing 戦略に対抗できない」、機序は**予想**（"conjecture"）として
**"the lack of structure in the space of local optima on instances of this problem class"**。
**＝ 予想の前提は「一様配置」で、その119 はこの suite の群 A が一様でない（塊）ことを 8/8 で測っている。
前提が成り立たない側で何が起きるかは、この論文は述べていない。****詳細と「残っている主張」は [research_loop.md の「占有されている領域」](research_loop.md#この研究のゴール毎回着手する問いをここに照らすこと)（2026-09-12 の 10 件目）と [status.md](status.md) の判断 (1)。**

### CEC2013 の合成関数 F11-F20（対象集合を広げる案 (A) の実額。その70 で実測）

**登録済みの N04-N10 は suite の易しい側**で、正規予算では NMMSO が実質解く（最小 0.984、その50）。
文献が headroom を名指ししているのは**合成関数 F11-F20**、とくに **F18/F19（10D）と F20（20D）**
（[RLEMMO, arXiv 2404.08242](https://arxiv.org/pdf/2404.08242)、[arXiv 2511.17571](https://arxiv.org/pdf/2511.17571)）。
suite の仕様は下表（**公式表 = 参照実装 `mikeagn/CEC2013` の `get_*`、ioh = このリポジトリが既に依存している
`ioh` パッケージ。その70 で 1 セルずつ照合し、K / rho / MaxFEs / 箱 / f_goptima は全 10 関数で完全一致**）:

| | F11 | F12 | F13 | F14 | F15 | F16 | F17 | F18 | F19 | F20 |
|---|---|---|---|---|---|---|---|---|---|---|
| 合成核 | CF1 | CF2 | CF3 | CF3 | CF4 | CF3 | CF4 | CF3 | CF4 | CF4 |
| 次元 D | 2 | 2 | 2 | 3 | 3 | 5 | 5 | **10** | **10** | **20** |
| 大域解 K | 6 | 8 | 6 | 6 | 8 | 6 | 8 | 6 | 8 | 8 |
| rho | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 |
| MaxFEs | 2e5 | 2e5 | 2e5 | 4e5 | 4e5 | 4e5 | 4e5 | 4e5 | 4e5 | 4e5 |

**K は 6-8 しかない。** 登録済みの難所（N08 K=81 / N09 K=216）とは難しさの軸が違い、
**F11-F20 は「K が大きい」ではなく「D が大きい」問題**。箱は全関数 [-5,5]^D、f_goptima は全関数 0。
**ゴール文（「K の大きい関数」）とはずれるので、対象集合を替えるならゴールの言い回しも替わる** ——
これは実行役ではなく俯瞰の判断。

#### 公表 PR の実額（その71 で取得。ここが案 (A) の headroom そのもの）

サンドボックスの egress は `arxiv.org` / `pmc` / `semanticscholar` / `dl.acm.org` を CONNECT 403 で塞ぐが、
**GitHub Actions の runner は塞いでいない**（`run.yml` の `mode: fetch_refs`、5 本の PDF を 18 秒で取得）。
以下は取得した本文からの転記で、**この環境での再実行値ではない**。

**主表: PR@ε=1e-5・正規予算・50 run**（[HillVallEA GECCO'18, arXiv 1810.07085](https://arxiv.org/pdf/1810.07085) 表 4。
同論文 5 節が「suite の 5 水準平均ではなく最高精度 1e-5 のみを使う」と明記しており、
**本テーマの判定水準（ε ≤ 1e-3）に最も近い唯一の公表表**）:

| PR@1e-5 | F11 | F12 | F13 | F14 | F15 | F16 | F17 | F18 | F19 | F20 |
|---|---|---|---|---|---|---|---|---|---|---|
| RS-CMSA | 1.000 | 1.000 | 1.000 | 0.780 | 0.748 | 0.667 | 0.688 | 0.667 | 0.505 | **0.465** |
| HillVallEA-AMu | 1.000 | 1.000 | 0.973 | 0.783 | **0.750** | 0.673 | **0.745** | 0.657 | **0.512** | 0.318 |
| 6 手法の最良 | 1.000 | 1.000 | 1.000 | 0.793 | 0.750 | 0.677 | 0.745 | 0.667 | 0.512 | 0.465 |
| **headroom** | **0** | **0** | **0** | 0.207 | 0.250 | 0.323 | 0.333 | 0.333 | 0.488 | 0.535 |

**F11-F13 の headroom はゼロ**（既に PR 1.000）。**案 (A) の実体は F14-F20 の 7 関数**であって F11-F20 ではない。

**副表: PR を 5 水準（1e-1〜1e-5）で平均・正規予算・50 run**（[HillVallEA19 報告, arXiv 1907.10988](https://arxiv.org/pdf/1907.10988) 表 2、
6 手法 = NEA2+ / RLSIS / RS-CMSA / SDE-Ga / HillVallEA18 / HillVallEA19）。**主表と混ぜないこと**（水準の定義が違う）:
最良は F11 1.000 / F12 1.000 / F13 1.000 / F14 0.923 / F15 0.750 / F16 0.723 / F17 0.750 / F18 0.667 / F19 0.593 / F20 0.482。

**残差の正体は「K のうち届かない 2 個」で、名指しされている。** 上記 2 本と HillVallEA19 報告が同じことを書く:
**CF4 系（F15/F17/F19/F20）の Weierstrass 2 峰はどの手法もどの次元でも取れない**、
**CF3 系（F18）は全手法が 0.667 = 4/6 で止まる**、F20 は Griewank 峰も取れない。
0.667 = 4/6、0.750 = 6/8 という値が複数手法で一致するのはこのため ＝ **PR の差は「被覆の広さ」ではなく
「特定の 2 個の難しい峰に到達できるか」で決まっている**。K が 6-8 しかないことと合わせると、
**本テーマが測ってきた被覆（着地先分布の偏り）とは律速が違う**。

**予算 10^9（正規の 1000 倍超）でも全問全解には届かない**と 1810.07085 の 5.5 節が報告している
＝ **F14-F20 の headroom は「予算不足」ではなく未解決**。案 (A) の価値はここにあり、同時にリスクもここにある。

**参考にしてはいけない 2 本**（取得はしたが headroom の根拠に使えない）:
- [RLEMMO, arXiv 2404.08242](https://arxiv.org/pdf/2404.08242) 表 2 は **PR@1e-4 だが maxFEs を全 20 問一律 50000** に切っている
  （正規予算の 1/4〜1/8）。F8 0.124 / F9 0.211 と、正規予算の公表値（0.87-0.99）から桁で外れる。
  **その50 の「1/10 予算の順位は正規予算に外挿できない」がそのまま当たる。**
  ただし**低予算帯の対照としては使える**（50000 評価での F9 = VNCDE 0.177 / EMO-MMO 0.309 / NBNC-PSO-ES 0.083 /
  PNF-PSO 0.073 / RLEMMO 0.211。本プロジェクトの 1/10 予算 40000 評価の N09 と同じ帯）。
- [arXiv 2511.17571](https://arxiv.org/pdf/2511.17571) 表 6/7 は **予算 1000 評価・pop 30**（正規の 1/400）で、
  さらに**関数番号が公式と違う**（同論文表 4 は f7 = Shubert 3D / f8 = Vincent 2D と公式の F7/F8 を入れ替え、
  F14-F20 の D の並びも公式と一致しない）。**F 番号で他論文と突き合わせてはいけない実例。**

#### NMMSO 自身の公表 PR 表（その134 で取得。キュー 2 の照合先）

出典は **NMMSO の原論文** [Fieldsend, *Running Up Those Hills: Multi-Modal Search with the
Niching Migratory Multi-Swarm Optimiser*, IEEE CEC 2014, pp. 2593-2600] の **表 IV**。
本文は [ORE Exeter の handle 10871/15247](https://ore.exeter.ac.uk/repository/handle/10871/15247) から
CI 経由で取得（`analysis/mmo2024/e134/refs/fieldsend2014_nmmso_cec.txt.gz`、タグ `archive/multisolution-2026-09-29` 内、43,216 字）。
**arXiv には無い**ので、その71 以来 5 サイクル分の取得が全部空振りしていた経路がここで開いた。
**条件**: CEC2013 公式予算・**50 run**・ε ∈ {1e-1 … 1e-5}・r は公式 rho。

**PR@1e-5（表 IV の最終行。NMMSO 列のみ転記）**:

| PR@1e-5 | F1-F5 | F6 | F7 | F8 | F9 | F10 | F11 | F12 | F13 | F14 | F15 | F16 | F17 | F18 | F19 | F20 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| NMMSO | 1.000 | **0.000** | 1.000 | 0.980 | 0.913 | 1.000 | 1.000 | 0.998 | 0.990 | 0.703 | 0.668 | 0.660 | 0.538 | 0.633 | 0.443 | 0.178 |

同表 V の全問題・全水準平均は **NMMSO 0.8271（中央値 0.9933）** で、CEC2013 競技 15 手法中の最高。

**本リポジトリの関数名との対応**（`core/benchmarks.py:627-687` の登録と公式番号は一致している）:
**N04=F4 / N05=F5 / N06=F6 / N07=F7 / N08=F8 / N09=F9 / N10=F10**、
**N18-CF3-10D=F18 / N19-CF4-10D=F19 / N20-CF4-20D=F20**。
＝ **キュー 2 の照合先は N18 0.633 / N19 0.443 / N20 0.178。**

**二次出典（照合の control として使う。主出典と混ぜない）**: [arXiv 2605.18351](https://arxiv.org/abs/2605.18351)
*Mapping the Fitness Landscape* 表 2 が、**CEC2013 F1-F20 の NMMSO 列**を別途載せている
（`analysis/mmo2024/e134/refs/nmmso_table_2605.18351.txt.gz`、タグ `archive/multisolution-2026-09-29` 内）。
**ただし採点が違う** —— こちらは**決定空間の閾値 1e-4**で、Fieldsend 表 IV の**目的空間の ε** とは別の量。
**同じ量として引き算してはいけない。** 高次元側は **F18 0.650 / F19 0.448 / F20 0.172** で、
**Fieldsend の同 ε=1e-4 行（F18 0.633 / F19 0.447 / F20 0.178）と ±0.02 内**。
**丸写しではない**（F6 0.660 対 0.997、F8 0.897 対 0.981、F9 0.978 対 0.917、F17 0.466 対 0.538 とずれる関数がある）。
**＝ キュー 2 が照合する 3 関数については、独立でない可能性を残したまま 2 本の出典が ±0.02 で揃っている。**

**F6 の 0.000 は手法の性質ではなく suite 側の性質**として読むこと ——
同論文は「**No algorithm found any solutions at the ϵ = 10−5 level on F6**」と書いており、
表 IV では **NMMSO / N-VMO / dADE の 3 手法とも F6 の 1e-4 で 0.997-0.984、1e-5 で揃って 0.000**。
1 水準で 3 手法同時に落ちる崖は採点側の分解能（Shubert 2D は f\* = 186.73）を疑うべき形で、
**この 1 点を「配線が違う」の証拠に使ってはいけない。**

---

## MC-ESO の各機構に対する先行研究

| MC-ESO の機構 | 先行 | 判定 |
|---|---|---|
| 系統共存（`niche_radius_ratio` で離れたエリートを保護）| fitness sharing / clearing の半径系（1987-1996）| 新規性なし。しかも**半径依存という既知の弱点側**の設計。分野は半径不要化（hill-valley, ring topology PSO）へ動いている |
| 逐次 niching（掘り切り → 記憶 → 斥力 → 次の basin）| Beasley+ 1993 の系譜。既知の欠点は半径依存と derating による偽の局所解生成 | 発想は既存。ただし MC-ESO は derating せず斥力再播種型なので、実体は下の斥力系に近い |
| 情報化リスタート（放棄 basin の重心を記憶し斥力で避ける）| **[de Nobel+ 2024, PPSN XVIII](https://arxiv.org/abs/2405.01226)** — CMA-ES に repelling 機構を付けて basin 再訪（Coupon Collector 問題）を防ぐ。RS-CMSA の taboo 点も同型 | **直接の先行例あり**。差別化を主張するなら機構でなく測定（どの予算帯でどれだけ再訪が減るか）で示すしかない |
| σ-exhaustion による「掘り切った」検知 | CMA-ES の停止条件（TolX/TolFun）、HillVallEA の restart 判定 | 相当物あり。f 値非依存・span 相対という実装上の性質は残る |
| 深精度ゲート（掘り切る前は多解探索を起動せず SR@1e-10 を死守）| **相当物を確認できず**。MMO 側が ε ≥ 1e-5 で打ち切るため、そもそもこの要求が立たない | 現時点で唯一の「空き」。ただし「誰も測っていない」は「価値がある」の証明ではない |
| 多チャネル（疫学メタファ）| CVOA / EOSA / CVO / COVO / H5N1 / COVIDOA | いずれも**niching 手法ではない**。多峰関数を「ベンチマークの一種」として使うだけで PR / CEC2013 での評価はしていない。メタファ路線は [Sörensen 2015](https://onlinelibrary.wiley.com/doi/abs/10.1111/itor.12001)、[Aranha+ 2022](https://link.springer.com/content/pdf/10.1007/s11721-021-00202-9.pdf)、Camacho-Villalón+ 2023 で強く批判されており、メタファの新しさを新規性として出すのは不可 |

---

## QD の欠点と、QD 以外の多様解定式化（2026-08-31 調査）

「多様解」と言うとき QD（MAP-Elites 系）が想起されがちだが、定式化は 5 種類あり QD はその 1 つでしかない。

| 定式化 | 何を求めるか | 多様性の定義 | 代表 |
|---|---|---|---|
| niching / MMO | f の等価な大域解を全部 | 探索空間の距離（rho）| NMMSO, RS-CMSA, HillVallEA, NCDE |
| **QD** | 行動空間の各セルで最良 | **人が設計した行動記述子 (BD)** | MAP-Elites, CMA-ME, CMA-MAE |
| **EDO**（進化的多様性最適化）| f ≥ 閾値を満たす解を k 個、互いに最も離して | 明示的な多様性指標 | Neumann / Bossek 系（理論解析あり）|
| k-diverse near-optimal | 近最適解の k 個集合 | Hamming 距離等 | MAXDIVERSEKSET, DiversiTree, MGA |
| 多峰多目的 (MMOP) | 同じ Pareto front に写る複数の Pareto set | 決定空間の距離 | MO_Ring_PSO_SCD 等 |

### QD の欠点（文献で確認できるもの）と本プロジェクトでの検証状況

| 欠点 | 検証状況 |
|---|---|
| **細胞内の精度が出ない**（セル内最良はその basin の最適解ではない）| **確認済**（2026-09-01）。素の MAP-Elites は niching スイートで PR@1e-4 = 0.00、SR@1e-10 = 0%、best_f ≈ 1e-2 |
| **サンプル効率が悪い**（QD 論文の予算は 10⁵〜10⁷ 評価）| **確認済（間接）**。5000 評価では上記のとおり成立しない |
| **BD 設計に全面依存**。事前知識が要り、変えれば結果も変わる | **未測定**（次に測る）。[Vector Quantized-Elites](https://arxiv.org/html/2504.08057v1) 2025 が無教師 BD で対処を試みている |
| BD 次元の呪い（グリッドが指数的、CVT で緩和するが実用 5〜10 次元）| 未測定 |
| ノイズ下でエリートが楽観バイアス（まぐれ評価が居座る）| 未測定（`--noise` は実装済み）|
| QD-score がアーカイブ解像度・境界に依存し論文間比較が難しい | 未測定 |
| 多様性が BD 空間の話で、パラメータ空間の多様性を保証しない | 未測定 |

### QD より筋が良い場面

- **EDO** — 「品質基準を満たす解を k 個、互いにできるだけ違う形で」。BD 設計が不要で多様性が明示的目的。**ゲームバランスの実務要求に最も近い**（勝率 48〜52% を満たす配置を複数）
- **niching** — 精度が出る、BD 不要。ただし等高の大域解を仮定
- **k-diverse near-optimal（厳密解法）** — 離散・組合せなら QD より確実
- **後処理の多様選択（DPP / 劣モジュラ）** — 探索は普通にやり、最後に k 個を多様に選ぶ。安上がりで、比較の下限ベースラインとして必ず置くべき
- **高価評価向けの BO 系** — 予算が数百〜数千評価ならこちらの土俵

**注記**: ゲーム分野では QD が事実上の標準なので、EDO 形で立てる場合でも QD は必ず比較相手に置く必要がある。

---

## 多峰の比較手法 — 候補と選定（2026-08-30）

低次元多峰を主軸にする以上、比較相手も多峰用に組み直す必要がある。現有は [baselines.md](baselines.md) の 9 手法で、そのうち多峰専用は NCDE だけ。候補を入手性と工数で並べたのが下表。

| 手法 | 系統 | 入手性 | 工数 | 採否 |
|---|---|---|---|---|
| NM-Restart（現有）| multistart 局所探索 | 実装済み | — | **採用**。低次元では強敵で、[Cano+ 2022](https://www.mdpi.com/2227-7390/10/9/1494) の路線そのもの。下限であって噛ませ犬ではない |
| IPOP / BIPOP-CMA-ES（現有）| restart ES | 実装済み | — | **採用**。peak-ratio 診断で MC-ESO より多解を拾った実績（Himmelblau BIPOP 0.78 vs 0.28）|
| NCDE（現有）| 近傍変異 + crowding DE | 実装済み | — | **採用**。並列 crowding の代表 |
| Crowding DE (Thomsen 2004) | crowding DE | NCDE の `m` を `n_pop` にするだけ | ほぼ 0 | **採用**。素の crowding と近傍変異版の差が出る |
| r3pso / ring-topology PSO ([Li 2010](https://ieeexplore.ieee.org/document/5352335/)) | lbest PSO | 論文のみ、式は単純 | 小（既存 PSO に近傍を足す）| **採用**。「niching パラメータ不要」路線の古典で、ほぼ全ての MMO 論文が比較に置く |
| NMMSO ([Fieldsend 2014](https://github.com/fieldsend/ieee_cec_2014_nmmso)) | 多スウォーム + 分裂/併合 | **[pynmmso](https://github.com/EPCCed/pynmmso) が pip で入る** | 小（pycma / mealpy と同じラッパ）| **採用**。競技上位級を再実装なしで 1 つ確保できる |
| 斥力付き restart CMA-ES ([de Nobel+ 2024](https://arxiv.org/abs/2405.01226)) | taboo 斥力 restart | modCMA ベース、コードは Zenodo | 中（既存 restart_cmaes に taboo を足す）| **採用**。MC-ESO の情報化リスタートの直接の先行例なので、これが無いと「de Nobel 2024 と何が違うのか」に測定で答えられない |
| HillVallEA ([Maree+ 2018](https://github.com/scmaree/HillVallEA)) | hill-valley クラスタリング + core search | C++（make）| 大（ビルド + subprocess 駆動、または簡易版の自作）| **保留**。GECCO'18/'19 優勝で PR 0.847。天井を示すには要るが、まず上の 6 つを揃えてから |
| RS-CMSA-ES / ESII (Ahrari+ 2017/2021) | taboo + CMSA 部分集団 | MATLAB（ResearchGate / COIN-Lab）| 大（MATLAB 依存 or 移植）| **見送り**。GECCO'17 優勝 PR 0.856 だが MATLAB 依存が重い。文献値の引用に留める |
| MOMMOP / LIPS / dADE / SDE / NEA2 / WGraD | 各種 niching | 論文のみ、保守されたコードなし | 各 中 | **見送り**。再実装のたびに実装差の疑義が付く。査読で「DE 系 SOTA が無い」と言われたら 1 つだけ足す |
| CVOA / EOSA / H5N1 等の疫学メタファ手法 | メタファ | 論文のみ | — | **見送り**。niching 手法ではなく PR での評価実績もない。同着想の対照は SaVOA 1 つで足りる |

**既定は 7 手法**: MC-ESO / NM-Restart / IPOP-CMA-ES / Repel-CMA-ES / NCDE / r3pso / NMMSO。1 行 = 答える問い 1 つで選び、系統は「多点 restart・restart ES・斥力 restart・crowding・ring PSO・多スウォーム」を覆う。

上表で採用としながら既定から外したものが 2 つ:

- **BIPOP-CMA-ES** — restart ES の枠が IPOP と二重になる。Repel-CMA-ES は IPOP に斥力を足したものなので、対照として要るのは IPOP。ただし peak-ratio 診断（2026-06）で BIPOP は MC-ESO より多解を拾った実績があるので、「niching 手法でなく強い restart で足りるのでは」という問いを立てるときは戻す。
- **Crowding-DE** — 競合手法ではなく NCDE の ablation（近傍変異の寄与）。機構分析のときだけ回す。

**より高次元の単一解 black-box 向け手法（CMA-ES 単体 / PSO / DE / L-SHADE / SaVOA）は多峰スイートでは回さない**。多解で負けるのは既知で、示しても情報が増えない。手法数を削って浮いた計算は、同じ関数を複数予算で回す方（空き地 1）に充てる: 7 手法 × 予算 3 点は 9 手法 × 予算 1 点とほぼ同コストで、言えることが増える。

### 実装するときの制約

- **報告集合を全手法で揃える**。多解指標は `OptimizeResult.final_solutions` だけを見る（[experiments.md](experiments.md#多解報告cec2013-ルール-niching-スイート)）。新規手法は「最終集団」か「各ニッチ/スウォームの代表」を報告する。NMMSO はスウォーム代表を出すのが自然で、これは本来の設計どおり。
- **評価回数を厳密に止める**。外部ライブラリは自前の予算管理を持つので、NM-Restart と同じくラッパ側で `max_evals` 到達時に打ち切る。
- **低予算では集団サイズが効く**。NCDE / r3pso の既定 `n_pop=30` は 2D・5000 評価だと 166 世代しか回らない。既定値のまま回した結果と、予算に合わせて縮めた結果の両方を出さないと、負けが手法のせいか設定のせいか分からない。

## 空き地の候補

いずれも「誰もやっていない」ではなく「測れば意味のある差が出そう」という基準で選んだ。

1. **低予算 × 多解** — CEC2013 は 2D で 5e4 評価。予算を 1 桁下げたときに上位 niching 手法の順位が保たれるかは、少なくとも競技の公開結果からは読めない。dynamic F1 が予算依存を測る指標として既にあるので、道具は揃っている。本プロジェクトの ECDF/`ecdf_auc` 実装（`core/runner.py`）がそのまま使える。
2. **深精度 × 多解のトレードオフの定量化** — 「全解を ε=1e-4 で拾う」と「1 解を 1e-10 まで掘り、残りを粗く拾う」は別の要求で、後者は文献の指標では測れない。MC-ESO の 2 レジーム設計（掘り切るまで base と同一挙動）はこの要求への答えになっており、既存 niching 手法が深精度を要求されたときどう壊れるかは測定として成立する。
3. **半径パラメータの除去** — `niche_radius_ratio` と `ir_repel_radius_ratio` は半径依存のまま。hill-valley 検定に置換すれば半径を 2 つ落とせるが、検定は線分上に追加評価を要するので低予算設定と正面から衝突する。**この衝突自体が 1 の測定対象**になる。

---

## 未読・未確認

- CEC2013 tech report 原本（PDF のテキスト抽出に失敗）。関数の式・f_goptima・rho・大域解数・MaxFEs は参照実装 `github.com/mikeagn/CEC2013` の MATLAB ソースから取って実装済みなので、残るのは本文の記述（問題の設計意図・推奨実験手順）のみ
- ~~GECCO 2024/2025 suite の仕様書と Python 実装~~ → **2026-09-08（その91）に取得済み**。実装は `external/mmo2024/python_code/`（CC BY-SA 4.0, Ali Ahrari）、仕様書と競技結果は `external/mmo2024/docs/`。**予算 `floor(50000×D)`・探索域 [−5,5]^D・D ∈ {2,5,10,20}・PIN 1..15・K は PID 1-8 が 20 / PID 9-16 が 10。公表 PR は 1e-5 単独ではなく 5 水準（1e-1..1e-5）の平均（MPR）で、Score は PR と static F1 の平均。** 数値と読み方は git タグ `archive/multisolution-2026-09-29` の `docs/acceptance_topology.md` その91 の節（要約は [archive/multisolution.md](archive/multisolution.md)）
- **GECCO'2024 競技の参加 3 手法の論文**（問題ごとの公表値がこれらにしか無い。競技の結果資料は D 別の平均しか載せない）: RR-CMA-ES = de Nobel+ 2024 *Avoiding redundant restarts in multimodal global optimization*、TRDE-LR = Wang+ 2024、N-DAM-CMA-ES = Karunarathne+ 2024（[arXiv 2407.00939](https://arxiv.org/pdf/2407.00939)）
- RS-CMSA-ESII 本文（taboo 距離の適応則）、HillVallEA の core search 選択則
- Robust Peak Ratio の定義
- （単一解テーマ）2026 年の CMA-ES 変種・ハイブリッド総説 `10.1007/s11831-026-10557-z`、Biedrzycki 2024 / 2026・de Nobel+ 2021・RL-DAS の本文（クラウド環境から読めない。status.md の判断 (3)）。下の「組み合わせ手法の整理」は輪講の配布資料の記述による

## 単一解テーマ: 多手法の併用と地形特徴による選択（2026-10-06 調査）

**多手法の併用（共有集団で複数の生成器）**: AMALGAM-SO（Vrugt, Robinson & Hyman, IEEE TEC 2009）と HMHH（Grobler, Engelbrecht, Kendall ら, CEC 2010 / Inf. Sci. 2015）が骨格を占有する（詳細は [research_loop.md](research_loop.md) の「占有されている領域」）。どちらも評価は CEC 2005 で、**BBOB での結果は見つからなかった**。COCO アーカイブの `AMALGAM_bosman` は別物（Bosman, Grahl, Thierens 2009 の AMaLGaM-IDEA、ガウス EDA）。
- BBOB アーカイブにある混成: MOS（LaTorre ら 2010、DE と IPOP-CMA-ES、参加率を成績で動的に配分。解けた関数 24 / 24 / 24 / 24 / 21 / 20（2 / 3 / 5 / 10 / 20 / 40D）。F3 / F4 は DE との混成で解けるが、評価回数は IPOP-CMA-ES 単体より多いことがあると自認）、HCMA（Loshchilov ら 2013、BIPOP-saACM-k + STEP + NEWUOA。著者は総合最良と述べる）、MEMPSODE、DE-PSO、EDA-PSO など。LSHADE-SPACMA / UMOEAs / HSES / EBOwithCMAR / IMODE は CEC 系のみで BBOB の結果は見当たらない。
- 推測（未確認）: CMA と DE / PSO の混成が BBOB 5〜20D で BIPOP / IPOP を明確に上回った報告は見つからない。上回ったと言えるのは、CMA に直線探索・局所法を足した HCMA 系。Kerschke & Trautmann 2019 の 12 手法ポートフォリオ（2 / 3 / 5 / 10D）では、単体最良は HCMA（96 問すべてで少なくとも 1 回到達）。

**地形特徴による手法の選択（MC-ESO のルーターとの距離）**
- 実行前に 1 手法を選ぶ: Kerschke & Trautmann 2019（ELA 特徴を約 50×D の追加サンプルで計算し、学習済みモデルで選ぶ）。
- 実行中に 1 回切り替える: Vermetten ら GECCO 2020（切り替えの潜在的利得）、Schröder ら 2022、Kostovska ら PPSN 2022（CMA-ES の軌跡から ELA と内部状態の特徴を計算し、学習済みモデルで手法全体を交代、1 回だけ）、Jankovic ら 2022、Vermetten ら 2023（複数時点）。
- 1 つの集団の中で演算子を選ぶ: Sallam ら, Inf. Sci. 2017（DE の 5 演算子を、地形の指標と成績履歴で数世代ごとに選ぶ）。
- この調査で見つからなかった組み合わせ: 集団共分散の条件数・軸整列・座標分離性に固定閾値をかけ、1 回だけ決め、共有集団の中で生成器の配分比を変える（学習も成績も使わない）。最も近いのは Kostovska ら 2022、Sallam ら 2017、MOS 2010。

### 比較手法の候補の洗い出し（2026-10-06 調査）

**最も近い先行手法: EA4eig**（Bujok, Kolenovsky, Janisch, CEC 2022 優勝）。単一の共有集団で CoBiDE・IDEbd・CMA-ES・jSO を併用し、世代ごとに成功カウンタのルーレットで手法を 1 つ選ぶ（下限 1/20 でリセット）。DE 系は枠ごとに貪欲に置換、CMA-ES は最悪個体と比べて置換。Biedrzycki（*Evolutionary Computation*, 採録版、[PDF](https://staff.elka.pw.edu.pl/~rbiedrzy/publ/Ea4EigSimplifying.pdf)）は成分を削った jSO＋IDEbd（CMA-ES を除く）の方が CEC2022 で良く、BBOB 10D / 40D でも検証、元の MATLAB にバグがあったと報告し C++ 簡略版を公開。**MC-ESO との差は配分の決め方（地形ルーター 対 成功率）にほぼ限られる。**

**「複数の生成法で実際に評価させて選ぶ」の先行: CoDE**（Wang, Cai & Zhang, IEEE TEVC 15(1), 2011）。個体ごとに 3 つの試行ベクトル生成戦略（rand/1/bin・rand/2/bin・current-to-rand/1）を、3 組の (F, CR) 候補から無作為に組んで同時に作り、実評価で最良の 1 本を親と競わせる。MC-ESO の「判別器を置かず実評価の選択に裁定させる」はこの構造と重なる。差は、CoDE が個体ごとに全戦略の子を作る（評価 3 倍）のに対し MC-ESO はチャネル配分で子の数を分ける点と、配分を地形ルーターが変える点。2026-10-09 に professor の指摘で追記（本文は未確認、書誌のみ）。
- 共有集団の CMA＋DE: LSHADE-SPACMA（CEC2017 3 位）、ELSHADE-SPACMA（CEC2018 3 位）。
- 3 手法以上の枠組み: AMALGAM-SO、HMHH、MOS（BBOB-2010 データあり）、UMOEA-II（CEC2016 2 位）、EBOwithCMAR（CEC2017 1 位）、HSES（CEC2018 1 位、段階的）、IMODE（CEC2020 1 位、mealpy に実装）、APGSK-IMODE（CEC2021 3 位）、ICMAES-ILS（CEC2013 1 位）。nevergrad の Portfolio / NGOpt（pip で入る）。
- 混成でない最新の DE: jSO（CEC2017 2 位）、L-SRTDE（CEC2024 1 位）。minionpy / pyade に実装。
- COCO アーカイブにある混成: DE-PSO、EDA-PSO、MA-LS-CHAIN（2009）、MOS（2010）、HCMA、BIPOP-aCMA-STEP、MEMPSODE、OQNLP（2013）、cocopf ポートフォリオ（2014）。EA4eig・LSHADE-SPACMA・IMODE・jSO は見当たらない。COCO の最細目標は 1e-8、15 インスタンス × 1 回なので、SR@1e-10 の主指標とは直接比べられない（補助比較のみ）。
- CEC の年別上位は [arXiv 2603.24140](https://arxiv.org/html/2603.24140v1) の表による（公式ランキングとは未照合）。

## 単一解テーマ: 組み合わせ手法の整理（輪講 2026-12-04 の文献を統合、2026-12-22）

出典は輪講の配布資料 `presentation/20261204/handout/main.tex` と、その文献 `references.bib`（91 件。2026-11-10〜12-03 に Crossref・arXiv・出版社のページで書誌を照合済み）。**以下の中身は配布資料の記述の要約で、このセッションで原典を読み直したものではない**（クラウド環境からは本文を読めない。status.md の判断 (3)）。「題名のみ」と書いたものは配布資料でも本文を引いていない。

**整理の軸（配布資料）**: 組み合わせを**配分**（どの部品・演算子に評価を何割配るか。実行前に固定するか、実行中の報酬から学ぶか）と**協調**（部品の間で何を渡すか）の 2 つで見る。Talbi 2002（*J. Heuristics* 8(5)）の分類は「high-level（部品をまるごと）／low-level（部品の 1 つの働きを置き換える）」×「relay（順に使う）／teamwork（同時に協力させる）」で、配布資料の読みは HSES ＝ high-level relay、PAP・EA4eig・RL-DAS ＝ high-level teamwork、LSHADE-SPACMA の共有集団・IMODE の演算子・固有ベクトル交叉 ＝ low-level teamwork。

**配分の決め方**（配布資料の Table 2・4。報酬 → 規則。RL-DAS 以外の規則はどれも probability matching で、確率は範囲で挟むかリセットして 0 にしない）

| 区分 | 手法 | 報酬 / 決め方 | 協調 |
|---|---|---|---|
| 固定 | PAP 2010（Peng+, TEVC） | 部品ごとに別の集団と予算で並走 | 一定世代ごとに良い点を交換 |
| 固定 | CoDE 2011（Wang+, TEVC） | 3 つの変異戦略で 1 点ずつ作り最良を親と競わせる | — |
| 固定 | HSES 2018（Zhang & Shi, CEC 優勝） | 変数ごとの探索 → CMA-ES → 変数ごとの探索を決まった順に | 各段階は前段の集団から始める |
| 学習 | SaDE 2009 | 直近 50 世代の成功率 | — |
| 学習 | AMALGAM-SO 2009 | 1 つの集団に混ぜて選択し、生き残った点の数 | — |
| 学習 | MOS 2010・IMODE 2020 | 改善量 | — |
| 学習 | LSHADE-SPACMA 2017 | 改善量の合計（FCP、0.2〜0.8） | CMA-ES が共有集団から学ぶ |
| 学習 | EBOwithCMAR 2017 | 部分集団の質と広がり（0.1〜0.9） | — |
| 学習 | EA4eig 2022 | 成功回数（1/20 を割ったらリセット） | DE 部品で確率 0.4 の固有ベクトル交叉（Guo & Yang 2015） |
| 学習 | mLSHADE-RL 2024（arXiv 2409.15994） | 相対改善量（0.1〜0.9）、DE の 3 変異 | — |
| 学習 | RDEx 2025（arXiv 2603.27089、CEC 2025 優勝） | 改善量、DE の 2 変異、平滑化なし | — |
| 間 | RL-DAS 2024（Guo+, IEEE TSMC） | JDE21・MadDE・NL-SHADE-RSP の切替方策を問題をまたいで深層強化学習で事前学習し、実行中の状態に当てる | 切替時に各 DE の記憶を保存・復元 |

- 報酬を確率に変える規則（適応的演算子選択）: Fialho+ 2010（総説的分析）、adaptive pursuit（Thierens 2005）、動的バンディット（Da Costa+ 2008）、極値ベースの報酬（Fialho+ 2008、題名のみ）。
- 実行の前・途中での手法選択: Rice 1976（問題設定）、Kerschke+ 2019（総説）・Kerschke & Trautmann 2019、ELA（Mersmann+ 2011）、pflacco（Prager & Trautmann 2024）、深層学習と ELA の比較（Prager+ 2022）、Deep-ELA（Seiler+ 2025）、実行中の切替（Vermetten+ 2020、Kostovska+ 2022）。後の 2 つは上の「地形特徴による手法の選択」と同じもの。
- 学習で設計する側（meta-BBO・LLM、題名のみ）: Ma+ 2026 の総説（TEVC 30(2)）、MetaBox 2023、DE-DDQN 2019、LDE 2021、GLEET 2024、FunSearch 2024、EoH 2024、ReEvo 2024、LLaMEA 2025、Code Evolution Graphs 2025、Zhang+ 2024。
- モジュール化した手法の枠組み（題名のみ）: modular CMA-ES（van Rijn+ 2016）、modular DE（Vermetten+ 2023）、**新しい部品の価値は調整済みの既存モジュールと組ませて測るべき、という立場の de Nobel+ 2021**（*Tuning as a Means of Assessing the Benefits of New Ideas in Interplay with Existing Algorithmic Modules*）。

**組み合わせの効果の測り方（MC-ESO の弱点に直接かかるもの）**
- **Biedrzycki 2026**（*Evol. Comput.* 34(2)。上の「比較手法の候補」で触れた採録版と同じ）: EA4eig には jSO を固有ベクトル交叉で使う経路で範囲外の点を評価する不具合があり、直して CEC2022 を計算し直すと NL-SHADE-LBC に次ぐ 2 位。構成 17 通りを比べると 4 部品すべての既定は **15 位**、IDEbd ＋ jSO の 2 部品が 1 位。IDEbd 自身の不具合は他の部品が評価を食っていたので隠れていて、直すと IDEbd 単独が最良。**部品を足せば良くなるとは限らず、部品が予算を分け合うと各部品の欠陥が見えなくなる。** 配布資料の BBOB 10D の自前測定では逆に 4 部品が 2 部品より有意に良い関数が 9 対 2（Mann-Whitney、残り 13 は差なし）で、問題集と版で結論が変わりうる。
- **Biedrzycki 2024**（*Swarm Evol. Comput.* 89）: **CEC2022 の順位は、順位付けの方法とパラメータ調整で入れ替わる。** `v6_sf5` の採用論拠で雑音の目安 0.15 を超えるのは CEC2022 のパネル順位だけなので、この留保がそのままかかる（status.md の判断 (1)）。
- 競技の優勝（配布資料の Table 7）: 組み合わせが 2017（EBOwithCMAR）・2018（HSES）・2020（IMODE）・2022（EA4eig、修正後は 2 位）・2025（RDEx）、単一の DE が 2014（L-SHADE）・2021（NL-SHADE-RSP）・2024（L-SRTDE）。**CMA-ES のような手法をまるごと組み合わせた手法は 2022 年より後は勝っておらず、残っているのは DE の演算子への配分。** 2024・2025 は CEC2017 の関数を 30D で使い U-score で順位付け。
- COCO の公開データ（BBOB 10D、各 15 回）: 誤差 1e-8 への評価回数で IPOP-CMA-ES（Ros 2010）が 18 関数、再スタート付き L-SHADE（Tanabe & Fukunaga 2015）が 5 関数（F03・F04・F20・F22・F23）で速く、F24 はどちらも届かない。IPOP-CMA-ES は大きな予算で F17・F18・F20 を 15 回すべて解く（F17 で 1 回最大 4.2 万評価）。
- 配布資料の結び: 「**部品を一つずつ外した比較と、同じ予算で調整した強い基準手法との比較が、組合せの効果を確かめる手段になる**」。MC-ESO にはこの 2 つが無い。前者は j68 (a10)/(a20) で測る（腕 `v6_noscan`・`v6_nowave`・`v6_core` と対照 `ctl_sepipop`・`IPOP-CMA-ES`）。後者は未着手（比較手法はすべて既定のパラメータ）。

**MC-ESO の位置（対話セッションの読み。原典の照合は判断 (3) が開くまで保留）**
- 配分は、成功率や改善量から学ぶのではなく、実行中の集団の特徴（共分散の条件数・軸整列・座標分離性）に固定の閾値をかけて 1 回決める（上の 2026-10-06 調査の記述）。配布資料の 2 分では「固定」の側にあり、なおかつ実行中の状態で決まる点で RL-DAS と同じ「間」に入る。ただし RL-DAS は方策を問題をまたいで学ぶのに対し、MC-ESO は学習しない。本体が停滞したときに走査（分離可能なら）や停滞の波へ移る部分は HSES 型の relay に近い。
- したがって主張の候補は依然として組み合わせ方（学習しない状態依存の配分と、停滞時に限った relay）だけで、部品の新しさではない。Biedrzycki 2026 の結果は、この主張を「組み合わせが部品の和より強い」ことを部品を外した測定で示さない限り成立しない、という方向に働く。
- 実装済みで比較できるもの（`quick_check.py`）: AMALGAM-SO・HSES・IMODE・L-SRTDE・NL-SHADE-RSP・ARRDE・EA4eig・EA4eig-Simpl（IDEbd）・CoBiDE・jSO。未実装: RDEx、mLSHADE-RL、RL-DAS、NL-SHADE-LBC、SaDE、CoDE、PAP。

## 再集合の掃引と加法性の検査の先行研究（2026-10-12 簡易調査）

候補 `v2_rsT2s` / `v2_hlC` の③（記憶した局所解との単一座標の交換、2 座標の効果が足し算になるかで経路の生死を決める）に近いもの。
- **Partition Crossover（PX）と連続版 ePX**（Tinós, Whitley, Chicano, Ochoa, GECCO 2021）: 目的関数が部分関数の和のとき、変数相互作用グラフ（VIG）を分解し、**局所解どうしを分離可能な変数の塊ごとに受け継がせて組み換える**（局所解の間を「トンネル」する）。連続版は CEC'17 の Rastrigin・Schwefel などで、局所探索で得た局所解を組み換えて評価。**局所解の座標を交換して良い組合せを作る」という発想はここが先行**。違いは、PX / ePX が gray-box（VIG を問題の構造から知っている、または推定している）前提であること。③は black-box で、交換元は MC-ESO がスピルオーバーで記憶した局所解。
- **Differential Grouping（DG）**（Omidvar, Li, Mei, Yao, IEEE TEVC 2014）と **DG2**（Omidvar ら, IEEE TEVC 2017）: 変数 x_i を動かしたときの f の変化が、x_j を動かした後で変わるか（Δ_i と Δ_{i,j} の差）で相互作用を検出し、大規模問題を分解する。**加法性で相互作用を見る検査そのものはここが先行**。違いは、DG は全変数対（O(n²) 評価）を最初に調べて分解に使うのに対し、③は改善した 2 座標の 1 対だけ（評価 1 回）を調べ、結果を分解ではなく「その経路を残すか止めるか」にだけ使うこと。
- **DE の交叉率**: 変数分離なら低 CR、非分離なら CR=0.9 が定説で、jDE / SHADE は CR を成功率から暗に適応させる。③は分離性を明示的に 1 回検査する点で違う（MC-ESO の CR 自己適応は 2026-10 に不採用）。
- **主張できる範囲**: 部品（局所解の座標の組換え ＝ PX 系、加法性による相互作用の検出 ＝ DG 系）はどちらも既存。新しいのは組み合わせ方に限られる（black-box で、スピルオーバーの記憶を交換元にし、失敗したスピルオーバーを引き金にし、最小の加法性検査で経路の生死だけを決める）。論文では ePX と DG / DG2 を必ず引き、査読で「DG の簡易版 ＋ PX の簡易版」と読まれる前提で書く。

## 年齢で宿主を引退させる規則（`recover_age`）の先行研究（2026-10-25 簡易調査）

v4 候補 `v4_k50fR_r50` に入っている `recover_age`（一定世代を経た宿主を集団から引退させる ＝ SIR の R）に近いもの。
- **ASGA（age-structured GA、Kubota & Fukuda 1997）**: 個体に lethal age を与え、その年齢に達した個体を集団から除く。ねらいは多様性の維持と選択圧の制御（ナップサック問題で評価）。**「年齢で個体を除いて多様性を保つ」という発想はここが先行。**
- **ALPS（Age-Layered Population Structure、Hornby, GECCO 2006）**: 集団を年齢層に分け、層ごとに上限年齢を置く。選択と置換は隣接する層に限り、最若年層へ一定間隔で新しいランダム個体を注入する。年齢の定義も独自で、子は「最も年長の親の年齢 ＋ 1」から始まる。ねらいは早期収束の回避。
- 実装レベルでも一般的: `evolib` の `replace_generational` は `max_age`（0 で無効）を取り、エリートを除いて上限を超えた個体を切り捨て前に落とす。
- **主張できる範囲**: 年齢ベースの除去そのものは占有されている。**`recover_age` を採用しても論文の新規性の主張は増えない**（測った無駄の修理・実装詳細として扱うのが正直）。MC-ESO 側の差は「除去の対象がスピルオーバーの宿主で、引退が感染の鎖の打ち切りとして働く」点だが、これは枠組みの言い換えに近い。
- 出典: ASGA <https://doi.org/10.1007/s005000050017> ／ ALPS <https://gpbib.pmacs.upenn.edu/gecco2006/docs/p815.pdf> ／ evolib <https://evolib.readthedocs.io/en/stable/api_operators_replacement.html>
