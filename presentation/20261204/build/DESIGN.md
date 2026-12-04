# Slide design rules for the 2026-12-04 deck

`build_deck.py` and `figs.py` implement these rules. Each rule names its source.

| Rule | Value in this deck | Source |
|---|---|---|
| Headline is a noun phrase without a verb (user, 2026-11-30; replaces the full-sentence claim), left-aligned, one line where possible, same position on every slide | Arial bold 30 pt, top-left | Alley, Assertion–Evidence Instruction Set; Naegle 2021 Rule 3; Harvard slide checklist #3 |
| Visual evidence under the headline instead of bullet lists; short phrases only | figure / diagram / at most 4 phrases, each at most 2 lines | AE Instruction Set 5.3; Kosslyn et al. 2012 (four chunks); Mayer redundancy principle |
| One idea per slide; nothing that is not discussed | 1 headline, at most about 6 elements | Naegle 2021 Rules 1, 4, 7 |
| Sans-serif type with a fixed size scale | 44 title / 36 part numbers / 30 headline / 22 body / 18 secondary / 14 footer, sources, references | AE Instruction Set (28 / 18–24 pt); Harvard #10–12; Kosslyn (at least 20 pt) |
| No italics or ALL CAPS; emphasis by bold | — | Naegle Rule 7; Kosslyn (discriminability) |
| No decoration that carries no meaning: no shadows, gradients, title rules, or edge bars | one flat tinted rounded box type, no border | Tufte, *The Cognitive Style of PowerPoint*; Rougier et al. 2014 Rule 8; Kosslyn (informative change) |
| Colour-blind-safe colours with fixed meaning | ES = #0072B2, DE = #D55E00, hybrids = gray; text #1A1A1A / #595959 | Okabe–Ito; Wong 2011 (*Nature Methods*); Harvard #15 |
| Contrast | text at least 4.5:1; vermillion (3.9:1) is used only bold or at 20 pt or more (large-text rule, 3:1) | WCAG 2.2 |
| Figures redrawn for slides, with direct labels instead of legends | figure text at least 18 pt at slide size | Rougier et al. 2014 Rule 3; Mayer spatial contiguity |
| Fixed vertical rhythm: evidence from 1.55", the slide's closing claim at 5.75" (22 pt, bold lead-in), sources and conditions only at 6.5" (14 pt, gray), footer at 7.0" | — | Kosslyn (relevance); repo `.claude/slide_design_notes.md` Part 4 §1 (now `.claude/skills/slide-design/principles.md`) |
| Sections marked by a repeated roadmap that highlights the current part | 4 parts, C1–C4 | AE Instruction Set Steps 2 and 4; Harvard #2 |
| Pace | about 1 slide per minute; 22 content slides for 25 minutes | Naegle Rule 2; Harvard #1 |

Main sources:

- Naegle, PLOS Comput Biol 2021: https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1009554
- Alley, Assertion–Evidence Instruction Set: https://www.assertion-evidence.com/
- Kosslyn et al., Front. Psychol. 2012: https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2012.00230/full
- Rougier et al., PLOS Comput Biol 2014: https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1003833
- Harvard slide checklist: https://hsph.harvard.edu/research/health-communication/resources/slide-checklist/
- WCAG 2.2: https://www.w3.org/TR/WCAG22/

Maths follows the 2026-07-14 deck. Equations are Computer-Modern mathtext images (`mathtext.fontset = "cm"`), with bold italic for vectors and matrices and italic for scalars. They are rendered at 28 pt and 220 dpi, cropped, and placed at native size, so every equation has the same type size. Maths inside figures also uses Computer Modern. Inline symbols in slide text are Arial with true superscript and subscript runs (not Unicode super/subscript glyphs).

Revised after a designer review (2026-11-10). The changes were:

- box heights now fit their content;
- a fixed takeaway position, with source lines kept for sources only;
- lineage colours are no longer used for warnings;
- superscripts and subscripts are real runs;
- one right-column x-position;
- the roadmap now has fixed rows.

Visual-first redesign (2026-11-10):

- every slide carries one figure, animation or native diagram, and text is limited to the headline and short labels;
- animations are GIFs made from real algorithm runs (`anim.py`): isotropic ES vs CMA-ES, CMA-ES with a small vs large population (15/100 vs 99/100 runs reach the optimum), and L-SHADE's population reduction. PowerPoint and Keynote play them; the PDF shows an informative intermediate frame (`build_deck.py --static`);
- all figures share one visual language (`style.py`): one landscape colour ramp, white contour lines, white-edged points, no axes on landscapes, direct labels;
- flow diagrams (SHADE loop, hybrids, two paths, decision timing, summary chain) are native PowerPoint shapes, so they stay editable.


Slide-by-slide review (2026-11-14):

- order: the fixed split now comes before the shared loop, and the section is called "Combine in one run" so that it covers both;
- a takeaway line at 5.75" on slides that left the lower half empty (fixed split, success rules, EA4eig analysis, winners, ELA, MetaBBO, roadmap);
- plainer words: "trials" and "children" became "new points", "strategies" became "operators", crossover rate is defined where it first appears, BBOB groups are named by what they look like ("narrow valleys", "many optima"), and operator names in the share plot are described ("DE toward the best");
- figures: the DE panel names the difference vector and moves "new point" off the optimum; the AOS figure says what each rule does instead of repeating "share of next trials"; the rotation slide shows small axis-aligned and rotated valleys; the L-SHADE animation is drawn near its slide size so its labels stay readable; the CMA-ES animation caption no longer overlaps the panels;
- headlines claim only what the slide shows (e.g. "Shares shift with the problem" instead of "follow what works"), and slides 13, 16 and 18 were relaid so nothing wraps or overlaps.

Figure pass (2026-11-14):

- landscapes use a darker four-step ramp (`style.LAND`), so valleys and contour lines stay visible on a projector; the L-SHADE animation dims its busy Rastrigin background with a white veil so the points stand out;
- the three text-only card slides (fixed split, success rules, summary) now carry one pictogram per card, drawn in `figs.py` (`card_icons`, `signal_icons`) in the deck's colours; the summary icons repeat the picture each signal had earlier (share plot, samples on a landscape, rule above optimizer, code);
- the ELA slide shows the samples on a landscape and one small landscape per property instead of text boxes (`ela_figs`);
- the rotation plot labels CMA-ES next to its line instead of with a long arrow.
- slide 2 replaces the box diagram (x → f ? → f(x)) with the function next to what an optimizer knows after 13 evaluations (`blackbox`); the budget bar below (`_budget`) colours the 13 used cells like the points they returned and marks the 7 left with "who gets them?", leading into the question of the talk.

Writing pass (2026-11-15), slides, notes and handout:

- no colon or semicolon lead-ins, no em dashes, no parenthetical asides in headlines, labels or figures; source lines are short sentences;
- speaker notes and the handout use short Japanese sentences with few commas, and section or figure references are written into the sentence instead of in brackets;
- headlines state what the slide shows rather than a general remark.

Restructure (2026-11-15), after feedback that the deck had more results than methods, looked dated, and jumped into CMA-ES and DE too early:

- Background now starts for beginners: three real uses (network tuning, the ST5 antenna, a walking robot), the black-box view, two kinds of hard landscape, and how an evolutionary algorithm improves a population, before ES, DE, CMA-ES and SHADE;
- the 2009 to 2018 methods share one slide (`s_early`), and the roadmap lists example methods with years up to 2025;
- new step-by-step method slides: one IMODE generation with numbers (`s_imode`), EA4eig's roulette (`s_ea4eig`), the train-then-select pipeline of an ELA selector (`s_select_before`, with its result), and concrete state, action and reward for learned rules with RL-DAS 2024 added;
- removed the rotation slide (its point is in the landscape slide) and the winners timeline (its point is in the EA4eig analysis takeaway); 25 content slides as before.
- Background ends with a purpose slide (`s_purpose`: goal, why it matters, Rice 1976), and the evolutionary algorithm, ES, DE, CMA-ES and SHADE slides form their own section, Building blocks; the header now sizes its seven columns by label length.

Alignment pass (2026-11-15):

- one top line for content (`BODY_T - 0.05"`) on every slide, so charts, diagrams, cards and text columns start level;
- figures are centred: icons are cropped to their drawing and centred in fixed boxes (`picture_fit`), and a figure beside text is centred in its column; text stays left-aligned; label and value columns inside cards (x, f(x), cost; name, year, what) start at fixed x positions;
- step boxes sit under their panels (slide 6), side text lines up with the box below it (slide 22), and the two halves of the learned-rule diagram have equal gaps.

Less text (2026-11-15): removed every takeaway line, the notes under figures and the case lines on slide 2; source lines are bare citations; list items are one short line; the three notes that are still needed (F and CR, q_k, the 1.49x upper bound) are speech bubbles (`callout`). The cut axis of the LLaMEA chart is now marked in the figure.

- vertical centring: `center.py` renders without centring, measures each slide's body between the headline and the source line (or page number), and writes `center_offsets.json`; `build_deck.py` shifts all shapes except the header, headline, page number and source line. Slides 4, 7 and 8 have larger figures.
- slide 3 is a plain contrast: "what is there" (landscape with the 13 points as rings) against "what we see" (the same points shaded by value, with "?" placed automatically in the emptiest space); the budget bar is gone.
- slide 3 now contrasts what each side can do: with a formula, gradient descent from a start point down to the optimum; as a black box, the same start gives one value and four dashed directions marked "?".
- slide 3 refined: the left panel zooms onto the descent and shows four gradient steps labelled -grad f; the right panel is a literal dark box centred on the one point, with its value and four "?" directions in white.
- slide 3 black box: the arrows and "?" are replaced by seven evaluated points with their f values (the start shown as f = 10.8, as on the left).
- maths font for numbers and formulas (2026-11-16): figure numbers, tick labels and f values use `style.M()`; slide-level symbols (x, f(x), F, CR, q_k, 1.49x) are rendered by `math()` as Computer Modern images.
- slide 4 rebuilt (2026-11-16): "Problems are hard in different ways but look alike". Two pairs of landscape -> black box (many local minima, narrow tilted valley), sampled at the same 7 points (`hidden_kinds`); the valley is scaled so its values fall in a similar range. The mixed-landscape panel is gone.
- slide 4 final (2026-11-16): option A, "Even following the slope fails in two ways". Real slope-following runs (`slope_fails`): on many local minima it stops in the dip next to the optimum; in the narrow tilted valley it zigzags and stalls short of it. Option B (two landscapes with callouts) was removed.
- slide 4 now uses a black-box method (2026-11-16): "Trying nearby points gets stuck or crawls". Real runs of a (1+1) hill climber (`slope_fails`): trapped in the dip next to the optimum, and crawling in the narrow valley; rejected tries are faint white dots.
- slide 4 figure (2026-11-16): back to the smooth path that stops in the neighbouring dip and the clean zigzag in the valley, each with one end arrowhead, as the user preferred. The paths are drawn with a slope-following rule and stand for the behaviour of a local search; the headline and notes speak of trying nearby points.

Direction decided (2026-11-17): the talk narrows to combining algorithms within one run. Each method gets several slides (flowchart, update equations, a real run). Feature-based selection, learned rules and LLM-generated algorithms are left out except for at most a line on the outlook slide.
- restructure built (2026-11-17): Building blocks has DE (flow, three formulas on de_step, a real run), SHADE (memory update, shade_memory), L-SHADE (size formula), CMA-ES (flow, update formulas on cma_steps, the existing run); Combine in one run adds a rule-formula slide and three LSHADE-SPACMA slides (flow, FCP update, our simplified re-implementation in spacma.py); the ELA, selector, switching, MetaBBO, LLM, IMODE-step, share-curve, roadmap and signal-comparison slides are out.
- quality pass (2026-11-17): p9 runs DE on the many-minima landscape of p4 (still frame at generation 36); p8 labels moved off the optimum; p11 panel titled like p4; p13 view centred on the distribution; p19 fractions displayed; p21 has a worked example (3 and 1 give 0.55); p23 table cell shortened.
- follow-up (2026-11-17): step pictures above the DE and CMA-ES flowcharts (`flow_icons`); SHADE slide shows the F and CR sampling and memory updates; spacma.py now has a CMA-ES-style mean and rank-mu covariance learned from the shared population (step size by a 1/5 rule), and slide 22 says so.
- slides 6-7 enriched (2026-11-20): slide 6 shows one generation of a plain EA in three labelled panels (current points, new points near good ones, keep the best) with a repeat strip g = 0, 4, 12 (`ea_cycle`); slide 7 draws DE as data flow from a row of population slots, with F, CR and the selection test written at the step they act (`de_flow`).
- DE split into four slides (2026-11-20): flow (words only), mutation (spread vs gathered, de_mutation), crossover (coordinate cells, r_j vs CR, 2-D corners, de_crossover), selection (better vs worse with f values, de_selection); each figure is drawn at slide size with its formula inside. The three-panel formula slide is removed. style.M keeps the \, space.
- CMA-ES split into flow, sampling (cma_sample), mean (cma_mean), covariance (cma_cov), step size (cma_sigma) and the run; SHADE split into drawing F and CR from the memory (shade_draw) and the memory update (2026-11-20). The three-panel CMA-ES formula slide is removed.
- slide 15 redrawn (2026-11-20): the distribution (m, sigma, C) as the state at the top, and one real generation in four landscape panels (sample, evaluate with darker = better, keep best mu, update) feeding back into it (`cma_flow`).
- restructure (2026-11-20): six sections Background / DE / CMA-ES / Combining / Do parts help? / Summary. The EA slide moved into Background, an agenda slide follows the aim, "Neither algorithm wins" opens Combining, the winners table comes before the LSHADE-SPACMA deep dive, and a summary slide precedes open problems. 35 slides.
- rich pass (2026-11-20): the combining loop (23) and LSHADE-SPACMA flow (28) use one template (`split_flow`): shares as the state on top, one real generation in four panels (hand out, make, keep, credit bars); L-SHADE (15) shows the population at N = 80, 43, 11 linked to the linear size line (`lpsr_strip`); open problems (34) have icons (icon_fair added).
- late-slide pass (2026-11-21): 24 early methods as icon-on-top cards under row headings; 25 AOS figure shows input -> output with an arrow and a bonus label; 26 sums written inline (Sigma_j) so fractions stay readable; 27 parts as colour chips (DE orange, CMA-ES blue) and IMODE rule in dark with an inline q_k note; 32 findings as four numbered cards beside a captioned chart.
- slide 4 headline "Searching nearby gets trapped in dips or stalls"; slide 5 is one generation as a loop of three steps with a "repeat" arrow, and the result in one larger panel that overlays g = 0, 4, 12 from light to dark orange (2026-11-21).
- slide 5 (2026-11-21): the three steps and the repeat arrow sit inside one tinted box labelled "one generation"; to its right an "over generations" column shows g = 0, 4, 12 top to bottom with down arrows.
- 2026-11-24: no header on the title slide; a Contents page (s_toc) follows it; landscapes lightened (LAND #6C89A5 to #F3F6F9); tinted boxes are #F5F7F9 with a 1 pt #DDE3E9 edge on slides and in figures. 36 slides.
- slide 3 (2026-11-24): table with shared row headings (variables, objective, one evaluation) under three icon-and-name columns, thin rules between rows; no per-card x / f(x) / cost labels.
- numbered citations (2026-11-24): one REFS list numbered by first use; small superscript [n] after the headline or the name it supports; footer "[n] Author, venue, year." (two columns, one per line when long); References slide in the same format. center.py centres above the footer.
- 2026-11-24: references in one column (footers wrap in one column; References split into 1/2 and 2/2, 12 per slide, same top line); item names capitalised (Variables, Objective, One evaluation, table headers, rule names); robot column renamed "Make a robot walk". 37 slides.
- footers list one reference per line (2026-11-24); the early methods are split into two slides (fixed split, follow success) so their references fit; winners table rows tightened. 38 slides.
- plain-terms pass (2026-11-24): figure titles and labels capitalised; idiosyncratic wording replaced across slides, figures and notes (narrow tilted valley -> Elongated in a diagonal direction, dips -> local minima, shares -> probabilities, credit -> reward, parts -> components, centre/size/shape -> mean/step size/covariance); section renamed "Do components help?". style.M fix for - plain-terms pass (2026-11-24): figure titles and labels capitalised; idiosyncratic wording replaced across slides, figures and notes (narrow tilted valley -> Elongated in a diagonal direction, dips -> local minima, shares -> probabilities, credit -> reward, parts -> components, centre/size/shape -> mean/step size/covariance); section renamed "Do components help?"; style.M percent-sign fix.
- slide 6 (2026-11-24): generations g = 0, 1, 4, 12 across the top as the main element; the first arrow is orange and zooms (dashed lines through the gap) into a smaller "One generation" box below with the three steps.
- slide 7 rebuilt (2026-11-24): "The faster algorithm changes with the problem". COCO data on two functions of the slide 4 types (f3 many local minima: L-SHADE 338x faster; f10 elongated: IPOP-CMA-ES 6x faster) beside a Goal / Why it matters column (`best_depends`); replaces the abstract select-and-combine flow.
- 2026-11-25: CMA-ES chapter now comes before DE (nav, contents, agenda, notes, handout); slide 7 reads Problem -> Approach: COCO evidence on the left, a large arrow, and "Choose or combine automatically" with a share-over-time picture on the right.
- slide 7 design (2026-11-25): body drawn as one figure (`p7_body`): two landscapes with two-line titles and a colour key for the two needs, an orange arrow, and bars of evaluations per rule (Start, Middle, End) on the elongated landscape; Problem and Approach headers above.
- method intro slides (2026-11-25): CMA-ES, DE, SHADE, L-SHADE, LSHADE-SPACMA and EA4eig open with "Name [Author, year]" as the headline (`method_intro`): three short bullets in a row with hanging indents, the figure full width below.
- 2026-11-26: method intro headlines use author-year in parentheses (Hansen & Ostermeier, 2001); bullets removed; CMA-ES intro figure shows the distribution with m, sigma and C labelled on a large panel and one generation as a 2 x 2 loop.
- CMA-ES slides 9-13 share one template (`cma_page`): the distribution on the same valley on the left (labelled for the stage), the generation loop on the right with the current step outlined and the rest faded, and the formula below the loop. cma_sample/mean/cov/sigma/flow figures are no longer used.
- CMA-ES pages revised (2026-11-26): left is the same list of five steps of one generation with a loop-back arrow, the current step highlighted and pointing to the large zoomed view on the right; the formula sits under the view. The zoomed view is not wired into the loop.
- CMA-ES slides 9-13 (2026-11-26): one row of five step pictures (`cma_strip`) with a loop-back arrow; slide 9 shows them equal with a key (m mean, sigma step size, C covariance), slides 10-13 enlarge the step being explained with labels and its formula and shrink and fade the rest.

## 2026-11-26 CMA-ES の帯の調整と DE を同じ型に
- cma_strip: 帯を左右中央に寄せ、パネル間の短い矢印を ▶ に、式は枠のすぐ下に上揃えで置く（Σ の上限が枠に触れないように）。最初のページは高さを詰めてパネルを大きく。
- de_strip(stage) を追加（intro / mut / cx / sel）。変異・交叉・選択を横一列に並べ、最初のページは同じ大きさ＋ x_i・v・u の凡例、各手順のページはその手順を拡大して朱色の枠・ラベル・式、他は縮小して薄く。戻り線は「For every point, every generation」。
- スライド 15〜18 をこの帯に差し替え（旧 de_flow / de_mutation / de_crossover / de_selection は未使用で残置）。ノートを図に合わせて書き直し（選択の例は 8.2 と 8.5）。

## 2026-11-26 手順の帯を横にスライドする形に
- cma_strip / de_strip をスライド全幅（13.333 in）のキャンバスにし、拡大した手順をスライド中央に置く（`_carousel`）。他の手順は順序を保って左右に並べ、端で見切れる。保存は `Bbox([[0,0],[FW,FH]])` で固定（style の savefig.bbox=tight だと見切れが広がる）。
- 戻り線は `_loop_back`: 一本の折れ線と先端の ▼。ラベルは線の上、見えている部分の中央。
- 9〜13 枚目の見出しは「CMA-ES (Hansen & Ostermeier, 2001)」、15〜18 枚目は「Differential evolution (DE) (Storn & Price, 1997)」に固定（`method_strip`）。手順の説明は拡大した手順の題の下に 1 行（灰色 18 pt）。交叉のパネル内の説明文は削除。
- 帯の画像は "chrome" にして中央揃えのずらしから外し、本文領域の中で自身の高さから上下中央に置く（ページ間で帯が上下に動かない）。
- 拡大パネル: CMA-ES 2.8 in・縮小 1.75 in・間隔 0.42、DE 3.05 in・縮小 2.3 in・間隔 0.55。

## 2026-11-27 手順を輪の上に（9〜13・15〜18 枚目）
- `cma_wheel(stage)` / `de_wheel(stage)`（figs.py）。キャンバスは全幅 13.333 × 4.7 in。手順は輪の上、手順の間は輪の上の ▲（時計回り）、輪の中に繰り返しの単位。
- 最初のページ: 全部同じ大きさ（CMA-ES は横長の楕円の輪、1 が上）。右に分布（CMA-ES）または集団（DE）の図と記号の意味。
- 各手順のページ: 輪を回して説明中の手順を右（0°）に出し、2.9 in（DE 3.0 in）に拡大して枠。右に `_side`（1 行の説明・式・記号の列、記号の列幅は測って決める）と `_cma_extra` / `_de_extra`。
- CMA-ES の実走は pycma（2 変数、λ = 12、seed 3、cond 30 の谷）。C は世代 0・6・20 を分布に合わせて拡大（陰影は √f で均一に）、σ は 45 世代の推移。
- `_check_margin` が左右の余白（0.65 in）を越える文字を描画時に報告する。

## 2026-11-27 CMA-ES と DE の図の点検
- `_arrow` は矢印の長さに合わせて頭を小さくし、短すぎるものは線だけにする（全図に効く）。
- 輪の三角形は `_wheel_marks` でパネルと題を避けて輪の上をずれる。
- 平均の更新の拡大図: 古い m（灰の十字）と新しい m（白丸）、良い点から新しい m への線（太さ = 重み）。
- DE の例: x_r1 = (−1.6, −2.7)、x_r2 = (3.0, 1.3)、x_r3 = (1.7, −0.9)、F = 0.8 で v、f(x_i) = 8.5、f(u) = 4.0。
- 19 枚目は `de_run_strip`（世代 0・3・10・30、anim.de_run と同じ実走）。

## 2026-11-27 DE の改良（20〜24 枚目）
- `algos.py`: 図のための小さな実装（DE/rand/1/bin、SHADE、L-SHADE の集団縮小）。プロジェクトの最適化器ではない。
- 20 `de_tuning`: 10 変数、50 点、2 万評価、5 回の中央値。地形は背景と同じ 2 種類（ラストリギン、回転した楕円体 cond 1e4）。値は figs/data/de_tuning.json。
- 21 `shade_wheel`: DE と同じ輪に「1 Draw F, CR」「5 Update memory」を足し、変わった 1・2・5 を朱の枠（`_wheel_panels(marked=...)`）。
- 22 `shade_memory_run`: SHADE 100 点、10 変数、10 万評価を 5 回。誤差 1e-8 で線を止める。点線は 20 枚目の最良の CR。
- 24 `lshade_effect`: 回転ラストリギン 10 変数、10 万評価、固定 20・固定 180・180→4 を 7 回の中央値。

## 2026-11-27 CMA-ES と DE の表（25 枚目）
- `cma_de_table`: 列は CMA-ES（青）と DE（朱）、行見出しは左に一度。Strong on の行は背景と同じ地形の小図（回転した谷、ラストリギン）。Faster on BBOB は f1〜f24 の四角を速い方の色で塗る（coco_ert10d.json、IPOP-CMA-ES 2010 と RL-SHADE 2015）。

## 2026-11-27 組み合わせの章を考え方で分類（26〜31 枚目）
- 27 `s_map`（ネイティブ図形）: 帯 Fixed（灰、TINT）と Learned（朱、TINT_DE）、行が考え方、横軸が発表年（2008.6〜2022.8）、丸の塗りは CEC 優勝。引用はこのスライドで初出の 10 件。
- 28 `fixed_shares`: 新しい点の割合の推移（模式図、論文の値ではない）。演算子の色は共通のループと同じ DE 1 / DE 2 / ES。
- 29 `reward_kinds`: 同じ 1 世代の試行を成功率・生き残り・改善量で数えた棒（一番の演算子が変わる）。下に各測り方の手法名。
- 30 `rule_kinds`: 報酬と 3 つの規則の出力の棒、その下に規則ごとの行（名前・式・一言）。旧 aos_rules と式のスライドを統合。

## 2026-11-27 組み合わせの章を考え方で分類（26〜31 枚目）
- 27 `s_map`（ネイティブ図形）: 帯 Fixed（灰、TINT）と Learned（朱、TINT_DE）、行が考え方、横軸が発表年、丸の塗りは CEC 優勝。引用はこのスライドで初出の 10 件。
- 28 `fixed_shares`: 新しい点の割合の推移（模式図、論文の値ではない）。演算子の色は共通のループと同じ DE 1 / DE 2 / ES。
- 29 `reward_kinds`: 同じ 1 世代の試行を成功率・生き残り・改善量で数えた棒。下に各測り方の手法名。
- 30 `rule_kinds`: 報酬と 3 つの規則の出力の棒、その下に規則ごとの行（名前・式・一言）。

## 2026-11-27 Summary を背景と対応（37 枚目）
- 2 列（Asked in the background / Found in this survey）× 3 行（Problem / Approach / Do components help?）。左は 7 枚目と同じ図の小版（`summary_thumbs` の sum_problem・sum_approach）、右は答えの小図（sum_found1 は同じ地形に DE の点と CMA-ES の楕円、sum_found2 は 34 枚目と同じ再実装の FCP の推移）。

## 2026-11-27 実走の様子を追加
- 14 `cma_vs_iso_strip`: anim.cma_vs_iso と同じ 2 つの実走（seed 5、λ = 10）を世代 0・4・9・18 で 2 段に。GIF の代わりに使う（PDF でも動きが分かる）。
- 28 HSES は 変数ごと → CMA-ES → 変数ごと の 3 段階（原論文の順）。目次と 8 枚目の Combining の説明を「固定か学習か」に合わせた。

## 2026-11-27 輪の矢印と説明のカード
- `_cycle(geom)`: パネルを楕円の上に置き、楕円のうちパネル・題・中央のラベルの外にある区間だけを曲がった矢印（FancyArrowPatch の path）で描く。0.35 in 未満は三角形。GEOM_CMA_INTRO / GEOM_CMA_STEP / GEOM_DE_INTRO / GEOM_DE_STEP は隙間の長さがそろうよう測って決めた（`ARCS` に長さが残る）。
- 説明は `_card`（x 7.2〜12.68、PANEL の角丸、見出し 19 pt 太字・手法の色）、`_formula_box`（y 3.33〜4.19 の白枠）、`_sym_rows`（記号 x+0.32、意味 x+1.82、行 0.31 in、最大 3 行）、区切り線 y 2.27、小見出し、例の図の領域 y 0.16〜1.82。最初のページは式の下に図と記号、SHADE は式の代わりに記憶の表と番号つきの 3 項目。

## 2026-11-27 脚注を小さく下に、カードの見出しの帯
- `source()`: 11 pt（T_FOOT）、行 0.18 in、下端 7.27 in（ページ番号と同じ高さ）、幅は CW − 1.0 in。5 件以上は 2 列。中央揃えの下限はこの上端から決まるので、本文の領域が広がった。
- 手順の図のキャンバスを 4.7 → 5.0 in に。カードは見出しの帯（TINTS、手法の色の細線）、式の枠 y 3.5〜4.3、記号の表（行 0.31 in、行間の細線）、区切り線 y 2.4、手法の色の小さな印つきの小見出し、例の図 y 0.16〜1.86。

## 2026-11-27 カードを減らす、LSHADE-SPACMA と EA4eig を同じ型に
- `_card_step` は記号 2 行まで（assert）。行間の線と小見出しの色の印は外した。例の図の領域は y 0.16〜2.14 に広がった。交叉の式から j_rand を外し、ノートに残した。
- 組み合わせた手法は HYB（#4A4A4A、帯 #ECEFF2）。
- 32〜34 `spacma_wheel(intro / gen / fcp)`: 5 手順（Assign, Generate, Keep better, Update FCP, Shrink）。図は 1 世代の模式（_spacma_setup、FCP = 0.6）。35 は再実装の FCP 推移のまま。
- 36〜38 `ea4_wheel(intro / count / reset)`: 4 手順の輪（GEOM_4_INTRO / GEOM_4_STEP）。成功回数の例（9 → 13）、戻しの規則は作り話の成功率でのシミュレーション（`_ea4_sim`、60 世代）でノートにそう書いた。

## 2026-11-27 組み合わせた手法は輪を使わない
- 32 `spacma_page(intro)`: 左に 1 世代の集団（担当で色分け、CMA-ES の分布を点線）、右にカード（FCP と m, C、例は L-SHADE の試行と CMA-ES の標本）。
- 33 `spacma_page(fcp)`: 左に改善した新しい点（色 = 手法、大きさ = 改善量）と合計の棒 Δ1 = 3、Δ2 = 1、右に更新式と前後の FCP。
- 35 `ea4_page(intro)`: 左にルーレット（確率の値と名前）、右にカード（成功回数、IDEbd が 4 回成功した例）。
- 36 `ea4_page(reset)`: 左に作り話の成功率での規則の模擬（60 世代、▼ が戻し）、右にカード（前後の確率の棒）。
- spacma_wheel / ea4_wheel と GEOM_4_* は削除。

## 2026-11-28 図の点検（分かりやすさとすっきり感）
- `style.landscape`: 等高線のうち差し渡しが図の幅の 9% 未満の閉じた輪を描かない（白抜きの点 v や開始点と紛れていた）。地形を使う全図を作り直した。
- 縮小した手順の薄め 0.5 → 0.38。11 枚目 Old m を上へ。12 枚目の拡大図の余白を広げた（3.2σ）。14 枚目の点と線を太く。18 枚目 f(x_i) を点から離した。21 枚目 5 Update memory を記憶の席の棒（1 つを書き込み）に。24 枚目の点の数は線形のまま目盛り 20・180。28 枚目 HSES の 3 段を同じ幅の考え方で「Each variable」を両方に。36 枚目 jSO の色を濃い茶（#6E3510）にし帯の境に白線。37 枚目の棒グラフを大きく。

## 2026-11-28 全テキストボックスと図の文字の点検
- 点検スクリプト `check_slides.py`（pptx の全テキストボックスと画像）と `check_figs.py`（図の保存直前に文字の切れ・枠またぎ・重なりを報告）を追加。
- 修正: 7 枚目の凡例を各図の真下に、11〜13・17 枚目の式の枠を広げて式が枠に収まるまで自動で縮める（Σ の上下）、26 枚目「New probabilities」を枠内へ、25 枚目の注記を表の左端に、28 枚目の軸ラベルと 23 枚目の N を画面内に、29 枚目の文献番号を手法ごとの行に、33 枚目の棒を地形の下端にそろえる、37 枚目の棒グラフを左余白と箱の上端に、38 枚目の小図を列の左端にそろえる、39 枚目の見出しを 2 行の枠に入れ本文の上端をそろえる、21 枚目の記憶の表の枠。文献番号は [17, 19, 18] のような順を常に昇順に。

## 2026-11-28 配置のバランスの点検
- `check_balance.py` を追加。カードの内側の余白を PAD = 0.3 in に統一（見出し・式の枠・記号・区切り線・小見出し・例の図）。最初のページの図は式の枠の下 0.25 in から。
- 6 枚目: 1 世代の枠の中の余白を上下左右そろえ、3 つの図を等間隔に、矢印を図から離す。図の高さを 5.55 in に。
- 13 枚目: σ のグラフをカードの余白の内側へ。16 枚目: 輪の中のラベルを左右の図から等距離に。18 枚目: 例の題を「u is better / u is worse」に短く。
- 27 枚目: 帯の上下に 0.12 in の余白。31 枚目: 列幅を見直し、チップを文字幅 + 左右同じ余白で、結果の列を 16 pt、行を高く。IMODE の注記を短く。
- 33 枚目: 0.2 と 0.8 の目盛りを棒の下に、注記を「Limits」に。35 枚目: 例の棒の枠を外しカードの上に直接。36 枚目: 凡例の間隔を文字幅で決める。39 枚目: カードの高さを中身に合わせる。

## 2026-11-28 グループ単位の整列
- `check_groups.py` を追加（描画を膨張させてグループを検出し、枠と左右の余白線・中心線を重ねた画像を出す）。
- 7 枚目: Approach の棒グラフを見出しの左端（figs.APPROACH_X = 7.4）から右の余白まで広げ、Problem 側と下のラベルの高さをそろえた。
- 8 枚目: カードの題を下端そろえ。15 枚目: 輪の上端をカードの上端に。29 枚目: 「Trials of one generation」を棒グラフの題の高さに、凡例を目盛りの高さに。
- 31 枚目: IMODE の式を表の列（Algorithm と Result）にそろえる。32・33・35・36 枚目: 左の図の題の上端と図の下端をカードの上下にそろえる。37 枚目: 棒グラフの題と最後の棒を右の箱の上端・下端にそろえる。

## 2026-11-28 説明カードを簡素に
- `_card`: 淡い塗りの角丸の箱のみ（枠線・見出しの帯・帯の線を削除）。見出しは上から 0.36 in の位置に手法の色の太字。
- `_formula_box`: 枠線のない白い帯（y 3.36〜4.22）。`_card_step` の区切り線を削除。SHADE の記憶の表の枠線も削除。

## 2026-11-28 章ごとの Contents
- `sec(name)` が章の始まりで `s_toc(current)` を差し込む（表紙の直後の Contents も Background を明るくしたもの）。明るい行は TINT の帯・章の色・黒の説明、他は FAINT。デッキは 46 枚。
- ノートの「n 枚目」をすべて名前での参照に置き換えた。

## 2026-11-28 スライドと配布資料の改善点 30 個ずつ
- Contents の全要素を chrome にして、章ごとの Contents で一覧が上下に動かないようにした。
- 色の意味を守る: CMA-ES の σ の図の進化経路を朱から黒に。組合せの地図の Learned を朱の帯から中立の `TINT_DARK` に。
- 地形の上の実走（DE の 4 世代、L-SHADE の 3 時点）にかけていた白い半透明の覆いを外した。
- 地形の並びは全スライドで Many local minima が左、Elongated が右（`spacma_fcp` も入れ替え、配布資料の Fig. 8 も）。縦軸の語は Share of new points に統一。
- 規則のスライドの報酬は前のスライドの成功率 (0.50, 0.30, 0.25) を使う。UCB の Picked は棒の上。
- 競技会の表: Parts → Components、配分の列を「単位, 何で」の形に、IMODE の q_k の説明は Arial、脚注に [23] を足して番号順。
- L-SRTDE（Stanovov & Semenkin, 2024）を REFS に追加し、EA4eig 分析のスライドで引用。
- Summary の 3 行目に `sum_found3`（2 部品と 4 部品の得点の棒）、Open problems の報酬の課題に `sig_reward`。
- 配布資料: 記号表、σ の更新式、交叉の j_rand、SHADE の記憶の席と current-to-pbest、F と CR の実測（Fig. 4）、SHADE の記憶の実走（Fig. 5）、成功の測り方の図（Fig. 7）、L-SHADE の実測値、章 3 をスライドと同じ固定／学習の分類に。出典のない MOS の順位の記述を削除。

## 2026-11-28 スライドと配布資料の改善点 30 個ずつ（2 回目）
- 見出しのコロンの前置きをやめた（Fixed / Learned の 3 枚）。split を allocation に統一（目次・8 枚目・地図・Fixed）。競技会の表の見出しを誇張しない形に（4 位の手法を含むので winners と言わない）。
- 競技会の表: Result を手法名の下の 2 行目に移し、Lower bound の列（0.2 / 0.1 / 0.1 / 1/20 then reset）を足して、孤立していた IMODE の式の行を外した。
- 新しいスライド `s_winners`（CEC の優勝手法 2014〜2024、一つの DE と組み合わせた手法を色で）。EA4eig 分析のスライドのカードは 3 枚に。REFS に stanovov2021・biedrzycki2024。参考文献は 1 枚 13 件で 2 枚。
- `biedrzycki_bars`: 17 通りの中の順位を棒の名前の下に。Open problems の各カードに文献番号。
- `agenda_icons`: 8 枚目のアイコンを同じ淡い枠に（agenda_comb・agenda_parts）。「部品は効くか」の絵を CoDE のアイコン（icon_code）から点の数つきの棒（agenda_parts / 枠なしの icon_parts）に替え、Summary と Open problems も同じ絵に。
- `fixed_shares`: PAP の帯を分け、良い点のやり取りを両矢印で（CoDE と見分けられるように）。
- 式を読める大きさに: `rule_kinds`（\dfrac、21 pt、図の高さ 5.0 in）、σ の更新式の内側の比を斜線に、SHADE の記憶の更新式を斜線に。
- 記号: 11 枚目の λ の行を削除（手順の題にある）、18 枚目 x_{r1}, x_{r2}, x_{r3}、40 枚目は 39 枚目と重複する s_h, p_h をやめて min p_h、見出しの share を chance に。
- 重なり: 12 枚目 Old m を点から離し十字を点の上に、19 枚目 u・v を記号の下に、20 枚目 f の値を白い札の上に。21 枚目の最適解の★を点の上に。
- 実走の図: 24 枚目に「Rises again late in the run」、26 枚目 Fixed 20 points を濃く、25 枚目 Budget を目盛りの大きさに、37 枚目 0%。28 枚目 Strong on の行を高くし地形の小図を 0.76 in に、注記を L-SHADE with restarts に。
- 出典行の実測条件を「Our run(s) of 実装, 変数, 点数, 回数」の形にそろえ、L-SHADE の最初のページにも条件を書いた。Rice の文献番号は Problem の側へ。章ごとの Contents のノートを章の中身の説明に。
- `rule_kinds(bars_only=True)` → rule_bars.png（配布資料の Fig. 10 用）。
- 配布資料: 式 (3)(12) の折り返しと (9) の重み、題の改行、手法名のハイフン位置での改行を禁止、記号表を補完、y_{i:λ} の定義、CMA-ES と DE の実走の図、Fig. 7 の後半の上昇の説明と地形の対応、章 3 の題、ループの図をスライドと同じ図に、分類の表（Table 2）、規則の図と adaptive pursuit・UCB の例、引用の追加、優勝手法の表の語、Biedrzycki の順位、同じ著者のダッシュをやめた。9 ページ。

## 2026-11-28 改善点 30 個ずつ（3 回目）
- 色の意味: 背景の章と Summary で朱色を強調に使わない（3 枚目の One evaluation、7・44 枚目の Approach、7 枚目の矢印は灰色）。30 枚目は Fixed と Learned の見出しと優勝の丸を同じ色に。41 枚目のカード 2 の朱色をやめる。
- 記号: CMA-ES の最初のページで λ と μ も定義。y_{i:λ} を図と式でそろえ、「over σ」を「divided by σ」に。DE の最初のページの凡例に輪の中と同じ印（●・○・■）。F の例は図と同じ 0.8。[0, 1] を数式フォントに。
- 説明のない印をなくす: 36 枚目の親の白い点を消す。24 枚目の線の終わりの点に凡例。26 枚目の L-SHADE の終点 4 を明記。40 枚目の点線に 1/20。
- 語: 「size = how much」を「size = improvement」、「Bigger = more weight」を「Size = weight」、手順の題を「Pick the better half」、見出しを elongated valleys に。SHADE の手順 5 を「Values that improved fill the next slot」。
- 配置: 41 枚目のカードを棒グラフの題から最後の順位まで伸ばす。42 枚目の重複した凡例を削除。37 枚目の 2 枚のパネルの間を空け、右にも 0 の目盛り。
- ノート: CMA-ES の章の語を平均・ステップ幅・共分散に統一、L-SHADE の 18D と図の 80 点の違い、DE 1・DE 2 の説明、図の F = 0.8、DE の印の説明。
- 2026-11-29: References を 1 枚に（2 列、15 pt、前半 13 件が左）。46 枚。

## 2026-11-29 改善点 30 個ずつ（4 回目）
- 線の影: コネクタ（目次の線、年表の軸、表の罫線、矢印）がテーマの効果で影を持っていたので、保存前に全コネクタへ空の effectLst を付けて影を消す。
- カードの縁の細い灰色の線: 輪とページの図（cma_wheel・de_wheel・shade_wheel・spacma_page・ea4_page）を白地で保存し（`_save_opaque`、軸の背景は透明のまま）、スライドの最背面に置く。
- 色の意味: 4・5・6 枚目の点と経路を朱色から中立の濃い灰色に（DE の説明より前で、DE ではないため）。6 枚目の枠と点線も灰色。
- 21 枚目を DE と CMA-ES の同じ評価回数の比較（30・120・330・930 回）に作り直し、見出しを「DE gets past local minima more often than CMA-ES」。100 回ずつで最適解の谷（0.5 以内）に入ったのは DE 96、CMA-ES 28（自前の実測、pycma 既定 6 点）。
- 30 枚目: 行の語を 31 枚目と配布資料に合わせる（Every operator on each point、Stages in a fixed order）。年の軸に毎年の目盛り。
- 31 枚目: 横軸の題を 3 枚とも Evaluations に、PAP のやり取りは矢印の横の「Exchange」で示す。
- 13 枚目ほか: y_{i:λ} の転置の記号を添字に重ねない（{y_{i:λ}}^⊤）。
- 14 枚目: σ の図の「Grows while far away」を軸の中に収める。
- 24 枚目: 「Rises again late in the run」を上がっていく線の上へ。
- 25 枚目: N = 11 の点が重なって 1 点に見えるので「All 11 points」。
- 33 枚目: 報酬の棒の題の下に「Success rates」（前のスライドの数値と分かるように）。
- 34 枚目: 部品の列を広げ、EA4eig の 4 つのチップが次の列に触れないように。
- 36 枚目: 改善した点の四角を大きい順に描き、縁を太く（重なりで小さい点が隠れない）。
- 37 枚目: FCP の上限 0.8 と下限 0.2 を白の点線で示し、ラベルを付ける。
- 41 枚目: CoBiDE alone の棒を淡い灰色から淡い朱色に（DE 系の部品）。
- 42 枚目: Single DE / Combined の文字の代わりに、各優勝手法の部品のチップを縦に並べる。
- 44 枚目: 左右の小図を同じ枠（2.1 in）で同じ高さに。3 行目の棒の数字 2 / 4 を Two / All four に、Remove one and compare。
- ノート: 規則名をスライドと同じ英語に（Probability matching、Adaptive pursuit、UCB bandit）、作り話 → 仮定した、ラストリギン → Rastrigin、6 枚目の次への接続、37 枚目の上限と下限、44 枚目に 21 枚目の数字。
- 配布資料: 記号表に y_k・p_c・c_1・c_μ・c_σ・d_σ・v・u・nfe・N_init・N_min、Fig. 2 の「スライドと同じ」を削除、pycma を文献に追加、DE の図をスライドと同じ輪の図に、Fig. 5 を DE と CMA-ES の比較に（本文に 96 / 28）、SHADE の F と CR の引き方を式に、3.1・3.2 の題を並列に、Fig. 10・12・14 のキャプション、表 3 の列幅と文字の大きさ、FCP が端に張りつく点の記述、おわりにの接続詞、図の大きさの調整。

## 2026-11-29 改善点 30 個ずつ（5 回目）

- 図の名前の並び: 棒の下の名前をすべて同じ基準線に（目盛りの文字は上端でそろうので、b・d・j を含む名前だけ下がっていた）。32・33・39 枚目。
- 6 枚目: 落とした点を手順 1 と 3 で同じ描き方に（白抜きの丸は新しい点だけ）。
- 12・13 枚目: Σ の後に隙間、転置の記号を添字の真上に。12 枚目の重みの棒に i。
- 14 枚目: σ の推移に Generation の軸名、So σ grows → σ grows。
- 17〜20 枚目: 輪の中を Each point, every generation に。小さいパネルの交叉の長方形を細い実線に（点線が切れ切れに見えた）。18 枚目 Gathered の矢印を点の上に。
- 21 枚目: 枠の端の点を切らない。出典行に回数を書き、1 行に。
- 24 枚目: 線の終わりの点の凡例を 2 色に。25 枚目: 集団の大きさを実走の値の階段で描き、スナップショットの点を線の上に。
- 30 枚目: 凡例に白抜きの Others。32 枚目: 手法名の行に Used by、棒の近くへ。34 枚目: 行の帯をやめ罫線に、チップを全行同じ色に。37 枚目: 右の図の目盛りの線を消す。41 枚目: カードの上に Also found in the same study、棒の名前を全部太字に。
- ノート: 4・5 枚目の先回りの結論を次のスライドへの接続に、42 枚目の年の説明の矛盾、45 枚目の締めを具体的に。
- 配布資料: Abstract、定理の言い回し、他の選び方に文献、章の案内に SHADE、記号表に r_j・j_rand・p・Δf_k、DE/rand/1/bin の段落の順、Cauchy の記号、current-to-pbest/1、第 3 章の年の記述、Fig. 9 を Table 2 の前に、Fig. 10 に手法名（fixed_shares_named.png）、スライドへの言及を削除、下限の記述を EA4eig に合わせる、Fig. 13 を図だけの 1 段組に（ea4_reset_plot.png）、3.5 の重複文、第 4 章の比較の対象と理由の主語、おわりにの Fig. 14 の説明、キャプション 4 つ、10 ページに収めるため図を 4 つ縮小。

## 2026-11-29 改善点 30 個ずつ（6 回目）

- 語の統一: 新しい点を trials・samples と呼ばない（32 枚目 New points of one generation、35 枚目 From L-SHADE / From CMA-ES）。EA4eig の 4 つは components（39 枚目の題と記号の意味、ノートも「部品」）。
- 5 枚目: 局所解に止まる経路に矢じり（終わりの区間が短く、線だけになっていた）。7 枚目: Rice の文献を Approach に。11 枚目: m のラベルを点と重ならない位置に自動で置く。20 枚目: competes only with its own trial。22 枚目: 図の下に枠の意味。28 枚目: 表の下の行を the 24 BBOB functions に。29 枚目: 報酬の棒の目盛りの線を消す。
- ノート: g と演算子と UCB の C と CEC と BBOB と回転した Rastrigin の説明、共分散の p_c の項と SHADE のアーカイブ、24 枚目の CR が再び上がる理由を記録どおりに、30 枚目の白抜き、41 枚目の順位の位置、44 枚目の重複、12・25 枚目の図の変更点。
- 34 枚目の「by improvement」は 2 行に折り返したので戻した。
- 配布資料: 一般論の文を削除、演算子・CEC を初出で説明、CMA-ES の「局所探索的」の言い換え、重みの例、DE の輪の説明、SHADE の記憶に入る値、Fig. 11 と本文の trials を新しい点に、UCB の C の説明と記号表、Fig. 2・4・6・7・8 のキャプション、EBO の説明、EA4eig の部品、第 4 章の「同じ方向」と重複した結論、表 4 の注、10 ページに収めるため図 5 つと文献の行間を調整。

## 2026-11-29 デザインの改善点（7 回目、約 85 件）

- 全体: 地形の白い等高線を `path.should_simplify = False` で滑らかに（角ばっていた）。山頂の小さな島（薄い点に見えた）を周りの帯の色で塗る。谷の濃い芯は局所解を示すので残す（`style.landscape`）。
- 上の目次: ラベルを実測の幅で等間隔に並べ、最後を右の余白に合わせる。下線をラベルの幅に。直線の ' を ’ に（見出し 3 か所）。
- 輪のページ: 図の縦位置を出典行の行数によらず固定（CMA-ES と DE で輪とカードの位置がずれていた）。手順の題と枠の間を 0.07 → 0.12 in。
- 4 枚目: 右のブラックボックスを左と同じ範囲で描き、開始点を同じ位置に。試した点を散らす。6 枚目: 図を高さ 4.95 in に（ページ番号に近かった）。7 枚目: 太い矢印を他と同じ線の矢印に。8 枚目: カードの中のアイコンの塗りの箱を外す（箱の二重）。
- 10 枚目: Shape C → Covariance C、記号の一覧を図に寄せる。11 枚目: Large σ の円をパネルに収める。12・13 枚目: 落とした点を白から灰色に（谷の上で見えなかった）。14 枚目: σ のグラフをカードの余白の内側に、注記を線から離す。
- 19 枚目: 交叉の例の注記を 1 行・朱色に（< 0.6 → v）。20 枚目: u is worse の点を枠の内側に。21 枚目: 枠の端の点を範囲を少し広げて内側に、左の説明を 18 pt、Evaluations を列の題の基準線に。22 枚目: 図の下の説明を図の上の題に。23 枚目: 記憶の更新式をカードの余白の内側に。
- 24 枚目: 地形の名前を線の終わりの横に、凡例の 2 点を離す、縦軸名を横軸名と同じ 18 pt・灰色。25 枚目: スナップショットと階段の点を結ぶ線をパネルの下端の中央から。26 枚目: 誤差の目盛りを 3・10・30・100 に。
- 28 枚目: 表の下の説明を出典行へ、図の空白を詰める。29・32・33 枚目: 棒の名前を 16〜17 → 18 pt（図の幅を広げて収める）。30 枚目: Fixed と Learned の塗りを同じ淡色に。33 枚目: 区切り線を名前から離す。
- 34 枚目: 列幅を実測で配り直し、チップの間を 0.12 in、下限の数式を行の文字と同じ 20 pt、then reset を 1/20 の下に、見出しを Minimum に（折り返していた）。
- 35 枚目: 凡例をカードから離す。36 枚目: 改善した点を四角から丸に（DE で四角は試行点 u）、Size = improvement を題の下に。37 枚目: 軸名と題を他の図と同じ大きさに、2 つの図の間を広げる。40 枚目: 題と凡例をグラフの中央に、グラフの上と右の枠線を消す、1/20 を棒から離す、矢印を棒の高さに。
- 41 枚目: 順位を 18 pt、右の題の高さを左の図の題に合わせる。42 枚目: チップを 34 枚目と同じ 16 pt・左右 0.15 in、間を 0.12 in。45 枚目: Fair comparison のアイコンに基準線。46 枚目: 番号を右揃えの列にして書誌の左端をそろえ、全体を上下中央に。3 枚目: 例の名前を文献番号を除いて列の中央に。15 枚目: Shape fixed の点を濃い灰色に。
- 配布資料: 図が高くなった Fig. 5・6 の幅を詰めて 10 ページに戻す。

## 2026-11-29 内容の改善点（8 回目、約 70 件）

- 正確さ: 5 枚目の経路を勾配降下から「縦横に一歩ずつ試し、だめなら歩幅を半分」の探索に（本文の「近くを試して良ければ移る」と一致させる）。両方 100 回の評価で、細長い谷では最適解に届かない。25 枚目の出典行を「F と CR を固定した DE に L-SHADE の集団の減らし方」に（図は L-SHADE そのものではなかった）。26 枚目の出典行に固定 2 通りと L-SHADE を区別。28 枚目のノートで比較相手を再スタート付きの L-SHADE と明記。
- 例示の数値は出典行で明示: 31（割合）、32（新しい点）、33（下限 0.1 と UCB の回数）、36（著者のコードの規則、点と改善量は例）、39（回数は例）、40（成功率は仮定）。
- 見出しを図の範囲に: 21 DE escaped these local minima、22 depend on the landscape、24 SHADE’s memory finds a different CR on each landscape、37 most new points、41 は Summary と同じ動詞 beat。
- 用語: 背景の「rule」を「search」に（33 枚目以降の配分の規則と衝突していた。7 枚目の見出し、Approach、図の題、44 枚目）。8 枚目 new points。15 枚目 Circle only。42 枚目 Univariate → Each variable（31 枚目と同じ語）。14 枚目のカードの見出しを σ の増減の両方を含む Set σ by how straight the path is に。21 枚目 Optimum found → Near the optimum（0.5 以内の判定に合わせる）。3 枚目の表の値を先頭大文字に。33 枚目 Bonus if rarely used。
- ノート: 4 枚目を図（7 点の値）に合わせる、6 枚目の 10 点・5 点・2 点ずつの数、10 枚目 λ を初出で定義、16 枚目 L-SHADE の説明、22 枚目 10 変数、29 枚目の報酬は図では改善量、33 枚目の adaptive pursuit の棒は行き着く値、37 枚目「ほぼずっと」を実際の推移に、45 枚目の締めの一般化を修正、手法名の略語を初出で説明（PAP、CoDE、HSES、SaDE、AMALGAM-SO、MOS、EBOwithCMAR、IMODE、SPA、EA4eig の部品、NL-SHADE-RSP、L-SRTDE）、長い文を 1 文 1 内容に分割（11 か所）、相対参照「前の前」を名前に、表記の統一（分かりやすさ、組み合わせ）。

## 2026-11-29 図の改善点（9 回目、約 10 件）

- 31 枚目: CoDE の帯を ES・DE 2・DE 1 から DE 1・DE 2・DE 3 に（CoDE は 3 つの DE の戦略を組み合わせる。ES は含まない）。配布資料の fixed_shares_named も同じ。
- 15 枚目: 点を小さくし、分布の楕円を点の上に（円のままの段で分布が点に埋もれていた）。線を細く。
- 18 枚目: 差のベクトルの点線の写しを削除（v の先に短い切れ端だけが見えていた）。v のラベルを丸から離す。Gathered の点の塊を星の横に（星が隠れていた）。
- 29 枚目: 手順 2 の元の点を、色を薄めた濁った点から灰色の点に（落とした点と同じ描き方）。
- 32 枚目: 改善の丸を大きさに合わせて並べ、ES の大きな丸が隣に接しないように。
- 35 枚目: From L-SHADE の矢印を 3 本・太めに。
- 4 枚目: 勾配の段を星の手前で止め、最後の矢じりが星に潰れないように。
- 8 枚目: Combining のカードの説明を短く（4 行でカードの下端に接していた）。

## 2026-11-29 配布資料の改善点（10 回目、約 13 件）

- Abstract: BBOB の比較に 10 変数と「再スタート付きの L-SHADE」を明記。例示に基づく部分を show → illustrate。
- 本文: 「得意な問題がほぼ逆」を「異なる」に（BBOB では CMA-ES が 24 関数中 18 関数で速く、逆ではない。2 章末とおわりに）。FCP の推移の「ほぼずっと上限」を実際の推移に。おわりにの CMA-ES への偏りを「例と読める」に。図の直後で段落が続いていた箇所（非定常の報酬）を新しい段落に。
- キャプション: Fig. 3 に Circle only、Fig. 5 に Near the optimum（スライドの図のラベルに合わせる）。Fig. 14 に評価回数 30,000 と CMA-ES の簡略化したステップ幅。
- Table 4: HSES を per variable, CMA-ES（Fig. 10 の Each variable に合わせる）、EA4eig を 3 DEs, CMA-ES（four algorithms を部品の中身に）。
- 3.2 の箇条書きを左揃えに（長い手法名の前後で文字間が開いていた）。
- 10 ページに収めるため Fig. 7・8・14 の幅を詰めた。

## 2026-11-30 配布資料の AI っぽい文（11 回目、約 25 件）

- Abstract: 冒頭の一般論 No single algorithm is best… を削除（次の文の数字が同じことを言う）、namely の言い回し、runs of our own、Last, we を平易に。
- 本文: 一般論・大げさな語（広く使われてきた、源流、担い、埋め込んだ設計、欠かせない、試す価値、済ませている、見つけている）を具体的な記述に。DE/rand/1/bin の名前の意味を rand・1・bin ごとに。「座標ごとの交叉の弱点は，設定の選び方に表れる」のような前振りの文、図の説明の直後の繰り返し（同じ新しい点でも…、Fig. 11 では測り方で一番が変わった）、4 章末の締めの一文を削除。3.3 の導入 3 文を 2 文に。「まず…次に…最後に」の列挙をやめる。本文の太字の強調（一つの実行の中で…）をやめる。おわりにの「必要がある」2 か所を何で確かめられるかの記述に。

## 2026-11-30 配布資料を輪講の規定に合わせる

- PDF の名前を 261204_A_266441_KoseiMatsuzaki.pdf に（handout/latexmkrc で固定）。A4 で 8 ページ（10 → 8）。1 ページ目の上部に学生証番号・氏名・指導教員名。英文アブストラクトを 157 words に。
- スライドの図を 14 → 4 枚（Fig. 2 円と CMA-ES、Fig. 3 DE と CMA-ES の実走、Fig. 4 SHADE の記憶、Fig. 6 FCP）。F と CR の結果、報酬と規則の例、EA4eig の構成の得点は表に、共通のループは TikZ の図に。CMA-ES と DE の輪、L-SHADE の集団の推移、固定する手法の割合、EA4eig のリセットの図は本文の記述に置き換えた。参考文献を scriptsize に。

## 2026-11-30 見出し・題を名詞句に（ユーザーの指示）

- スライドの見出し 21 枚（例: Without a formula we cannot follow the gradient → No gradient without a formula、DE escaped these local minima more often than CMA-ES → DE and CMA-ES on many local minima）。章の名前 Combining → Combination、Do components help? → Component effects。Contents と 8 枚目のカードの説明、Summary の列名 Background / Findings。
- 図: 輪の手順名（1 Sampling λ、2 Best μ、3 Mean m、4 Covariance C、5 Step size σ、SHADE の 1 F, CR from memory・5 Memory update）、6 枚目と 29 枚目の手順名、カードの見出しと小見出し、パネルの題（Better u / Worse u など）。
- 配布資料: 章と節の見出し（CMA-ES と DE、評価の配分、実行前の固定の配分、実行中の学習による配分と成功の尺度、報酬から選択確率への変換規則、LSHADE-SPACMA の詳細、部品の寄与、生成 AI の利用）、Fig. 5 の手順名。8 ページのまま。
- 2026-11-30 追記: 図の注記・表のセル・カードの説明文の動詞も減らした（14 枚目 Steps in the same direction、Larger σ、Growth far from the optimum、Decrease near the optimum。22 枚目の図の上の説明。24 枚目 Second rise late in the run。28 枚目の行名 State・Learned・Strengths と Spread of the points。32 枚目 Filled = improvement, size = its amount。33 枚目 Selection。34 枚目 with reset。41 枚目の題と 3 枚のカード。44 枚目の各行。45 枚目のカード。7 枚目の Problem の説明）。

## 2026-11-30 カードの記号を式の箱に、図の題は中央・図ごとの説明は下に（ユーザーの指示）

- 手順のカード（11〜14、18〜20、35・36、39・40 枚目）: 白い箱を式と記号の説明をまとめる大きさに（FBOX）。例の小見出しを例の図の上で中央揃えに。小さな図の名前を図の下に（_minis_in）。40 枚目の Before / After も下に。
- 図ごとの名前を下に: 4・5 枚目の 2 枚の図、6 枚目の g と 3 つの手順（One generation は枠の中央）、7 枚目（地形の名前、棒の説明）、22 枚目の 2 つの地図、25 枚目の N、29 枚目の 4 つの手順、31 枚目の 3 つ、32 枚目の 3 つの測り方、33 枚目の 4 つ（Success rates と Hatched = bonus の注記は棒の上の Bonus と題に統合）、36 枚目の Size = improvement、37 枚目の 2 つの地形。
- 図群の題を中央に: 32 枚目 New points of one generation、41 枚目の 2 つの題。
- 2026-11-30 追記: カードの箱の中の余白を上下 0.18 in にそろえ、式の欄を 0.72 in（和の上下の添字が縮まない高さ）に。記号 19 pt、意味の列を記号の 1.5 in 右に。箱と例の題の間を 0.34 in、題と例の間を 0.07 in（題が例に属して見える）。11 枚目と 40 枚目の記号を 2 行に。14 枚目の σ の注記をグラフの右、点の高さに（題と重なっていた）。

## 2026-11-30 輪を円に近く、手順は番号の印で（ユーザーの指示）

- 輪の縦の半径を 1.43〜1.45 → 1.65〜1.85 in に（横 / 縦 ≈ 1.2）。
- 各手順の図の左上に番号の丸い印（_badge）。最初のページ（10・17・23 枚目）は名前を図の下に。説明ページは名前を消し、拡大した手順の番号の印をカードの見出しの前にも付けて対応させる（他の手順は灰色の印だけ）。14 枚目の見出しを Step size σ, from the path of m に（印のぶん短く）。
- 2026-12-01 追記: カードの記号の説明を式の注として従属させた（_legend_rows: 18 pt の灰色、記号を右揃え・意味を左揃え、行間 0.27 in、式との間を広く）。
- 2026-12-01 追記: 記号の説明の塊を式と同じく箱の左右中央に（固定の列だと、説明の短いページで塊が左に寄り、中央の式とずれていた）。
- 2026-12-01: 6 枚目の One generation を、灰色の枠と点線の拡大線から、枠線のない淡い塗りの箱と最初の矢印まで伸びるくさびに。中の 3 手順に輪と同じ番号の印を付け、名前から番号を外す。中の図を 1.6 → 1.75 in に。

## 2026-12-01 8 枚目（Two building blocks…）を削除、7 枚目を目的 → 問題 → 方針の流れに（ユーザーの指示）
- 7 枚目: 見出し From one search to a combination of searches。Goal（Optimum on any function、集団が最適解に集まる図、Rules for new points and the population）→ Problem（Each search fits only some landscapes、2 つの地形）→ Approach（Combination of searches、配分の棒）。各組の図の左端を見出しの左端にそろえた（figs.GROUP_X）。ノートを同じ流れに書き直し。45 枚。
- 2026-12-01 追記（規約に合わせて）: 7 枚目の 3 つの見出しを各図群の左右中央に（引用番号は語の後ろに付け、語だけで中央）、見出しと図の間の空白を詰める（図の上の余白をなくす）、凡例の動詞を名詞に（Wide spread、Diagonal steps）、矢印を図群の間の中央に両端 0.2 in 空けて、Goal の図群を見出しの文が余白の内側に収まる幅に。
- 2026-12-01 追記: 7 枚目の矢印をやめ、3 つの組を淡い塗りのブロックに（見出しと図を一つの箱に入れ、ブロックどうしは 0.19 in 空ける。figs.BLOCKS）。
- 2026-12-01: カードの例の図を、内容の弱い 3 枚で外した（11 枚目 平均の重みの棒、19 枚目 選択の Better / Worse、34 枚目 LSHADE-SPACMA の手法ごとの新しい点）。カードは式の箱の下で終える。重みの値と u が悪い場合はノートで話す。
- 2026-12-01: 外した例の図を戻し、カードの例の題をすべて Example of … に。11 枚目の重みは棒グラフから、左の図と同じく丸の大きさで（Weight と Rank の行）。記号の説明の Its をやめる（Covariance of the steps、Length of a random path）。
- 2026-12-01: CMA-ES の輪を 5 → 4 手順に（1 Sampling λ、2 Mean m from best μ、3 Covariance C、4 Step size σ。説明ページのない Best μ を平均の更新に統合し、平均のパネルに選ばれなかった点を灰色で）。最初のページは正方形の角の 4 か所に置いた円。SHADE は 5 手順のまま（GEOM_FIVE）。配布資料の本文も 4 手順に。
- 2026-12-01: 13 枚目の σ の例から注記 2 つと点を外し、グラフをカードの幅に。題を Example of a real run に。
- 2026-12-01: 4 手順の輪の配置を見直し。半径と角度を探索して、輪の上の 4 つの隙間（矢印の長さ）をそろえた（最初のページ 1.0〜1.2 in、説明ページ 1.03〜1.21 in。前は説明ページで上下の手順と拡大図の間が短く、左の手順への矢印が長かった）。輪の塊を本文の左余白とカードの間の中央に。
- 2026-12-01: 13 枚目の σ の更新式を簡略化（σ ← σ exp(‖p_σ‖/ℓ − 1)、ℓ = ランダムな道のりの長さ）。係数 c_σ/d_σ と E‖N(0,I)‖ はノートで説明。配布資料は元の式のまま。
- 2026-12-01: 16 枚目のカードの集団の図に x_i の変異点 v と試行点 u を描く（凡例にあるのに図になかった）。
- 2026-12-01: 輪の中の Every generation などを削除し、最初のページ（9・15・22 枚目）だけ輪の下に Repeated … を 1 行。輪の半径と角度を探し直して隙間をそろえ（CMA-ES 0.9〜1.1、DE 1.0〜1.3、SHADE 0.5〜1.1 in）、DE の説明ページの輪も円に近く（横/縦 1.2）。SHADE の手順名を 1 行に（F, CR sampling、Memory update）、カードの番号を輪と同じ丸い印に。
- 2026-12-01: 9 枚目の 4 つの図を 1.1 → 1.35 in に（高さの許す最大、隙間 0.8〜1.0 in）。11 枚目の Size = weight を削除（カードの例で丸の大きさ＝重みを示す）。DE の輪 3 枚を前の配置に戻す（最初のページは番号の印が切れないよう少し下げる）。
- 2026-12-01: 18 枚目の交叉の例を作り直し。各座標の乱数 r_j を棒にして点線 CR と比べ、下の行の u のマスに取った元（v / x_i）を書く（前は x_i・v・r_j・u の 4 行の色のマスで読み取りにくかった）。
- 2026-12-01: 図の実験条件と例示の断りを出典行から図の下（主な図の中央、本文の一番下の要素の 0.08 in 下、14 pt 灰色）へ（14、20、21、23〜25、27、30〜32、36 枚目）。帯のページ（35・38・39 枚目）の断りは Example of の題で足りるので削除。
- 2026-12-01 追記: 図の下の条件を、淡い塗りと細い縁の角丸の帯に入れ、先頭に太字のラベル Setup / Data / Note を付けた（題と区別して実験設定と分かるように）。文は名詞句に（Our runs of … → Setup: …）。
- 2026-12-01: 余白の階層を定数に（CAP_GAP 0.1 < TITLE_GAP 0.16 < GROUP_GAP 0.45）。カードは箱を詰めて、箱→例の題を 0.45、題→図を 0.16 に。図の下の名前（輪、6・7・25・29 枚目、カードの小さな図、36 枚目）を図から 0.1 に。31 枚目の手法名を図の上 0.16 に。9・16 枚目の輪を少し小さくして下の行を収める。
- 2026-12-01 追記: 図の下の条件を文から項目の並び（| 区切り）に。帯の内側の余白を上下左右 0.12 in、図との間を 0.25 in（キャプションの 0.1 より広く）。32 枚目の図を 10.4 in、31 枚目を 11.2 in に縮め、24 枚目は帯のぶん図を低くして出典行と重ならないように。
- 2026-12-01: 22 枚目の SHADE のカードを作り直し。記憶の表で 1 が読む席 r（塗り）と 5 が書く席 t（枠）を番号の印つきで示す。下の 3 つは番号の印＋太字の短い題＋式（1 行ずつ）に。5 の式は M_F,t, M_CR,t ← weighted means に簡略化（重みの式はノート）。
- 2026-12-01 追記: 22 枚目のカードをさらに図に。CR だけの例で、席 r（0.84）→ ① そのまわりの正規分布から CR_i を引く → 改善した点（塗りの丸）→ ⑤ その平均 0.85 を席 t へ、を矢印の小さなループで示す。下に M_F は同じでコーシー分布、② の変異の式。
- 2026-12-01 追記: 22 枚目のカードを 2 つの並列の節に。「①⑤ Memory of successful F and CR」（記憶の図、下に M_F のキャプション）と「② Mutation toward a top point」（式の白い箱）。番号の印は見出しの前に置き、図の中の矢印には付けない。カード全体の見出しはなくした。
- 2026-12-01: 22 枚目のカードを 2 枚のカードに分ける（①⑤ 記憶、② 変異）。21 枚目の 3×3 の色の表を、各 CR で一番良い F の誤差の棒（対数軸、低いほど良い、一番良い棒を朱色）に作り直し（de_tuning_bars、データは figs/data/de_tuning.json）。見出しを Best CR of DE on two landscapes に。配布資料の Table 2 はそのまま。
- 2026-12-01: 22 枚目の ② のカードに小さな図（今の点から上位の点（星）へ F 倍の黒い矢印、2 点の差の朱色の矢印、その先の v）。式の差の項を朱色にして図の矢印と対応。上のカードは r と t を表の上に置き、矢印を長く。
- 2026-12-01: 17 枚目の例を左の大きな図と同じ描き方（薄い集団、選んだ 3 点、黒い差の矢印、朱色の F 倍の矢印、白抜きの v）で横長の 2 枚に。25 枚目を 3 列の小さな図に（各列に点の数と誤差、その列の設定を色、他の 2 つを薄い灰色、線の終わりに最後の誤差、Early stall / Slow finish / Lowest error）。計算結果は figs/data/lshade_effect.json に保存。
- 2026-12-01 追記: 図の下の条件の帯をやめ、薄い灰色の「* 項目」を横に並べた左揃えの箇条書きに（図の左端から、図の幅で折り返し）。
- 2026-12-01: 22 枚目の ② の式の差の項の朱色をやめ、式はすべて黒に。図の 2 本の矢印（上位の点への引き寄せと差）はどちらも朱色に（17 枚目と同じく、v へ足す動きは朱色）。
- 2026-12-01 追記: 図の下の条件を 1 項目 1 行の縦の箇条書きに（短い句、2〜3 行）。14・20 枚目は図を少し低くして収めた。
- 2026-12-01: 27 枚目の表を図に（cma_de_visual）。左右に CMA-ES と DE の得意な地形の上の動き（谷に沿った分布、集団と差の矢印）、その下に得意な地形と仕組みを 1 行ずつ、最下段に BBOB の 24 関数を速い方の色で並べた 1 本の帯（CMA-ES 18、DE 5、灰色はどちらも未達）。
- 2026-12-01: 28 枚目の New probabilities を削除。29 枚目の CEC 優勝の塗り分けと凡例を削除（すべて同じ丸）。33 枚目の順位（CEC 2017, 4th など）を発表年に、見出しを Allocation rules of recent combined methods に、* の脚注を削除。ノートの「優勝手法」の言い回しを控えめに（29、33、34、37〜39 枚目と Contents）。
- 2026-12-01: 27 枚目を 2×3 の格子に作り直し（行＝手法、列＝細長い谷・局所解の多い地形・BBOB）。地形の列は同じ評価回数の実走（平均または最良点の道、出発点の白丸）と結果（誤差 10^-13 / 10^-6、最適解の近くに入った回数 28 / 96 of 100）を下に、良い方を手法の色の太字に。BBOB の列は手法ごとの 24 個の四角と勝ち数。
- 2026-12-01 追記: 27 枚目を 2×2（手法×地形）の大きな横長の図に。BBOB の列は図の下の注へ。局所解の多い地形の表示は、横長に見せるため椀の傾きを緩めた表示用の関数（最小点の位置は同じ）。
- 2026-12-01: 29 枚目の行ごとの考え方の名前を削除し、Fixed / Learned の下に中央揃えで意味（Allocation set before the run / Allocation learned during the run）。見出しを Fixed and learned methods に。30〜33 枚目の見出しを分類が分かる形に（Fixed methods、Learned methods: three measures of success、… rules from rewards to probabilities、… allocation rules in recent work）。
- 2026-12-01: 行間の点検（全 45 枚）。29 枚目の Fixed / Learned の説明を、題との間 8 pt・説明の 2 行は詰める形に。43 枚目の左の列（題と問い）、44 枚目のカードの説明、7 枚目と 20 枚目の 2 行のラベルの行間を詰め、題との間を広く。
- 2026-12-01: 31・32 枚目を Learned の二つの焦点（1 報酬、2 確率への変換）が分かる構成に。見出しの下に段階のチップ（learned_steps）、見出しを Learned methods: reward of each operator / rewards to probabilities に。31 枚目の図は各測り方で一番の演算子を濃く他を淡く、測り方の名前と中身（Improved / made など）を下に。32 枚目の図は規則ごとの列にし、式と一言を各列の棒の下に（式は要点だけ、正確な形はノート）。
- 2026-12-01 追記: 段階のチップを削除（見出しで分かる）。31 枚目を、上に 1 世代の新しい点（演算子ごとの行）、下に 3 つの測り方のブロックを横並び（名前、中身、一番を濃くした棒、Used by）に作り直し。
- 2026-12-01 追記: 31 枚目の新しい点を横一列に（演算子ごとに淡い色の帯、名前は帯の下）。凡例の Filled = … とブロックの補足（Improved / made など）を削除。
- 2026-12-01 追記: 31 枚目の Used by を削除（手法名はノートで）、出典行の文献も外す。DE の改善した点の大きさに差をつけ（面積が改善量に比例、合計は 0.7 / 1.2 / 2.0 のまま）、点を大きく。
- 2026-12-01: 32 枚目を 31 枚目と同じ形に（上に報酬＝成功率の小さな棒、下に 3 つの規則のブロックを横並び。各ブロックは名前、多く配る演算子を濃くした棒、棒の下に式。一言の説明は削除、UCB の斜線の棒に Bonus のラベル）。
- 2026-12-01: 33 枚目の表の列を Algorithm / Components / Reward / Rule に（31・32 枚目の二つの焦点に対応）。Minimum の列（確率の下限）を削除し、範囲は Rule の下に灰色で（0.2 to 0.8 など、EA4eig は Reset below 1/20）。見出しを Learned methods: reward and rule in recent work に。
- 2026-12-01: 34 枚目の凡例を図の下に 2 行で中央揃え。右のカードの文の式を、FCP の割合を示す分割の棒（L-SHADE 0.6 / CMA-ES 0.4）に。例の 2 枚を横長に大きく。m, C は From the best of all points に。
- 2026-12-01: 32・38 枚目の斜線の追加分から縁取りを外し（縁の線が下の棒より外に出て幅広く見えた）、淡い色の塗りと斜線だけに。
- 2026-12-01: 44 枚目 Open problems を削除（44 枚）。43 枚目の Summary を 3 つの並んだブロックに（題、背景で立てた問い、その答えの図、分かったこと）。図は summary_cols（得意な地形の上の CMA-ES と DE、LSHADE-SPACMA の配分の推移、2 部品と 4 部品の得点）。Contents の Summary を Main points に。
- 2026-12-01: 3・4 枚目を入れ替え（Black-box optimization の定義の図が先、例が後）、見出しを Black-box optimization / Examples of black-box optimization に。7 枚目の見出しを Combining searches に。Problem は各地形の下に地形名とそれに合う探し方（図と同じ色）、Approach は棒の中に探し方の名前と On the elongated valley、説明を Evaluations to the better search に。

## 2026-12-01 レビューの指摘の反映（A1〜A6、B7〜B14、C15〜C17、D）
- 構成: EA4eig の 2 枚を組み合わせの章の LSHADE-SPACMA の配分の直後へ。5 章を Effects of combining（Components removed and competition results）に改名し、部品の分析と CEC の優勝手法の 2 枚に。上の目次・Contents・Summary の 3 列目・章のノートを合わせた。
- 20 枚目: DE だけの実走（`de_only_strip`、30・120・330・930 回の評価、成功回数なし）。見出し DE on many local minima。比較は 27 枚目だけ。配布資料の Fig. 3 は 2 段の `de_run_strip` のままで、CMA-ES の楕円を 1 標準偏差にして枠に収めた。
- 27 枚目の注: 1 世代の点の数（谷 CMA-ES 12・DE 20、局所解 CMA-ES 既定 6・DE 30）、BBOB の条件（10 変数、COCO、誤差 10^-8 までの評価回数）。図の下の注は「10^-8」を上付きの run にする。pycma を 30 点にすると同じ条件で 74/100（ノート）。
- 21 枚目の注に関数（Rastrigin は変数が独立、回転楕円体は変数が絡む）。23 枚目の再上昇は同じ実装で確かめた理由をノートに（集団が最適解の谷に入る 2 万評価から、改善量の重みを外すと消える、0 での切り捨てを引き直しにしても残る）。
- カードの式: 全カード 22 pt で縮めない（`_formula_box` は縮める代わりに収まらない式を報告）。式の欄を 0.72 in に（FORM、FBOX、SYM_Y、SUB_Y、EX_TOP を 0.06 下げた）。平均と共分散の和は右に添字を付ける形（共分散は Σ_i）、σ と FCP の分数は \dfrac。
- 9 枚目: σ を点線の円と横向きの矢印で（10 枚目と同じ描き方）、実線の楕円が C。11 枚目 Old m を十字の横に。13 枚目の σ の例を最初の 20 世代の線形軸にし、Larger σ / Smaller σ を線の横に。
- 6 枚目の手順名 Best 5 / New points nearby / Best 10 of all 20。7 枚目 Goal を Optimum on many functions、谷の点を大きく。
- 22 枚目 SHADE: コロンと式風の凡例をやめ、塗りの丸 Improved / 白抜き Not improved の小さな凡例。繰り返しの単位を DE と同じ Repeated for each point, every generation に。
- 30・41 枚目の HSES の段を Sampling per variable に（30 枚目は帯を 0.345 / 0.31 / 0.345、図の幾何は `figs.FIXED_GEOM` でスライドと共有。41 枚目は 2 行のチップ）。
- 31・32 枚目: 棒は全部その演算子の色のまま、一番の演算子は太字の名前だけで示す。32 枚目の見出しを Learned methods: rewards to operator choice、UCB は Chosen の印でスコアから一つ選ぶ形、Probability matching の式を p_k = p_min + (1 − K p_min) q_k / Σ_j q_j に（0.43 / 0.30 / 0.27）。
- 29 枚目の地図に mLSHADE-RL 2024、RL-DAS 2024、RDEx 2025（軸を 2025.8 まで、ラベルが重ならない行に配置）。33 枚目の表を 6 行（LSHADE-SPACMA、EBOwithCMAR、EA4eig、mLSHADE-RL、RL-DAS、RDEx、行 0.74 in、チップ 0.44 in）、見出し Learned methods: reward and rule of each method。REFS に chauhan2024・guo2024（IEEE TSMC と略記）・tao2026。参考文献は 28 件で 1 枚 2 列のまま。
- 34 枚目: 青い点を N(m, C) からの標本にし、楕円（2 標準偏差）を点の上に。35 枚目: 題を図の上 TITLE_GAP、図のキャプションの下端をカードの下端に、棒を図の下端に立て、矢印を棒の中ほどの高さに。
- 37・38 枚目のカードの題 One component per generation / Reset at a probability below 1/20。
- 40 枚目: Rank n of 17 variants、注に「Bounds bug fixed, IDEbd bugs not yet fixed」「Rank among 17 combinations of the four components」、右のカードを CEC 2022 rank of EA4eig, 2nd after a bug fix / IDEbd alone best after its fixes / Two key settings hidden in the code に。
- 41 枚目: 見出し CEC winners, 2014 to 2025、2025 年 RDEx（灰色、DE 1・DE 2）、点の色の凡例、注 Years with a different format or no published winner omitted（図のない slide でも図の下の注を置けるように `_fig_note_top` と左余白の扱いを追加）。
- Summary: 2 列目 More CMA-ES early on the elongated valley、3 列目の題 Effects of combining・More components, not always better。
- 2026-12-02: 略称の手法の正式名を、手法解説の最初のページの見出しの下に灰色で（CMA-ES、SHADE、L-SHADE、LSHADE-SPACMA、EA4eig。full_name）。部品の平易な説明を図の下の注に（28 枚目 DE 1・DE 2・ES、33 枚目 DE-like・CoBiDE など・DE 1〜3、41 枚目 CEC・IMODE・NL-SHADE-RSP・L-SRTDE、27 枚目 BBOB・IPOP-CMA-ES）。30 枚目の CoDE の帯を One difference / Two differences / No crossover に。20・21 枚目の DE/rand/1/bin を Basic DE に。

### 2026-12-01 組み合わせの結果の数値比較（1 枚追加）、Biedrzycki のスライドを図だけに

- Combination の章の最後（EA4eig の 2 枚の後、Effects of combining の Contents の前）に `s_combo_results` を追加。「versus」の 2 枚（関数ごとの誤差の比の棒）を作ったが、ユーザーの指示で 1 枚の数値比較に統合した。
- 図は `figs.combo_results()`。データは `runs/20261013_145739_allmethods3_d10_quick`（自前の実装、BBOB-24、10 変数、25,000 評価、20 回、Windows ローカル＝正準環境ではない）から `figs/data/combo_results.json` に集計。上下 2 ブロック（LSHADE-SPACMA と部品 2 つ、EA4eig と部品 4 つ）、列は Solved（中央値の誤差 ≤ 1e-8 の関数数）・Best・Worst（ブロック内で平均誤差が最小・最大の関数数、全員同順位の関数は数えない）・Average rank（平均誤差の順位の平均）。組み合わせの行は淡い帯。
- 数: LSHADE-SPACMA 13 / 11 / 1 / 1.62、L-SHADE 10 / 4 / 4 / 2.02、CMA-ES 11 / 5 / 13 / 2.35。EA4eig 7 / 9 / 0 / 2.29、CoBiDE 2 / 0 / 11 / 4.25、IDEbd（`EA4eig-Simpl`）3 / 4 / 4 / 3.15、CMA-ES 11 / 10 / 7 / 2.94、jSO 10 / 11 / 1 / 2.38。
- Biedrzycki のスライドから右の「Other findings」の 3 枚のカード（不具合の修正の話）を削除し、棒グラフだけを中央に大きく置いた。図の下の注も版の不具合の行を削除。ノートも不具合の話を外し、私たちの BBOB での 2 部品と 4 部品の比較（4 部品が 9 関数、2 部品が 2 関数で良い）を 1 文で添えた。Summary のノートの IDEbd の不具合の文も外した。

## 2026-12-01 教員のレビューを受けた再構成（その後の追記で本編 47 枚＋付録 6 枚、計 53 枚）

指摘は三つ。(1) 進化計算の研究が「組み合わせるだけ」に聞こえる。設計には親の選択・新しい点の生成・生存者の選択・パラメータ制御などの選択肢があり、組み合わせは方向の一つ（ユーザーの補足: 部品の改良のほかに、新しい部品を作る方向もある）。(2) CMA-ES と DE に時間をかけすぎで、組み合わせが配分だけに聞こえる。協調（CMA-ES が DE の点から共分散を学ぶ、手法の間の情報の受け渡し）も大事。(3) BBOB に触れるなら難しい問題が解けることを見せる。ユーザーの指示で、本編から外したスライドは消さずに付録へ移した（長くなるのは承知で、あとで削る）。

- 背景: 6 枚目の 3 手順を標準の語に（Parent selection / Generation of new points / Survivor selection、`EA_STEPS`。良い 5 点などの具体はノートへ）。`figs._ea_gen` と `_ea_step` に分けて図を使い回す。
- 新 7 枚目 Design choices of evolutionary algorithms（`design_choices`、幾何は `figs.DC`）。左の箱に毎世代の 3 段階（6 枚目と同じ図）、右の箱に実行全体の選択肢を小さな実走つきで（パラメータ制御は `algos.shade` の回転楕円体 10 変数での M_CR の推移、集団の大きさは L-SHADE の線形の減り方、再スタートは pycma の IPOP を回転 Rastrigin 5 変数で、点線が再スタート）。例と年と文献番号はスライドの文字（SPS 2015、CMA-ES 2001・DE 1997、SHADE 2013、L-SHADE 2014、IPOP-CMA-ES 2005）。生存者の選択の例（DE の 1 対 1、CMA-ES の λ のうち良い μ）は図の中。
- 8 枚目 Combining searches: Approach を三つの方向（New components / Improved components / Combination of methods）にし、組み合わせの行だけ白い箱で強調。p7_body から配分の棒を外した。Goal と Problem はそのまま。
- 新 9 枚目 BBOB benchmark（`bbob_groups`）: 24 関数を 5 群の列に、各関数を 2 変数で（プロジェクトの ioh の BBOB、instance 1、`_bbob_thumb`。濃淡は値の順位で塗って全関数で同じ配色の幅を使う、星が最適解）。
- CMA-ES: 新 12 枚目（`cma_wheel("cs")`、`GEOM_CMA_TWO`）で輪の 3 と 4 を右に並べて両方拡大、カードは二つの式と p_σ の説明、例は同じ実走の世代 0・2・4・6 を同じ縮尺で（σ が大きさ、C が形）。10〜13 枚目（各手順）は付録へ。
- DE: 流れ・変異・Best CR・SHADE・L-SHADE の 5 枚。SHADE のカードの見出しを「Parameter control by a memory」、L-SHADE の図の縦軸名を Population size にし、背景の設計の選択肢の語と対応させた。交叉・選択・DE の実走・SHADE の記憶の実走・集団の大きさの比較は付録へ。Best CR のノートに CR の定義を足した（交叉のページが付録に移ったため）。
- 組み合わせ: 新 Ways of combining（ネイティブ図形、Talbi 2002 の low-level / high-level × relay / teamwork だけを使う）。HSES は high-level relay、PAP・EA4eig・RL-DAS は high-level teamwork、LSHADE-SPACMA・IMODE などの演算子・CoBiDE と EA4eig の固有ベクトル交叉は low-level teamwork。low-level relay は「No example in this talk」。下に二つの問い（Allocation / Cooperation）。配分の 5 枚の見出しを「Allocation: …」に。Fixed methods の内容（何を固定するか）は地図の Fixed の行に灰色で添え、Fixed methods のスライドは付録へ。
- 協調の新 3 枚: Cooperation: shared population（`shared_population`、`spacma.run_shared`）、Cooperation: eigen crossover（`eig_crossover`、`algos.de(eig=True)`）、Cooperation: handover between methods（`handover`、模式図）。
- LSHADE-SPACMA の最初のページのカードの 2 行目を「m, C From the best of all points」から「N Points, shrinking as in L-SHADE」に（共有の集団は協調のスライドで見せるので二度出さない）。EA4eig は 1 枚（`ea4_page("both")`: ルーレットと、成功回数と戻しの二つの式、戻しの例）にし、規則の模擬のページは付録へ。
- 新 Hard functions solved by combining（`hard_functions`、データは `figs/data/hard_functions.json`）。Results of the two combinations と同じ実行（`runs/20261013_145739_allmethods3_d10_quick`）の関数ごと・手法ごとに、20 回のうち最終誤差 1e-8 以下に届いた回数。列は f17・f20・f21（増えた関数）と f12・f4（落とした関数）。組み合わせが全部品を上回るセルに枠。
- Results of the two combinations のノートの誤りを直した: 「L-SHADE が解ける 4 番を解けなくなった」は、スライドの Solved の基準（20 回の半分以上で 1e-8 未満）では誤り（L-SHADE の f4 の中央値は 8.1e-8 で Solved に入らない）。基準で落とした関数は CMA-ES が解く f12。f4 は回数で見ると L-SHADE 5/20、LSHADE-SPACMA 0/20 で、Hard functions のスライドで示す。
- Summary の 3 ブロックを Design choices / Combining / Effects に（`summary_cols`: 三つの方向、配分と協調の小図、f17 と 2 部品対 4 部品）。
- Contents の説明: Background「Black-box optimization and design choices」、DE「New points from differences, and its improvements」、Combination「Allocation and cooperation among methods」。
- 付録: References の後に区切りのスライド（`s_appendix`）、移したスライドを元の順に。`APPENDIX` が立つと `sec()` は Contents を差し込まず、上部の目次は元の章を示す。付録の EA4eig の模擬のノートから次のスライドへの接続を外した。
- 文献（照合済み）: guo2015sps、auger2005、hansen2009bbob、talbi2002、guo2015eig、wang2014cobide。参考文献は 34 件で 1 枚 2 列のまま。参考文献のスライドに載らない引用があれば build_deck が報告する。
- check_figs.py の既定の一覧に新しい図と `cma_wheel("cs")`・`ea4_page("both")` を足した。

### 新しい実験の結果（自前の実装、図の注に条件）

- 固有ベクトル交叉（`figs/data/eig_crossover.json`）: Basic DE（DE/rand/1/bin、50 点、F 0.5）と、毎世代、集団の良い半分の共分散の固有ベクトルの座標で交叉する版。10 変数、2 万評価、7 回の中央値。回転楕円体（cond 1e4）: CR 0.1 で 2.5e2 → 1.2e-10、CR 0.9 で 1.8e-5 → 9.6e-11。Rastrigin（変数分離）: CR 0.1 で 7.1e-10 → 21、CR 0.9 で 23 → 36。参考に回転 Rastrigin では CR 0.1 で 31 → 22、CR 0.9 で 35 → 31（スライドには載せていない）。
- 集団の共有（`figs/data/shared_population.json`）: 60 点、半分を L-SHADE の試行点、半分を CMA-ES の標本に固定した組み合わせ。CMA-ES は標準の規則（rank-one と rank-μ、ステップ幅は CSA）で両方同じ、違いは m と C を「自分の標本の良い半分」から学ぶか「集団全体の良い半分」から学ぶかだけ。回転楕円体 10 変数 cond 1e4、1.5 万評価、7 回の中央値。C の形と谷のずれ（C^1/2 H C^1/2 の条件数、1 で一致）は約 3,800 評価で全体 4.3、自分だけ 120。約 7,600 評価で誤差は全体 3.4e-10、自分だけ 1.1e-3。σ は両方とも単調に小さくなり、発散しない（以前の簡略版の 1/5 則で谷で σ が大きくなる問題は、この実験では CSA を使って避けた）。
- 難しい関数（`figs/data/hard_functions.json`）: f17 は LSHADE-SPACMA 15/20、L-SHADE 0、CMA-ES 0。f18 は 5/20 対 0・0（スライドに列なし、ノートで）。f20 は 3/20 対 0・0。f21 は EA4eig 12/20、部品は CoBiDE 8・jSO 6・IDEbd 5・CMA-ES 3。落とした関数は f12（CMA-ES 20/20、LSHADE-SPACMA と EA4eig は 0）と f4（L-SHADE 5/20、LSHADE-SPACMA 0）。

### 2026-12-01 追記: 部品の手法の手順のページを本編に戻す（ユーザーの指示）

- ユーザーの指示: CMA-ES と DE の輪と各手順の説明は本編に残す（発表中に必要に応じて飛ばす）。
- CMA-ES: 輪 → 手順 4 枚（点の生成、平均、共分散、ステップ幅。前の版のまま）→ Covariance learning on an elongated valley。共分散とステップ幅をまとめた 1 枚（`cma_wheel("cs")`、`GEOM_CMA_TWO`、`_cma_cs_card`）は削除した。輪の 5 枚の画像は bed4437 のものに戻した（作り直すと描画の細部の揺れで画素が変わるため）。
- DE: 輪 → 変異 → 交叉 → 選択（付録から戻した、変更なし）→ Best CR → SHADE（Parameter control by a memory）→ L-SHADE（Population size の軸）。
- 付録は DE on many local minima、SHADE’s memory of CR、Fixed and shrinking populations、Fixed methods、EA4eig の模擬の 5 枚と区切り。区切りの副題を Further runs and details に。
- ノート: CMA-ES と DE の最初のページ、Contents（CMA-ES、DE）、Best CR を前の言い回しに戻した（CR の定義は交叉のページにあるので Best CR に足した一文を外した）。
- 本編 47 枚（References まで）、付録 6 枚（区切りを含む）、計 53 枚。
- ページ番号（2026-12-01、ユーザーの指示）: 右下を「n/47」の形に（分母は表紙から References までの本編の枚数、`build_deck.py` の `MAIN_TOTAL`）。付録の区切りと付録のスライドには番号を付けない。References は 34 件で番号と重なったので、行の間を 5 pt から 2 pt に詰めた（15 pt のまま）。

### 2026-12-01 追記: 背景の終わりを 2 枚に（ユーザーの指示）

- 7 枚目 Goal and problem（`goal_problem`、幾何は `figs.GP`）: Goal と Problem の二つのブロックだけにし、図を 2.05 → 2.8 in に。見出しと説明はスライドの文字。
- 8 枚目 Approaches in evolutionary computation（`approaches`、幾何は `figs.AP`）: 3 枚のカード。New components（1 世代の手順 ② の図、CMA-ES 2001・DE 1997）、Improved components（One design choice changed。① の親の選択 SPS 2015、パラメータ制御 SHADE 2013、集団の大きさ L-SHADE 2014、再スタート IPOP-CMA-ES 2005。小さな実走の図は設計の選択肢の図と共通の `_run_data` / `_run_icon`）、Combination of methods（太い縁の白いカード、Today’s topic、Rice の文献番号、旧 Approach の配分の棒）。番号の印は 6 枚目の 1 世代の手順と同じ。文献番号はカードの左から読む順に振る。
- Design choices of evolutionary algorithms は付録の先頭へ（Background の章、ページ番号なし）。参考文献の脚注を番号順に。
- Summary の 1 列目を Approaches / Three directions of research に、小図の 3 行目を Combination of methods に。
- Contents の Background の説明を Black-box optimization and approaches に。ノート（6〜9 枚目と最初の Contents）を、1 世代 → 目的と問題 → 研究の三つの方向 → 今日の話題の組み合わせ → BBOB の流れに。
- 本編 47 枚（1/47〜47/47）、付録は区切りと 6 枚、計 54 枚。

### 2026-12-01 追記: 8 枚目のカードの図を作り直し（ユーザーの指示）

- 指摘: 各カードの図が分かりにくく、後で出る図（SHADE の CR の記憶、L-SHADE の線、IPOP の実走、配分の棒）を借りていた。
- `approaches`（幾何は `figs.AP` と `_ap_layout`）: 3 枚のカードを同じ幅にし、どのカードも 6 枚目の世代 0 と同じ地形と同じ親の集団（灰色の 10 点）に、2 枚の小さな図を同じ位置で並べる。キャプションは図の下、例の行はその下（スライドの文字）。
  - New components「A new rule for new points」: 良い半分の点の正規分布（青い楕円と新しい点）と、2 点の差（黒い矢印、F = 0.5 で足した朱色の矢印、全員の新しい点）。例 CMA-ES 2001、DE 1997。
  - Improved components「One part of a rule improved」: 同じ DE の規則を同じ親と同じ乱数で 1 世代、F = 1.4（Fixed setting）と F = 0.5（Adapted setting）。親より良い点を塗り、悪い点を白抜きに。実際の計算で 2 of 10 better と 6 of 10 better。例は部品ごとに 1 行（Settings SHADE 2013、Population size L-SHADE 2014、Parents SPS 2015、Restart IPOP-CMA-ES 2005）。手順の番号の印はなくした。
  - Combination of methods（Today’s topic、Rice の番号）: 同じ親に二つの規則の新しい点を一緒に（青の標本と朱の差の点）、右に新しい点の割合の例の棒（60% / 40%、手法の色）。割合は例。
- 文献番号はカードの左から読む順。ノートを新しい図に合わせて書き直し（塗りの点が親より良い点、配分と協調の導入）。

### 2026-12-01 追記: 8 枚目の図を簡素に（ユーザーの指示）

- 親を 6 点（6 枚目の世代 0 の 10 点のうち `AP_PARENTS`）に減らし、地形に白い薄い覆い（alpha 0.4）をかけて色の印を目立たせた。各図で一つのことだけを示す。
- New components: 正規分布の楕円と青い新しい点 4 つ。差の規則は一つの作り方だけ（黒い差の矢印と、F = 0.5 で足した朱色の矢印、その先の新しい点 1 つ）。
- Improved components: 同じ三つの親の同じ作り方を F = 1.4（Fixed setting、良い谷を飛び越える）と F = 0.5（Adapted setting、最適解の近く）で計算。両方の新しい点が図の内側に入る親を探して選んだ（`AP_DE`、x_r1 = (0.61, −2.83)、F = 0.5 で (0.81, −0.85)、F = 1.4 で (1.18, 2.70)、最適解は (0.9, −0.6)）。塗り分けと点の数を削除。例は 2 行（SHADE 2013, L-SHADE 2014 / SPS 2015, IPOP-CMA-ES 2005）、改良する部分はノートで。
- Combination of methods: 楕円と青 3 点、朱 3 点だけ。割合の棒は数値なし、キャプションは Share of new points。
- カードの高さを中身に合わせた（`AP["FH"]` を見出し・図・キャプション・例 2 行から計算）。カード 2 は例の行が収まるよう少し広く（3.65 / 4.25 / 3.8 in）。
- BBOB の紹介（2026-12-01、ユーザーの指示）: 背景の 9 枚目から、組み合わせの章の Results of the two combinations の直後（40/47）へ移した。前後のノート（背景の Contents、Approaches、Strengths、Results、BBOB）のつなぎを直した。

### 2026-12-01 追記: 組み合わせの章を配分 → 手法ごとの深掘り（協調を含む）に（ユーザーの指示）

- 指摘: (a) 報酬と規則の 2 枚を縦に積んで 1 枚に。(b) Talbi の 2×2 の分類を見せたあと、章が別の分け方（配分・協調）で進むので分かりにくい。(c) 協調の工夫は手法ごとに違うので、各手法の部分で説明する。
- 26 枚目を橋渡しの Allocation and cooperation（ネイティブ図形）に。左の Allocation（Common to every combined method）は新しい点の割合の棒と Fixed / Learned、右の Cooperation（Different in each method）は LSHADE-SPACMA・EA4eig（それぞれのページで）と PAP・HSES・RL-DAS（手法の地図の名前の横で）。Talbi の Ways of combining は付録へ（引用番号は References の最後 [34]、`cite("talbi2002")` を References の前に）。
- 手法の地図（Allocation: fixed and learned methods）の灰色の注に協調を足した（PAP Separate populations, best points exchanged、HSES Stages, each from the previous population を点の左に、RL-DAS は自分の行 Switching を足して Learned switching, each state kept）。行の高さを 0.34 in に。Cooperation: handover between methods は付録へ。
- 報酬と規則を 1 枚に（`reward_rule`、Allocation: reward and operator choice）。上に 1 世代の新しい点の帯、その下に 3 つの報酬、その下に 3 つの規則（式は全文）。成功率のブロックから規則の行へ Rewards q_k の矢印。規則の上の成功率の小さな棒と UCB の Bonus の文字は外した（斜線は残し、ノートで説明）。図は内容幅で描き、文字は 18 pt。
- LSHADE-SPACMA: 最初のページ → 共有の集団のページ（見出しは LSHADE-SPACMA (Mohamed et al., 2017)、小見出し m and C from all points、実測と条件はそのまま）→ FCP の更新 → 配分の推移。EA4eig: 配分のページ → 固有ベクトル交叉のページ（見出しは EA4eig (Bujok & Kolenovský, 2022)、小見出し Eigen crossover in the DE components と [Guo & Yang, CoBiDE]）。
- 前後のノート（Contents、手法の地図、報酬と規則、LSHADE-SPACMA と EA4eig の最初のページ、付録の 2 枚）を新しい流れに。本編 45 枚、付録 9 枚。

### 2026-12-01 追記: 29 枚目を 3 列に、26 枚目の協調を小さな図に、31 枚目の分布を楕円に（ユーザーの指示）

- 29 枚目（`reward_rule`）: 左から New points（演算子ごとの帯を縦に 3 つ）→ Reward（Success rate・Survivors・Improvement を縦に）→ Operator choice（Probability matching・Adaptive pursuit・UCB bandit を縦に、棒の右に式）。新しい点から 3 つの報酬へは括弧の矢印、Success rate から 3 つの規則へは括弧の矢印（矢印の下のラベル「Success rates q_k」は 2026-12-04 にユーザーの指示で削除）。列の題は 1 行（New points）にして図の下の注を脚注から離した。
- 26 枚目: 協調の側を、手法ごとの小さな図（`coop_icons`: 共有の集団、固有ベクトル交叉、点のやり取り、段階の引き継ぎ、保存した状態）と名前、2 語までの句に（LSHADE-SPACMA Shared population、EA4eig Eigen crossover、PAP Exchange、HSES Handover、RL-DAS Saved states）。図の下の注の左端を `_fig_note_x` で指定できるようにした。
- 31 枚目（`spacma_page("intro")`）: CMA-ES の分布を点線から、白い縁取りのある実線の楕円（2 標準偏差）を点の上に描く形に。CMA-ES の標本 6 点は 1.6 標準偏差の内側から引き直し、輪郭の上に点が乗らないように。凡例も実線に。80 dpi と 110 dpi で楕円に見えることを確かめた。

### 2026-12-01 追記: 配布資料の点検と修正（ユーザーの指示「全て修正」）

- 図: Fig. 2・3・6 を配布資料の 1 段幅に合わせて描いた版に差し替えた（`handout_figs.py`、図中の文字は印刷で約 7 pt、行の説明は各行の上）。スライドの図は変えていない。
- **Fig. 6（FCP の推移）は BBOB の測定と同じ `core/optimizers/lshade_spacma.py` で描き直した**（`figs/data/spacma_fcp_full.json`）。忠実な実装では、細長い谷で FCP が 1 万回の評価までに下限 0.2 へ下がり、解き終わる（約 1.25 万回）まで戻らない。Rastrigin では前半 0.35〜0.5、2 万回のあたりで 0.8 近く、終盤に 0.2。**スライド 34 枚目（簡略版 `spacma.py`、1/5 則）と原稿の「谷の形を学んだあとは L-SHADE に戻る」は、この結果と食い違う**（未修正）。
- Table 2 は Table 6 と同じ 7 回（seed 0〜6）で測り直した（`figs/data/de_tuning_7runs.json`）。スライドの `de_tuning.json` は 5 回のまま。
- SHADE の記憶の実験に条件と数値を足した。重みを等しくした比較のため `algos.shade` に `weighted`（既定 True で従来どおり）を足した。
- Table 7 の Best と Worst の同着の規則をキャプションに（誤差 1e-8 未満は 1e-8、同着は全員に数える、全員同着の関数は除く。`hard_functions` と同じ run で再計算して一致を確認）。
- Table 7・8 の「IDEbd」は実際には `EA4eig-Simpl`（Biedrzycki の最終的な簡略版）なので IDEbd‡ と注記した。CMA-ES は「再スタートなし」ではなく、最良点から小さいステップ幅で始め直す版なので本文を直した。
- 4 部品と 2 部品の EA4eig の比較（9 対 2）は Mann–Whitney の U 検定（α=0.05）、有意差なし 13。2 部品の版は IDEbd の不具合を残している（`EA4eigJsoIdebdOptimizer` の既定）ことを本文に書いた。
- 8 ページに収めるため、本文の行送りを 0.95 に、参考文献を `\scriptsize` にした。

### 2026-12-03 追記: 8 枚目のカードの中身（ユーザーの指示）

- New components: 同じ地形と同じ 6 つの親の上に 2×2 の小さな図（正規分布 CMA-ES、2 点の差 DE、自分と群れの最良点に引かれる速度 PSO、二つの親の箱の中の子 GA の blend crossover）。図の下は手法名と年と文献番号だけ（スライドの文字、CMA-ES 2001 [n] など）。PSO と GA の印は Okabe–Ito の赤紫 #CC79A7（ES の青、DE の朱、組み合わせの灰の意味を崩さない第三の色）、名前は黒。REFS に kennedy1995、holland1975（脚注が 1 行に収まるよう出版社だけ）。
- Improved components: 名前の列をやめ、図そのものを「既存の手法の改良」に。pycma の実走（親 (−2.58, −2.22) から、seed 2）で、左 CMA-ES（1 世代 6 点、σ 0.5）は最適解の隣の局所解で止まり、右 Improved CMA-ES（IPOP の考え、24 点・σ 1.5 で始め直す、[Auger & Hansen]）は最適解へ。白い丸が出発点、線が平均の道、右には左の道を薄く残す。20 回中、6 点は 0 回、24 点は 20 回最適解に届く。SHADE・L-SHADE・SPS などの例はノートへ。
- Combination of methods: Today’s topic の文字を外し、副題を Several rules in one run に。太い縁と Rice の番号は残す。
- SPS は本編で引用しなくなったので、Talbi と同じく References の前に cite して参考文献のスライドに残す。
- 配布資料の 1 章の新しい部品の例に PSO と GA を足した（文献 2 件を追加、8 ページのまま）。

### 2026-12-03 追記: レビューの指摘 14 項目と追加 2 項目の修正（ユーザーの指示）

- 39 枚目: 見出しを Functions solved and lost by combining に（Hard を外した。f12 は 3 群目、f4 は 1 群目で難しい群ではない）。注の 3 行目を「Frame where the combination beats every component, tint where any run reached it」に（淡い塗りは `hard_functions` で 1 回以上届いたセル、色は手法の色）。ノートに f21 の LSHADE-SPACMA の 2 回（部品 4 回と 3 回）と f12 の CMA-ES の強みが消えることを足した。
- 37 枚目（`combo_results`）: 列の小見出しを More is better / More is better / Fewer is better / Lower is better に。24 関数は 1 行目の注へ（BBOB 24 functions）。ノートに EA4eig の組で CMA-ES 単独が良い理由。差は f6・f8・f9・f10・f12・f13（CMA-ES 11〜20 回、EA4eig 0〜5 回）。`ea4eig_share.py`（`core/optimizers/ea4eig.py` に 1 行のログを足して実行、BBOB instance 1、10 変数、25,000 回、seed 0〜19、手元の計算機）で、EA4eig がこれらの関数で CMA-ES の部品に回した評価は 9〜13%（`figs/data/ea4eig_cma_share.json`）。短い予算で詰め切れないという理由は推測とノートに明記。37・39 のノートの「再スタートのない素の版」を配布資料と同じ「止まると最良の点から小さなステップ幅で始め直す版、IPOP の再スタートはない」に直した。
- 22 枚目（`shade_wheel`）: 輪の下を Repeated every generation に（⑤ の記憶の更新は世代に 1 回）。
- 26・28 枚目（追加 A を含む）: Learned の定義を Allocation changed during the run / changed during the run に（RL-DAS は方策を実行前に学ぶが、配分は実行中に変わる）。29・30 枚目のノートの「学ぶ手法」も「実行中に配分を変える手法」に。
- 41 枚目: 注を 3 行に（Rank among 17 variants / 15 non-empty subsets of the four components / All four with only eigen crossover, and with none）。配布資料 517 行と同じ内訳。
- 29 枚目（`reward_rule`）: 値はもとから図と整合していた（DE 1 は 10 点中 5 点が改善で 0.50 と 5、DE 2 は 10 点中 3 点、ES は 4 点中 1 点）。改善した点のいちばん小さい丸が改善しなかった点と同じ大きさで数えにくかったので、改善した点の半径を必ず大きく（0.075 + 0.11√(g/2)、改善しない点は 0.045）。ノートに Survivors は置き換えで生き残った点＝改善した点であることを足した。
- 25 枚目: BBOB の 2 行の注と見出しの COCO の引用を外し、ノートに残した。COCO は References の前に cite して参考文献に残す。ノートに 1 世代の点の数の理由（谷は CMA-ES の章の実走 12 点と 480 回にそろえた DE 20 点、局所解は pycma の既定 6 点と付録の DE の実行 30 点）。
- 用語（8）: 手法全体は method、組み合わせた手法の中の手法は component、配分の単位は operator。30 枚目の列名 Algorithm → Method、付録 handover の Each algorithm’s own state → Each method’s own state、26 枚目の棒の下を Share of new points of each operator にして注で operator を定義（a way to make new points, such as a whole method or a DE variant）。30 枚目の注のセミコロンも外して 3 行に。配布資料の Table 4・5 も method に。
- 地形の名前（9）: Elongated in a diagonal direction を Elongated valley に統一（figs.py、handout_figs.py、`figs/data/*.json` のキー）。ノートと原稿の「斜め方向に細長い地形」も「斜めに細長い谷」に。
- 44 枚目: 1 枚目のカードの文を「Combined DE operators, not whole methods, in CEC winners after 2022」に。ノートと原稿にその傾向。42 枚目のチップは CMA-ES の青と DE の朱で既に見分けられるのでそのまま。
- 7 枚目（`goal_problem`）: 谷の分布と点、Diagonal steps を左と同じ濃い色 #2F3A45 の太字に（灰色の意味はノートになく、使えないものに見えた）。
- 8 枚目: 組み合わせのカードの引用を Rice から Talbi 2002 に。Rice はノートで触れ、参考文献に残す（References の前に cite）。配布資料の 1 章の文も Talbi と Rice の違いを書く形に。
- 14 枚目: ノートに「カードの式は減衰係数を省いた簡略版」と明記（係数の話はもとからあった）。
- 12 枚目: Old m を + の左上に（va bottom、+ の上 0.22）。枠と + から離した。
- 27 枚目（`split_flow`）: 手順の番号を図の左上の丸の印（`_badge`、#4A4A4A）に、キャプションから数字を外した。
- 32 枚目: 縦軸を 10⁰・10²・10⁴ と 10⁻¹⁵…10⁰ に、横軸に 0 を入れた（配布資料の Fig. 5 も同じ図）。
- 36 枚目: 右の棒グラフにも左と同じ縦軸と目盛り。2 枚の間を 1.15 in に。
- 34 枚目: 見出しを LSHADE-SPACMA (Mohamed et al., 2017) に固定し、Allocation over a run を小見出しに。32・34・36 の小見出しを `subhead()`（名前 subhead）にして、上下中央揃えで動かさない。`center.py` は小見出しの下から本文を中央に置く。
- 42 枚目: 注のコロンとセミコロンを外した。IMODE の正式名はノートへ（概観には正式名を書かない規約）。RDEx の年（競技会 2025、論文 2026 の arXiv）を 30・42 のノートと原稿の想定質問に。
- 付録 SHADE’s memory: 凡例の点を 1 つに。
- 参考文献の番号: Talbi が 9、COCO が 34、Rice が 35、SPS が 36（右の列の最後が長いとページ番号に重なるので短い SPS を最後に）。

### 2026-12-03 追記 2: 続けての 5 点（ユーザーの承認済みの指示）

- 44 枚目: 1 枚目のカードの文を前の「Combination of methods, next to new and improved components」に戻した。CEC の傾向はノートと原稿だけに、「2022 年より後の優勝手法は一つの DE（2024 年 L-SRTDE）か DE の演算子の組み合わせ（2025 年 RDEx）で、CMA-ES のような手法をまるごと組み合わせた手法は勝っていない」の形で。42 枚目のノートと原稿の「組み合わせる対象は DE の演算子に移った」も同じ形に直した。
- 36 枚目のノートと原稿: 「Best CR のスライドと同じ条件」を「近い条件で、F を 0.5 に固定して」に。21 枚目は CR ごとに最良の F の 5 回の中央値、36 枚目は F 0.5 の 7 回の中央値で値が違う（Rastrigin の CR 0.1 は 10⁻¹² と 10⁻¹⁰、谷の CR 0.1 は 162 と 252）ことを添えた。
- 29 枚目（`reward_rule`）: UCB の式を k* = argmax q̂_k + c √(ln t / n_k) に（C と N は共分散と集団の大きさと重なる）。値は変えないよう c = 0.35√2（前の C = 0.35 と √(2 ln N) と同じ）。ノートに t と c の意味、「C は共分散とは別」の断りは削除。配布資料の式 (12) と記号表と Table 4 のキャプションも c と t に。
- 33 枚目（`spacma_page("fcp")`）: Total gain → Total improvement（2 行、1 行ではカードにかかる）、FCP update by the gains → FCP update by the improvements、Δ の説明を Improvement by L-SHADE / CMA-ES に。配布資料の記号表の gains も improvements に。
- 30・42 枚目: EBOwithCMAR の DE-like のチップを HSES の Sampling per variable と同じ中立の灰色（TINT_DARK、文字 INK）に。配布資料の表は色分けがないので変更なし。

### 2026-12-04 追記: 結果の章の並べ替え（ユーザーの指示「p39 の内容は 5 章で説明したいので、p41 の後に持ってきて。また p37 と p38 は入れ替えて」）

- 本編の順: … EA4eig の協調 → BBOB benchmark（37）→ Results of the two combinations（38）→ Contents（5 章、39）→ Two of EA4eig’s components versus all four（40）→ Functions solved and lost by combining（41、上部の目次は Effects of combining）→ CEC winners（42）。本編は 45 枚のまま。
- 5 章の Contents の説明を Components removed, solved and lost functions, CEC winners に。最初と 4 章・5 章の Contents のノート、EA4eig の協調・BBOB・Results・Biedrzycki・Functions solved and lost のノートのつなぎを新しい順に（Functions solved and lost は「前の章の Results of the two combinations と同じ実行」と書く）。
- 発表原稿の節の順と番号、時間の表（Combination 24–38 で約 16.1 分、Effects of combining 39–42 で約 4.1 分）を合わせた。配布資料はスライドの順に依存しないので変えていない。
