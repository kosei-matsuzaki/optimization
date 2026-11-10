# Slide design rules for the 2026-12-04 deck

`build_deck.py` and `figs.py` implement these rules. Each rule names its source.

| Rule | Value in this deck | Source |
|---|---|---|
| Headline is a full-sentence claim, left-aligned, at most 2 lines, same position on every slide | Arial bold 30 pt, top-left | Alley, Assertion–Evidence Instruction Set; Naegle 2021 Rule 3; Harvard slide checklist #3 |
| Visual evidence under the headline instead of bullet lists; short phrases only | figure / diagram / at most 4 phrases, each at most 2 lines | AE Instruction Set 5.3; Kosslyn et al. 2012 (four chunks); Mayer redundancy principle |
| One idea per slide; nothing that is not discussed | 1 headline, at most about 6 elements | Naegle 2021 Rules 1, 4, 7 |
| Sans-serif type with a fixed size scale | body 22 pt, secondary at least 18 pt, references 14–15 pt | AE Instruction Set (28 / 18–24 pt); Harvard #10–12; Kosslyn (at least 20 pt) |
| No italics or ALL CAPS; emphasis by bold | — | Naegle Rule 7; Kosslyn (discriminability) |
| No decoration that carries no meaning: no shadows, gradients, title rules, or edge bars | one flat tinted rounded box type, no border | Tufte, *The Cognitive Style of PowerPoint*; Rougier et al. 2014 Rule 8; Kosslyn (informative change) |
| Colour-blind-safe colours with fixed meaning | ES = #0072B2, DE = #D55E00, hybrids = gray; text #1A1A1A / #595959 | Okabe–Ito; Wong 2011 (*Nature Methods*); Harvard #15 |
| Contrast | text at least 4.5:1; vermillion (3.9:1) is used only bold or at 20 pt or more (large-text rule, 3:1) | WCAG 2.2 |
| Figures redrawn for slides, with direct labels instead of legends | figure text at least 18 pt at slide size | Rougier et al. 2014 Rule 3; Mayer spatial contiguity |
| Data source and conditions sit under the evidence at a fixed position | 16 pt, gray | Kosslyn (relevance); repo `.claude/slide_design_notes.md` Part 4 §1 |
| Sections marked by a repeated roadmap that highlights the current part | 4 parts, C1–C4 | AE Instruction Set Steps 2 and 4; Harvard #2 |
| Pace | about 1 slide per minute; 22 content slides for 25 minutes | Naegle Rule 2; Harvard #1 |

Main sources:

- Naegle, PLOS Comput Biol 2021: https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1009554
- Alley, Assertion–Evidence Instruction Set: https://www.assertion-evidence.com/
- Kosslyn et al., Front. Psychol. 2012: https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2012.00230/full
- Rougier et al., PLOS Comput Biol 2014: https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1003833
- Harvard slide checklist: https://hsph.harvard.edu/research/health-communication/resources/slide-checklist/
- WCAG 2.2: https://www.w3.org/TR/WCAG22/
