# SAGE Overleaf LaTeX Package Guide

This folder (and `/media/volume/Sirui/jianqi/SAGE/SAGE_Overleaf_Paper.zip`) is ready to upload directly to **Overleaf** (`New Project -> Upload Project`).

## Included Versions
1. **`main.tex` (English Paper / Technical Report — Default)**
   - **Overleaf Compiler**: `pdfLaTeX` (Overleaf's default compiler — compiles out-of-the-box on first click!)
   - **Main document**: Set `Main document` to `main.tex` in Overleaf Menu.
2. **`main_zh.tex` (中文叙事总报告)**
   - **Overleaf Compiler**: Switch `Menu -> Compiler -> XeLaTeX` and `Menu -> Main document -> main_zh.tex`.

## Self-Contained Vector Figures (Zero External Image Dependencies)
All diagrams and empirical plots are native `TikZ` / `PGFPlots` vector graphics that render automatically during LaTeX compilation:
- `figures/fig_overview.tex` — Conceptual overview of Counterfactual `DataTree` & All-Action Tree-PPO
- `figures/fig_crossover.tex` — Low-cost over-asking cure ($\lambda=0.05$) & High-cost algorithmic crossover ($\lambda \in \{0.05, 0.20, 0.50\}$)
- `figures/fig_dynamics.tex` — DPO unbounded margin runaway vs. IPO stability & Round-2 On-Policy Tree evolution
