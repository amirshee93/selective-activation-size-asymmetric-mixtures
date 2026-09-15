# VACC analysis (corrected rheology + supporting dynamics)

Copied to `~/Jamming/Active_Passive_Mixtures/analysis_support/` and into the
campaign directories. Backups of overwritten scripts are `*.bak_20260915b`.

## Bugs fixed
- **Fixed_Density** flow curves, PDFs, fluctuations (Main Fig. 2 / S1 / S2):
  used `<|P_xy|>` and log-KDE of folded stress. Now `|⟨P_xy⟩|` and signed
  `σ = −P_xy` with linear KDE.
- **Fixed_Size_Ratio** PDFs/fluctuations: same abs-fold / log-KDE bug.
- Old contact script filtered `sp.number_ratio` (matches nothing), ignored
  PBC, double-counted neighbors, and used GSD diameter=1.

## New analyses (support the manuscript claims)
- `species_dynamics.py`: Lees-Edwards **nonaffine MSD**, self-overlap **Q(t)**,
  and Falk–Langer **D²_min** for active/passive and large/small classes.
  Tests “small motile particles break cages”.
- `pair_metrics.py`: size-recast **Z**, Morse **contact load**, overlaps, and
  **g_LL / g_SS / g_LS**. Tests structure (even in ln β) vs force load.
- `viscosity_hb.py`: full HB `(σ_Y, K, n)` and `η = σ/γ̇` from flow-curve CSVs.
  Failed fits are NaN, never a 1e-5 floor.

Re-run deploy: `bash deploy_and_submit.sh` on VACC from this directory.
