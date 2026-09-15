# Nature Physics figure set

Generated from CSVs already on this Mac (`Fixed_phi/`, `Fixed_Pe/`, `contact/`).

## main/
| File | Content |
|---|---|
| `fig1_pdi` | PDI-preserving swaps of Systems I–III |
| `fig2` | PDFs, flow, σ_Y cuts, glass/fluid map, swap asymmetry A |
| `fig3` | Selective vs random (PDF, flow, Δσ) at φ=0.68 and 0.69 |
| `fig4` | Density: σ(β) dome, σ_Y map, φ_J collapse, failed φ_L collapse |

## SI/ (no repeats of main panels)
| File | Why it is not in the main text |
|---|---|
| `figS1` | Near-monodisperse (β=0.96) PDFs and flow vs α |
| `figS2` | Full S_σ and K_σ maps (main Fig. 2e has only the S_σ=0.5 contour) |
| `figS3` | Selective vs purely passive vs fully active at φ=0.69 |
| `figS4` | Size-recast coordination (negative control) |
| `figS5` | Size-recast Q6 (negative control) |
| `figS6` | Failed collapses vs PDI and φ_a (φ_L is main Fig. 4d) |
| `figS7` | Selective flow at φ=0.68 vs 0.69 |

Dropped as redundant with the main figures: old S4 (φ=0.68 protocol PDFs/flow), old S5–S6 (sel vs rand already in Fig. 3), old S9 φ_L panel (Fig. 4d).

Captions: `../manuscript_SI.tex`

Re-run: `python3 generate_all.py`
