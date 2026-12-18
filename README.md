# Selective activation drives steady shear rheology in size-asymmetric mixtures

Simulation scripts, analysis code, curated source datasets, and figure reproduction scripts for:

> **Selective activation drives steady shear rheology in size-asymmetric mixtures**  
> **Amir Shee**$^{1,2}$ and **Haicen Yue**$^{1}$  
> $^1$ Department of Physics, University of Vermont, Burlington, VT 05405, USA  
> $^2$ Present address: The Institute of Mathematical Sciences, CIT Campus, Taramani, Chennai 600113, India

## Overview

Using three-dimensional overdamped Brownian dynamics simulations (HOOMD-blue) of sheared, dense binary mixtures of active and passive harmonic-repulsive spheres (truncated-shifted Morse potential, $\lambda_{\mathrm{M}} = 0.01$), we compare **conjugate mixtures** with identical particle sizes, packing fraction $\phi$, and active fraction $\alpha$ that differ only in whether the large or small size class self-propels.

- **Equal propulsion force ($f_L/f_S = 1$):** Driving the large particles that form the load-bearing contact backbone preserves a yield stress, whereas driving the small particles (mostly rattlers) fluidizes the mixture.
- **Stokes drag at fixed swim speed ($f_L/f_S = 2$):** Scaling propulsion force with particle radius inverts the yield–flow ordering: large-active mixtures flow while small-active conjugates yield.
- **Local load-bearing balance ($\Theta$):** Across all three friction conventions ($f_L/f_S = 1/2, 1, 2$), the yield–flow boundary is organized by how strongly active propulsion loads the force-bearing contact backbone relative to the rattler pores.
- **Companion master-curve collapse (Extended Data Fig. 3):** All-active and passive mixtures collapse parameter-free onto the companion polydisperse yield-stress master curve ($\Delta\phi_G = \Delta\phi_J = 0.0347$ at $\mathrm{Pe}=10$), while selectively activated conjugate branches split systematically in onset shift ($s = -0.016$ for large-active vs. $s = -0.003$ for small-active at $\beta=2$).

## Repository Layout

```
├── simulations/                 # HOOMD-blue simulation & partial-stress scripts
│   ├── active_signac_cluster_mix.py   # Signac/HOOMD-blue 3D binary-mixture shear simulation
│   ├── init_project.py                # Signac state-point initialization
│   └── partial_shear_stress.py        # Species-resolved virial shear-stress decomposition
├── analysis/                    # Quantitative analysis & fitting scripts
│   ├── companion_collapse/            # Companion master-curve collapse & branch-shift fits
│   │   ├── analysis.py                # Master curve, Hill Pe_eff inversion, state table builder
│   │   ├── shifts.py                  # Bootstrap member-shift fits (300 resamples)
│   │   └── branch.py                  # Branch-level single-shift & linear-in-Lambda fits
│   ├── theta.py                       # Pre-shear local force-balance metric Theta (Fig. 4f)
│   ├── phig.py                        # Density-boundary scaling fit (Supplementary Fig. S5)
│   └── boot_S5.py                     # Bootstrap confidence band for Supplementary Fig. S5
├── scripts/                     # Self-contained reproduction scripts for all 15 figures
│   ├── common/                        # Shared loaders (gen_r4.py, sidata.py) and style (oldstyle.py)
│   ├── fig1_final.py – fig4_final.py  # Main-text Figures 1–4
│   ├── edfig1_final.py – edfig3_final.py  # Extended Data Figures 1–3
│   ├── figS1.py – figS8.py            # Supplementary Figures S1–S8
│   └── reproduce_all.py               # Run all (or selected) figure scripts
├── figures/                     # Published-resolution manuscript PNGs
│   ├── main/                          # fig1_final.png – fig4_final.png
│   ├── extended_data/                 # edfig1_final.png – edfig3_final.png
│   └── supplementary/                 # figS1.png – figS8.png
└── data/                        # Curated processed source datasets (CSV, JSON, NPZ)
    ├── Fixed_phi/                     # phi=0.69 (alpha, beta) grid: flow curves, stress PDFs, partial stress
    ├── Fixed_Pe/                      # Pe=10 density & protocol scans (selective, random, active, passive)
    ├── Pe_Scan/                       # Pe=8–12 scan at phi=0.69
    ├── stokes/                        # Stokes-drag conventions (fixed v0, fixed Pe_i), snapshots, stress PDFs
    ├── finite_size/                   # N=8,000 and N=27,000 finite-size scaling flow curves
    ├── vacc_analysis/cluster_data/    # Pair coordination/load, Q6 bond order, D^2_min, HB fits
    ├── mechanism/                     # Selective vs. random mechanism metrics
    ├── partial_stress/                # Species stress-partition summary table (Extended Data Fig. 2)
    ├── companion_collapse_v61/        # Companion master-curve refit tables & branch shifts (ED Fig. 3)
    ├── sheared_architecture/          # Sheared contact-backbone & kappa-scan tables (Fig. 4f, Fig. S8)
    ├── fig1_tiles/                    # Pre-rendered 3D backbone/propulsion configuration tiles (Fig. 1)
    └── boot_S5.npz                    # Bootstrap boundary confidence band (Fig. S5)
```

## Figure-to-Code & Data Map

| Manuscript Figure | Script | Primary Source Data |
|---|---|---|
| **Fig. 1** | `scripts/fig1_final.py` | `data/fig1_tiles/`, `data/Fixed_phi/shear_stress/`, `data/stokes/` |
| **Fig. 2** | `scripts/fig2_final.py` | `data/Fixed_phi/shear_stress/`, `data/Fixed_phi/shear_stress_pdfs/`, `data/stokes/snapshots/` |
| **Fig. 3** | `scripts/fig3_final.py` | `data/Fixed_Pe/`, `data/mechanism/m3_all.csv` |
| **Fig. 4** | `scripts/fig4_final.py` | `data/Fixed_phi/shear_stress/`, `data/stokes/`, `data/sheared_architecture/theta_snapshots.json` |
| **Extended Data Fig. 1** | `scripts/edfig1_final.py` | `data/Fixed_phi/shear_stress/`, `data/Fixed_phi/shear_stress_pdfs/` |
| **Extended Data Fig. 2** | `scripts/edfig2_final.py` | `data/Fixed_phi/partial_stress/`, `data/partial_stress/edfig2_data.csv` |
| **Extended Data Fig. 3** | `scripts/edfig3_final.py` | `data/companion_collapse_v61/`, `data/Fixed_phi/`, `data/Fixed_Pe/`, `data/stokes/` |
| **Supplementary Fig. S1** | `scripts/figS1.py` | `data/Fixed_phi/shear_stress_pdfs/` |
| **Supplementary Fig. S2** | `scripts/figS2.py` | `data/Fixed_Pe/shear_stress/`, `data/Fixed_Pe/shear_stress_pdfs/` |
| **Supplementary Fig. S3** | `scripts/figS3.py` | `data/vacc_analysis/cluster_data/fnr/` |
| **Supplementary Fig. S4** | `scripts/figS4.py` | `data/Fixed_phi/`, `data/vacc_analysis/cluster_data/` |
| **Supplementary Fig. S5** | `scripts/figS5.py` | `data/Fixed_Pe/`, `data/Pe_Scan/flow_mean.csv`, `data/boot_S5.npz` |
| **Supplementary Fig. S6** | `scripts/figS6.py` | `data/Fixed_phi/`, `data/Fixed_Pe/`, `data/finite_size/` |
| **Supplementary Fig. S7** | `scripts/figS7.py` | `data/Fixed_phi/shear_stress/`, `data/Fixed_phi/partial_stress/`, `data/Fixed_Pe/` |
| **Supplementary Fig. S8** | `scripts/figS8.py` | `data/sheared_architecture/` |

## Reproducing the Figures

Install the Python dependencies (Python $\ge 3.10$):

```bash
python3 -m pip install -r requirements.txt
```

Reproduce all 15 figures into `reproduced_figures/`:

```bash
python3 scripts/reproduce_all.py
```

Or reproduce a subset of figures (for example, Fig. 4 and Extended Data Fig. 3):

```bash
python3 scripts/reproduce_all.py --only fig4_final edfig3_final
```

To run the HOOMD-blue simulations in `simulations/`, install `hoomd` (v4+) and `signac` / `signac-flow`.

## License

MIT License. See `LICENSE`.
