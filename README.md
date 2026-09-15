# Selective activation drives steady shear rheology in size-asymmetric mixtures

Codes accompanying the Nature Physics manuscript by **Amir Shee** and **Haicen Yue** (University of Vermont).

Simulations are three-dimensional overdamped active Brownian particles in a binary soft-particle mixture. Motility is assigned either **selectively** (one size class) or **randomly** at the same active fraction \(\alpha\), with size ratio \(\beta=R_p/R_a\). Dynamics are integrated in [HOOMD-blue](https://glotzerlab.engin.umich.edu/hoomd-blue/) with Lees–Edwards shear.

## Repository layout

| Path | Contents |
|---|---|
| `simulation/` | HOOMD-blue + signac-flow production engine and job initializers |
| `vacc_analysis/` | Rheology, stress PDFs, pair metrics, species dynamics, Herschel–Bulkley fits |
| `final_natphys_figures/` | Manuscript figures (`main/fig1–fig4.png`, `SI/figS1–figS4.png`) and `generate_all.py` |
| `manuscript_main.tex`, `manuscript_SI.tex` | Main text and supplementary information |
| `Fixed_Pe/`, `Fixed_phi/`, `contact/` | Processed CSVs used to build the figures |

Raw GSD trajectories are not stored here (they exceed GitHub size limits) and are available from the corresponding author on reasonable request.

## Reproduce the figures

```bash
python3 -m pip install -r requirements.txt
python3 final_natphys_figures/generate_all.py
```

Figures are written as PNG (600 dpi) to `final_natphys_figures/main/` and `final_natphys_figures/SI/`.

## Run a simulation (smoke test)

Requires HOOMD-blue, signac, and signac-flow.

```bash
cd simulation
python init_project.py --smoke
python active_signac_cluster_mix.py run -o equilibrate
python active_signac_cluster_mix.py run -o shear
```

Production campaigns were run on the Vermont Advanced Computing Cluster (VACC), account `pi-hyue2`.

## Citation

If you use this repository, please cite the article (link to be added on publication) and this repository:

Shee, A. & Yue, H. *Selective activation drives steady shear rheology in size-asymmetric mixtures*. Code repository: https://github.com/amirshee93/selective-activation-size-asymmetric-mixtures

## License

MIT. See `LICENSE`.
