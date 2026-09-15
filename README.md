# Selective activation drives steady shear rheology in size-asymmetric mixtures

Plotting code, figure PNGs, and the processed CSVs used to generate the four main-text figures and four SI figures.

**Amir Shee** and **Haicen Yue**, University of Vermont.

## Layout

```
final_natphys_figures/
  generate_all.py     # plotting script
  main/fig1.png–fig4.png
  SI/figS1.png–figS4.png
Fixed_phi/            # flow curves and stress PDFs (Fig. 2, S1)
Fixed_Pe/             # selective vs random / density scan (Fig. 3, 4, S2–S4)
contact/              # size-recast coordination (Fig. S3)
vacc_analysis/cluster_data/   # contact load, viscosity, D²_min (Fig. S3, S4)
```

## Reproduce the figures

```bash
python3 -m pip install -r requirements.txt
python3 final_natphys_figures/generate_all.py
```

PNG output is written to `final_natphys_figures/main/` and `final_natphys_figures/SI/`.

## License

MIT. See `LICENSE`.
