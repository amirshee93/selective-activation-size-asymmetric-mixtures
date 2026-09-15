# HOOMD-blue simulations

Overdamped active Brownian particles in a four-species (A, B active; C, D passive)
Morse mixture, with Lees–Edwards shear. Radii follow the manuscript:

\[
R_A = R_0/[\alpha+(1-\alpha)\beta^3]^{1/3},\quad
R_B=\sqrt{2}\,R_A,\quad
R_C=\beta R_A,\quad
R_D=\sqrt{2}\,R_C,
\]

with \(R_0=0.5\), \(\alpha=\) `number_ratio`, \(\beta=\) `size_ratio`.
Morse interactions are truncated at \(r_{\mathrm{cut}}=r_0\) (purely repulsive).
Mobility is size-independent (\(\mu=1\)). Rotational diffusion uses the base
diameter \(a_0=2R_0\), and \(\mathrm{Pe}=v_0/(a_0 D_r)=10\).

State-point keys match the VACC campaigns:

| key | meaning |
|---|---|
| `phi` | packing fraction |
| `number_ratio` | active fraction \(\alpha\) |
| `size_ratio` | \(\beta=R_p/R_a\) |
| `shear` | \(\log_{10}\dot\gamma\) |
| `Pe` | Péclet number (10) |
| `N` | particle number (1000) |
| `dt` | timestep (0.01) |
| `kT` | \(10^{-4}\) |
| `idx` | replica index (0–4) |

## Selective activation

```bash
python init_project.py          # write initial.gsd jobs
python active_signac_cluster_mix.py run -o equilibrate
python active_signac_cluster_mix.py run -o shear
```

On a cluster with signac-flow:

```bash
python active_signac_cluster_mix.py submit -o equilibrate
python active_signac_cluster_mix.py submit -o shear
```

## Random activation

The comparison protocol at the same \(\alpha\) assigns motility uniformly at
random, independent of radius. Use `init_random.py` (eight type names
`set{1,2}_{small,big}_{active,passive}`) and the same HOOMD engine after
mapping those types onto Morse diameters. Analysis in `../vacc_analysis`
already distinguishes the two protocols from the GSD type table.
