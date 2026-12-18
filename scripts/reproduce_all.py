#!/usr/bin/env python3
"""Reproduce all 15 manuscript figures (Main Figs. 1–4, Extended Data Figs. 1–3, SI Figs. S1–S8).

Usage:
    python3 scripts/reproduce_all.py                      # writes PNGs/PDFs to reproduced_figures/
    python3 scripts/reproduce_all.py --only edfig3_final  # run a single script
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / "scripts"

TARGETS = [
    ("fig1_final", "main", "fig1_final.png"),
    ("fig2_final", "main", "fig2_final.png"),
    ("fig3_final", "main", "fig3_final.png"),
    ("fig4_final", "main", "fig4_final.png"),
    ("edfig1_final", "extended_data", "edfig1_final.png"),
    ("edfig2_final", "extended_data", "edfig2_final.png"),
    ("edfig3_final", "extended_data", "edfig3_final.png"),
    ("figS1", "supplementary", "figS1.png"),
    ("figS2", "supplementary", "figS2.png"),
    ("figS3", "supplementary", "figS3.png"),
    ("figS4", "supplementary", "figS4.png"),
    ("figS5", "supplementary", "figS5.png"),
    ("figS6", "supplementary", "figS6.png"),
    ("figS7", "supplementary", "figS7.png"),
    ("figS8", "supplementary", "figS8.png"),
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(REPO / "reproduced_figures"), help="Output directory")
    ap.add_argument("--only", nargs="*", help="Subset of script stems to run (e.g. fig4_final edfig3_final)")
    args = ap.parse_args()

    out_root = Path(args.out)
    selected = TARGETS if not args.only else [t for t in TARGETS if t[0] in set(args.only)]
    if not selected:
        raise SystemExit(f"No matching targets for --only={args.only}")

    with tempfile.TemporaryDirectory(prefix="selact_repro_") as tmp:
        tmp_path = Path(tmp)
        for stem, subdir, png_name in selected:
            script = SCRIPTS / f"{stem}.py"
            print(f"Running {script.relative_to(REPO)} ...", flush=True)
            subprocess.run([sys.executable, str(script)], cwd=str(tmp_path), check=True)
            dest_dir = out_root / subdir
            dest_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(tmp_path / png_name, dest_dir / png_name)
            pdf_path = tmp_path / png_name.replace(".png", ".pdf")
            if pdf_path.exists():
                shutil.copy2(pdf_path, dest_dir / pdf_path.name)

    print(f"Done. Reproduced {len(selected)} figure(s) in {out_root}")


if __name__ == "__main__":
    main()
