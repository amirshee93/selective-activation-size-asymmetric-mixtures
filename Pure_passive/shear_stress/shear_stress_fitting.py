#!/usr/bin/env python3
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
import sys
import os

# --------------------------------------
# 1) Locate and load the CSV file
# --------------------------------------
#
# Edit this path if your CSV lives somewhere else:
csv_path = "data/stress_phi_0.64_beta_0.50.csv"

if not os.path.isfile(csv_path):
    print(f"Error: cannot find CSV at '{csv_path}'")
    sys.exit(1)

# Assume the CSV has a header line: "gamma_dot,shear_stress"
#   and two numeric columns thereafter.
# Use genfromtxt to skip the header and load both columns as floats.
data = np.genfromtxt(csv_path, delimiter=",", skip_header=1)
if data.ndim != 2 or data.shape[1] < 2:
    print("Error: expected at least two columns (gamma_dot, shear_stress) in the CSV.")
    sys.exit(1)

gamma_dot    = data[:, 0]
shear_stress = data[:, 1]

# --------------------------------------
# 2) Define the Herschel–Bulkley model
# --------------------------------------
def herschel_bulkley_model(gdot, sigma_y, k, n):
    return sigma_y + k * gdot**n

# --------------------------------------
# 3) Fit (σ_y, k, n) to (gamma_dot, shear_stress)
# --------------------------------------
# Initial guess: σ_y=0.1, k=1.0, n=0.5
p0 = [0.1, 1.0, 0.5]

# Boundaries: σ_y ≥ 0, k ≥ 0, 0 ≤ n ≤ 1
lower_bounds = [0.0, 0.0, 0.0]
upper_bounds = [np.inf, np.inf, 1.0]

try:
    popt, pcov = curve_fit(
        herschel_bulkley_model,
        gamma_dot,
        shear_stress,
        p0=p0,
        bounds=(lower_bounds, upper_bounds),
        maxfev=10_000
    )
except RuntimeError as e:
    print("Error: curve_fit did not converge.")
    print("  ", e)
    sys.exit(1)

sigma_y_fit, k_fit, n_fit = popt

# Calculate standard errors of the fitted parameters
perr = np.sqrt(np.diag(pcov))
sigma_y_err, k_err, n_err = perr

# If yield-error > 10% of σ_y (or σ_y ≤ 0), set σ_y = 1e-6
if sigma_y_fit <= 0 or (sigma_y_err / sigma_y_fit) > 0.20:
    sigma_y_fit = 1e-6

# Compute goodness-of-fit metrics (still using original popt for predictions)
model_pred   = herschel_bulkley_model(gamma_dot, popt[0], popt[1], popt[2])
residuals    = shear_stress - model_pred
ss_res       = np.sum(residuals**2)
ss_tot       = np.sum((shear_stress - np.mean(shear_stress))**2)
r_squared    = 1 - (ss_res / ss_tot)
rmse         = np.sqrt(np.mean(residuals**2))

print("Fitted parameters:")
print(f"  σ_y = {sigma_y_fit:.5e} ± {sigma_y_err:.5e}")
print(f"  k   = {k_fit:.5e} ± {k_err:.5e}")
print(f"  n   = {n_fit:.5f} ± {n_err:.5f}")
print()
print("Fit quality:")
print(f"  R²   = {r_squared:.5f}")
print(f"  RMSE = {rmse:.5e}")

# --------------------------------------
# 4) Generate a smooth curve for plotting
# --------------------------------------
gamma_min = np.min(gamma_dot[gamma_dot > 0])
gamma_max = np.max(gamma_dot)
gamma_fit = np.logspace(np.log10(gamma_min), np.log10(gamma_max), 200)

# Use the possibly overridden σ_y for the plotted fit
stress_fit = herschel_bulkley_model(gamma_fit, sigma_y_fit, k_fit, n_fit)

# --------------------------------------
# 5) Plot raw data + fitted curve (log–log)
# --------------------------------------
plt.figure(figsize=(6, 5))
plt.scatter(gamma_dot, shear_stress, color="tab:blue", s=30, label="Data")
plt.plot(gamma_fit, stress_fit, color="tab:orange", linestyle="--", linewidth=1.5, label="HB Fit")

plt.xscale("log")
plt.yscale("log")
plt.xlabel(r"Shear rate $\dot\gamma$")
plt.ylabel(r"Shear stress $\sigma$")
plt.title("Herschel–Bulkley Fit")
plt.legend()
plt.grid(which="both", ls=":", color="gray", alpha=0.5)
plt.tight_layout()
plt.show()
