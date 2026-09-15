import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter


plt.rcParams['text.usetex'] = True
plt.rcParams['font.family'] = 'Helvetica'
plt.rcParams['xtick.direction'] = 'in'
plt.rcParams['ytick.direction'] = 'in'
fontsize = 20
labelsize = 16
point_size = 50

# Base radius
R0 = 0.5

def RA(alpha, beta, R0=R0):
    return R0 / (alpha + (1 - alpha) * beta**3)**(1/3)

def compute_pdi(alpha, beta):
    RA0 = RA(alpha, beta)
    RB = RA0 * np.sqrt(2)
    RC = beta * RA0
    RD = RC * np.sqrt(2)
    fractions = np.array([alpha/2, alpha/2, (1-alpha)/2, (1-alpha)/2])
    radii = np.array([RA0, RB, RC, RD])
    mean_R = np.sum(fractions * radii)
    mean_R2 = np.sum(fractions * radii**2)
    return mean_R2 / mean_R**2

# Create grid over alpha (x-axis) and beta (y-axis) in log scale
alphas = np.linspace(0.025, 0.975, 1001)
betas = np.logspace(np.log10(0.45), np.log10(2.2), 1001)
PDI = np.zeros((len(alphas), len(betas)))

for i, a in enumerate(alphas):
    for j, b in enumerate(betas):
        PDI[i, j] = compute_pdi(a, b)

fig = plt.figure(figsize=(6, 4))
ax = plt.subplot2grid((1, 1), (0, 0))
fig.subplots_adjust(left=0.12, right=0.95,
                    bottom=0.15, top=0.92,
                    wspace=0.35, hspace=0.35)

contour = ax.contourf(alphas, betas, PDI.T, levels=50, cmap='YlOrRd')

ax.set_xlabel(r'$\alpha = N_a/N$', fontsize=fontsize)
ax.set_ylabel(r'$\beta = R_p/R_a$', fontsize=fontsize)
ax.set_yscale('log')

# Major ticks at 0.5, 1.0, 2.0
major_ticks = [0.5, 1.0, 2.0]
ax.set_yticks(major_ticks)
ax.set_yticklabels(['$0.5$', '$1.0$', '$2.0$'])

# Minor ticks at intervals of 0.1
minor_ticks = [round(x, 1) for x in np.arange(0.5, 2.01, 0.1) if round(x, 1) not in major_ticks]
ax.set_yticks(minor_ticks, minor=True)
ax.yaxis.set_minor_formatter(NullFormatter())
#cbar = fig.colorbar(contour, ax=ax, label=r'$\mathrm{PDI}$')

ax.tick_params(axis='both', which='both',
                labelsize=labelsize, direction='in',
                top=False, right=False)

# Colorbar with coolwarm and custom label size
cbar = fig.colorbar(contour, ax=ax)
cbar.set_label(r'$\mathrm{PDI}$', fontsize=fontsize)   # Increase PDI label size
cbar.ax.tick_params(labelsize=labelsize)


# Custom x-ticks
ax.set_xticks([0.1, 0.3, 0.5, 0.7, 0.9])
ax.set_xticklabels(['$0.1$', '$0.3$', '$0.5$', '$0.7$', '$0.9$'], fontsize=labelsize)


#ax.text(-0.15, 1.02, r"$\textbf{b}$",
#         transform=ax.transAxes,
#         fontsize=fontsize, fontweight='bold')





# --- mark and annotate the point (α,β) = (0.1, 0.5) ---
alpha_mark = 0.1
beta_mark  = 0.5

# draw a hollow circle with a thick edge
ax.scatter(alpha_mark,
           beta_mark,
           marker='*',
           s=100,                          # marker size
           facecolors='maroon',              # hollow
           edgecolors='black',             # border color
           linewidths=1,
           zorder=5)


# --- mark and annotate the point (α,β) = (0.9, 2.0) ---
alpha_mark = 0.9
beta_mark  = 2.0

# draw a hollow circle with a thick edge
ax.scatter(alpha_mark,
           beta_mark,
           marker='*',
           s=100,                          # marker size
           facecolors='green',              # hollow
           edgecolors='black',             # border color
           linewidths=1,
           zorder=5)


# --- mark and annotate the point (α,β) = (0.9, 0.5) ---
alpha_mark = 0.9
beta_mark  = 0.5

# draw a hollow circle with a thick edge
ax.scatter(alpha_mark,
           beta_mark,
           marker='o',
           s=50,                          # marker size
           facecolors='maroon',              # hollow
           edgecolors='black',             # border color
           linewidths=1,
           zorder=5)


# --- mark and annotate the point (α,β) = (0.1, 2.0) ---
alpha_mark = 0.1
beta_mark  = 2.0

# draw a hollow circle with a thick edge
ax.scatter(alpha_mark,
           beta_mark,
           marker='o',
           s=50,                          # marker size
           facecolors='green',              # hollow
           edgecolors='black',             # border color
           linewidths=1,
           zorder=5)



# --- mark and annotate the point (α,β) = (0.5, 0.5) ---
alpha_mark = 0.5
beta_mark  = 0.5

# draw a hollow circle with a thick edge
ax.scatter(alpha_mark,
           beta_mark,
           marker='^',
           s=50,                          # marker size
           facecolors='maroon',              # hollow
           edgecolors='black',             # border color
           linewidths=1,
           zorder=5)


# --- mark and annotate the point (α,β) = (0.5, 2.0) ---
alpha_mark = 0.5
beta_mark  = 2.0

# draw a hollow circle with a thick edge
ax.scatter(alpha_mark,
           beta_mark,
           marker='^',
           s=50,                          # marker size
           facecolors='green',              # hollow
           edgecolors='black',             # border color
           linewidths=1,
           zorder=5)




plt.savefig('PDI.pdf', dpi=600)
plt.savefig('PDI.tif', dpi=600)

plt.show()
