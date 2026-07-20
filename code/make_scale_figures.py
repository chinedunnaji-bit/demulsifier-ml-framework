"""
Figures for the scale-up study. Reads results/scale_results.json and
results/oof_predictions.npz produced by scale_experiment.py. All plotted values
are real computed results; nothing is illustrative or hand-drawn.

  fig3_scaling_parity.png : GP out-of-fold predicted vs measured, one panel per
                            dataset, with R2/RMSE annotated (the scaling story).
  fig4_calibration.png    : GP reliability curves (observed vs expected interval
                            coverage) for all datasets; diagonal = perfect.
  fig5_ablation.png       : (a) feature-set ablation R2 per dataset (bars);
                            (b) GP R2 vs number of descriptors (CMC set).
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = "../results"
r = json.load(open(f"{RES}/scale_results.json"))
npz = np.load(f"{RES}/oof_predictions.npz")
datasets = list(r["datasets"].keys())
SHORT = {d: d.split(" (")[0] for d in datasets}
COL = {datasets[0]: "#0072B2", datasets[1]: "#D55E00", datasets[2]: "#009E73"}

# ---------------------------------------------------------------- fig3: parity panels
fig, axes = plt.subplots(1, len(datasets), figsize=(4.2 * len(datasets), 4.0))
if len(datasets) == 1:
    axes = [axes]
for ax, d in zip(axes, datasets):
    y = npz[f"{d}|y"]; mu = npz[f"{d}|mu"]
    gp = r["datasets"][d]["cv_descriptors"]["GaussianProcess"]
    ax.scatter(y, mu, s=12, alpha=0.5, color=COL[d], edgecolor="none")
    lo, hi = min(y.min(), mu.min()), max(y.max(), mu.max())
    ax.plot([lo, hi], [lo, hi], "k--", lw=1)
    ax.set_title(f"{SHORT[d]}  (n={r['datasets'][d]['n']})", fontsize=11)
    ax.set_xlabel("Measured"); ax.set_ylabel("GP predicted (out-of-fold)")
    ax.text(0.05, 0.92, f"R$^2$={gp['R2']}\nRMSE={gp['RMSE']}\n$\\rho$={gp['Spearman']}",
            transform=ax.transAxes, va="top", fontsize=10,
            bbox=dict(boxstyle="round", fc="white", ec="0.7", alpha=0.9))
fig.suptitle("Gaussian-process accuracy scales across three public molecular datasets",
             fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig(f"{RES}/fig3_scaling_parity.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------- fig4: calibration
fig, ax = plt.subplots(figsize=(5.2, 5.0))
ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect calibration")
for d in datasets:
    cal = r["datasets"][d]["gp_calibration"]
    # recompute curve from stored oof (keeps figure independent of json rounding)
    y = npz[f"{d}|y"]; mu = npz[f"{d}|mu"]; sd = npz[f"{d}|sd"]
    z = np.abs((y - mu) / np.maximum(sd, 1e-9))
    from scipy.stats import norm
    q = np.linspace(0.05, 0.95, 19)
    obs = [np.mean(z <= norm.ppf(0.5 + qq / 2)) for qq in q]
    ax.plot(q, obs, "-o", ms=3, color=COL[d],
            label=f"{SHORT[d]} (ECE={cal['expected_calibration_error']})")
ax.set_xlabel("Expected coverage of central interval")
ax.set_ylabel("Observed coverage")
ax.set_title("GP uncertainty calibration (out-of-fold)")
ax.legend(fontsize=9, loc="lower right")
ax.set_xlim(0, 1); ax.set_ylim(0, 1)
fig.tight_layout()
fig.savefig(f"{RES}/fig4_calibration.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------- fig5: ablations
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.2))
feat_sets = ["descriptors(15)", "morgan(2048)", "both"]
xpos = np.arange(len(datasets)); w = 0.25
for i, fs in enumerate(feat_sets):
    vals = [r["datasets"][d]["ablation_feature_sets"][fs]["R2"] for d in datasets]
    a1.bar(xpos + (i - 1) * w, vals, w, label=fs)
a1.set_xticks(xpos); a1.set_xticklabels([SHORT[d] for d in datasets], fontsize=9)
a1.set_ylabel("R$^2$ (5-fold CV, RandomForest)")
a1.set_title("(a) Feature-set ablation")
a1.legend(fontsize=9); a1.axhline(0, color="k", lw=0.6)

for d in datasets:
    swp = r["datasets"][d]["ablation_descriptor_count"]["r2_by_n_descriptors"]
    ks = sorted(int(k) for k in swp)
    a2.plot(ks, [swp[str(k)] for k in ks], "-o", ms=4, color=COL[d], label=SHORT[d])
a2.set_xlabel("Number of descriptors (RF-importance ranked)")
a2.set_ylabel("R$^2$ (5-fold CV, GP)")
a2.set_title("(b) Descriptor-count sweep")
a2.legend(fontsize=9)
fig.tight_layout()
fig.savefig(f"{RES}/fig5_ablation.png", dpi=150)
plt.close(fig)

print("Wrote fig3_scaling_parity.png, fig4_calibration.png, fig5_ablation.png")
