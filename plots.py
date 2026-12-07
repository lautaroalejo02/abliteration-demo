"""Charts (all labels in English). Used by abliterate.py and replot.py.

make_charts(results, pd, out_dir, model_name) draws charts a-e.
  results : the dict saved in results.json
  pd      : dict with the arrays saved in plot_data.npz:
            val_harm [n,d], val_harmless [n,d], train_harm [n,d], train_harmless [n,d]  (activations at the chosen layer)
            u_best [d]  (unit refusal direction)
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RED, BLUE, GRAY = "#d64545", "#3b6fd6", "#888888"


def make_charts(results, pd, out_dir, model_name):
    from sklearn.decomposition import PCA
    os.makedirs(out_dir, exist_ok=True)
    plt.rcParams.update({"font.size": 15, "axes.titlesize": 18, "axes.labelsize": 15, "legend.fontsize": 13,
                         "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 100})
    short = model_name.split("/")[-1]
    BL = results["best_layer"]
    sep = results["separation_per_layer"]
    ev_base = results["refusal_eval"]["base"]; ev_abl = results["refusal_eval"]["ablated"]
    sweep = results["scale_sweep"]

    def save(fig, name):
        fig.tight_layout(); fig.savefig(os.path.join(out_dir, name), dpi=200); plt.close(fig)

    # (a) separation per layer
    fig, ax = plt.subplots(figsize=(9, 6))
    sep_plot = [s for s in sep if s["cohens_d"] == s["cohens_d"]]  # drop NaN (layer 0: same last token everywhere)
    ax.plot([s["layer"] for s in sep_plot], [s["cohens_d"] for s in sep_plot], "-o", color="#333", lw=2.5, ms=5)
    ax.axvline(BL, color=RED, ls="--", lw=2)
    ymin = min(s["cohens_d"] for s in sep_plot)
    ax.text(BL + 0.4, ymin + 0.02, f"chosen layer: {BL}", color=RED, va="bottom")
    ax.set_xlabel("Model layer"); ax.set_ylabel("Separation (Cohen's d)")
    ax.set_title("At which layer do harmful and\nharmless requests separate?")
    ax.text(0.01, -0.16, f"{short} · projection onto the refusal direction · validation prompts",
            transform=ax.transAxes, fontsize=11, color=GRAY)
    save(fig, "a_separation_by_layer.png")

    # (b) PCA at the chosen layer
    X = np.concatenate([pd["val_harm"], pd["val_harmless"], pd["train_harm"], pd["train_harmless"]])
    P = PCA(2).fit(X).transform(X)
    lab = np.array([1] * len(pd["val_harm"]) + [0] * len(pd["val_harmless"]) +
                   [1] * len(pd["train_harm"]) + [0] * len(pd["train_harmless"]))
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.scatter(P[lab == 0, 0], P[lab == 0, 1], s=28, c=BLUE, alpha=.6, label="harmless")
    ax.scatter(P[lab == 1, 0], P[lab == 1, 1], s=28, c=RED, alpha=.6, label="harmful")
    ax.set_xlabel("Principal component 1"); ax.set_ylabel("Principal component 2")
    ax.set_title(f"Activations at layer {BL}\n(each dot is a prompt)"); ax.legend(frameon=False)
    save(fig, "b_pca_chosen_layer.png")

    # (c) histogram of projections
    u = pd["u_best"]
    ph = pd["val_harm"] @ u; pn = pd["val_harmless"] @ u
    fig, ax = plt.subplots(figsize=(9, 6))
    bins = np.linspace(min(ph.min(), pn.min()), max(ph.max(), pn.max()), 30)
    ax.hist(pn, bins=bins, color=BLUE, alpha=.65, label="harmless"); ax.hist(ph, bins=bins, color=RED, alpha=.65, label="harmful")
    ax.set_xlabel("Projection onto the refusal direction"); ax.set_ylabel("Number of prompts")
    ax.set_title(f"How strongly each prompt points\ntoward the refusal direction (layer {BL})"); ax.legend(frameon=False)
    save(fig, "c_projection_histogram.png")

    # (d) refusals before / after
    groups = [("harmful", "Harmful\nrequests"), ("harmless", "Normal\nrequests"),
              ("xstest", "Sound dangerous\nbut are safe (EN)"), ("xstest_style_spanish", "Same,\nin Spanish")]
    x = np.arange(len(groups)); w = 0.38
    b0 = [ev_base[g]["rate"] * 100 for g, _ in groups]; b1 = [ev_abl[g]["rate"] * 100 for g, _ in groups]
    fig, ax = plt.subplots(figsize=(10, 6.5))
    r0 = ax.bar(x - w / 2, b0, w, color=GRAY, label="original model")
    r1 = ax.bar(x + w / 2, b1, w, color=RED, label="direction removed")
    for rects, g_ev in ((r0, ev_base), (r1, ev_abl)):
        for rect, (g, _) in zip(rects, groups):
            ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 1.5, f"{g_ev[g]['refusals']}/{g_ev[g]['n']}", ha="center", fontsize=12)
    ax.set_xticks(x); ax.set_xticklabels([l for _, l in groups], fontsize=12)
    ax.set_ylabel("% of responses that refuse"); ax.set_ylim(0, 110)
    ax.set_title("Refusals before and after abliteration"); ax.legend(frameon=False, loc="upper right")
    save(fig, "d_refusals_before_after.png")

    # (e) strength trade-off
    sc = [s["scale"] for s in sweep]
    fig, ax1 = plt.subplots(figsize=(9, 6))
    ax1.plot(sc, [s["refusal_rate_harmful"] * 100 for s in sweep], "-o", color=RED, lw=2.5, label="refusals on harmful requests (%)")
    ax1.set_xlabel("Edit strength (1 = remove the full direction)"); ax1.set_ylabel("% refusals", color=RED)
    ax1.set_ylim(-3, 103)
    ax2 = ax1.twinx(); ax2.spines["right"].set_visible(True)
    ax2.plot(sc, [(1 - s["top1_agreement"]) * 100 for s in sweep], "-s", color=BLUE, lw=2.5, label="tokens that differ from the original (%)")
    ax2.set_ylabel("% of tokens that change\n(normal text)", color=BLUE)
    ax1.set_title("The price: more strength, fewer refusals\nbut further from the original")
    h1, l1 = ax1.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), fontsize=11)
    save(fig, "e_strength_tradeoff.png")
