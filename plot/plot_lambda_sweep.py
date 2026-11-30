#!/usr/bin/env python
"""Plot Spearman's |rho| (combined OT distance vs. accuracy) vs. lambda, one panel per dataset,
for the interpolated embedding (1 - lambda) * z_loc + lambda * z_im, one line per location
embedding (GeoCLIP, SatCLIP, Geodesic). Reads
results/lambda_sensitivity_analysis/combined_distance_correlation_stats_all_datasets.csv."""

import pandas as pd
import matplotlib.pyplot as plt

from trend_common import EMBEDDING_COLORS

DATASETS = ["geoyfcc_image", "geoyfcc_text", "fmow_wilds", "geode"]
DATASET_TITLES = {"fmow_wilds": "FMoW", "geode": "GeoDE", "geoyfcc_image": "GeoYFCC-Image", "geoyfcc_text": "GeoYFCC-Text"}
LOCATION_EMBEDDING_TYPES = ["geoclip", "satclip", "geodesic"]
LEGEND_LABELS = {"geoclip": "GeoCLIP", "satclip": "SatCLIP", "geodesic": "geodesic"}
FONT_LABEL, FONT_TITLE, FONT_TICK, FONT_LEGEND = 11, 9.5, 8, 10.5
plt.rcParams["mathtext.fontset"] = "stix"

df = pd.read_csv("results/lambda_sensitivity_analysis/combined_distance_correlation_stats_all_datasets.csv")
df = df[df["distance_type"] == "combined_ot"]

fig, axes = plt.subplots(1, len(DATASETS), figsize=(7.2, 2.05))
fig.subplots_adjust(wspace=0.32, top=0.78, bottom=0.2, left=0.075, right=0.99)

for ax, dataset in zip(axes, DATASETS):
    sub = df[df["dataset_name"] == dataset]
    for location in LOCATION_EMBEDDING_TYPES:
        line = sub[sub["location_embedding"] == location].sort_values("lambda_visual")
        ax.plot(line["lambda_visual"], line["abs_spearman_rho"], marker="o", markersize=2.2,
                 linewidth=1.3, color=EMBEDDING_COLORS[location], label=LEGEND_LABELS[location])
    ax.set_title(DATASET_TITLES[dataset], fontsize=FONT_TITLE, pad=4)
    ax.set_xlabel(r"$\lambda$", fontsize=FONT_LABEL, labelpad=4)
    ax.set_xlim(-0.04, 1.04)
    ax.set_xticks([0, 0.5, 1.0])
    ax.set_xticklabels(["0", "0.5", "1"], fontsize=FONT_TICK)
    ax.tick_params(axis="y", labelsize=FONT_TICK, pad=1.5)
    ax.tick_params(axis="x", pad=2)
    ax.margins(y=0.12)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", linewidth=0.4, alpha=0.35)
    ax.set_axisbelow(True)

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.53, 1.05), ncol=3, fontsize=FONT_LEGEND,
           frameon=False, handlelength=2.2, columnspacing=2.8, handletextpad=0.6)
fig.supylabel(r"$|\rho|$", fontsize=FONT_LABEL, x=0.005)

fig.savefig("plot/plots/lambda_sweep_all_datasets.png", bbox_inches="tight", pad_inches=0.03, dpi=300)
print("Saved plot to plot/plots/lambda_sweep_all_datasets.png")
