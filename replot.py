"""Redraw the English charts from results.json + plot_data.npz, without loading a model."""
import sys, json, os, numpy as np
from plots import make_charts
out = sys.argv[1] if len(sys.argv) > 1 else "results"
r = json.load(open(os.path.join(out, "results.json"))); pd = dict(np.load(os.path.join(out, "plot_data.npz")))
make_charts(r, pd, os.path.join(out, "charts_en"), r["model"]); print("ok ->", os.path.join(out, "charts_en"))
