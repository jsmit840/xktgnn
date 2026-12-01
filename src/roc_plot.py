import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

# ROC curves of several models on one set of axes, shared by
# assistments/assistments_test.py, junyi/junyi_test.py, ednet/ednet_test.py
# and xktsim/xktsim_test.py. Each caller passes the same (scores, labels) its
# compute_auc ranks, so every curve's area is the AUC that script reports.
# matplotlib is imported at module load so that a missing install fails at
# launch rather than after every model has been evaluated.

# Long test splits have millions of instances; the curve is thinned to at
# most this many of its distinct thresholds before plotting. The legend's AUC
# is the caller's exact one, not the area under the thinned curve.
MAX_POINTS = 2000

MODEL_LABELS = {
    "answer": "Answer model",
    "gkt": "GKT",
    "dkt": "DKT+",
    "saint": "SAINT+",
    "prod-gt": "prod-gt (oracle)",
}


def roc_curve(scores, labels, max_points=MAX_POINTS):
    """(fpr, tpr) lists of the ROC curve of `scores` as a predictor of binary
    `labels`, from (0, 0) to (1, 1), or None when either class is empty.

    There is one point per distinct score -- the last position of each run
    of tied scores -- so a tie moves the curve diagonally, which is the area
    compute_auc's averaged tie ranks integrate."""
    scores = scores.reshape(-1).double()
    labels = labels.reshape(-1).bool()
    n_pos = int(labels.sum())
    n_neg = labels.numel() - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    #end if

    order = scores.argsort(descending=True)
    scores = scores[order]
    labels = labels[order]
    tps = labels.cumsum(0).double()
    fps = (~labels).cumsum(0).double()

    last = torch.ones_like(labels)
    last[:-1] = scores[1:] != scores[:-1]
    idx = last.nonzero().squeeze(-1)
    if idx.numel() > max_points:
        # linspace keeps both ends, so the curve still reaches (1, 1).
        idx = idx[torch.linspace(0, idx.numel() - 1, max_points).round().long()]
    #end if

    fpr = [0.0] + (fps[idx] / n_neg).tolist()
    tpr = [0.0] + (tps[idx] / n_pos).tolist()
    return fpr, tpr
#end roc_curve


def suffixed(path, suffix):
    """`path` with `suffix` inserted before its extension."""
    root, ext = os.path.splitext(path)
    return f"{root}{suffix}{ext}"
#end suffixed


def plot_roc_curves(curves, path, title):
    """curves: (model name, scores, labels, auc) per model, drawn on one set
    of axes with the chance diagonal and saved to `path` (format from its
    extension)."""
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", linewidth=1, label="chance")
    for name, scores, labels, auc in curves:
        curve = roc_curve(scores, labels)
        if curve is None:
            print(f"ROC: skipping '{name}', whose labels are all one class.", flush=True)
            continue
        #end if
        fpr, tpr = curve
        ax.plot(fpr, tpr, linewidth=1.5, label=f"{MODEL_LABELS.get(name, name)} (AUC {auc:.4f})")
    #end for

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(title)
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)

    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    #end if
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote ROC curves to {path}", flush=True)
#end plot_roc_curves
