"""Reproduce the test summaries and Figures 2 and 3 from the archived data."""

from pathlib import Path
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.ticker import PercentFormatter, StrMethodFormatter
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "build" / "paper"


def evaluate(size):
    run = ROOT / "results" / f"windows_{size}"
    data = ROOT / "data" / f"windows_{size}"
    config = json.loads((run / "configuracion.json").read_text(encoding="utf8"))
    for filename, digest in config["fuentes_sha256"].items():
        if hashlib.sha256((data / filename).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed dataset file: {data / filename}")
    reference = pd.read_csv(data / "test.csv").set_index("ventana_id").etiqueta.sort_index()
    summary = pd.read_csv(run / "comparacion_test.csv", index_col="modelo")
    matrices = {}
    for model in ["TCN", "Transformer", "LSTM", "RNN"]:
        folder = run / "test" / model
        normalized = []
        scores = []
        for seed in config["final_seeds"]:
            suffix = f"{model}_seed{seed}.csv"
            predictions = pd.read_csv(folder / f"predicciones_test_{suffix}").set_index("ventana_id").sort_index()
            assert predictions.y_real.equals(reference)
            predicted = predictions.y_predicha
            counts = confusion_matrix(reference, predicted, labels=[0, 1, 2])
            saved = pd.read_csv(folder / f"matriz_test_{suffix}", index_col=0)
            np.testing.assert_array_equal(counts, saved.to_numpy())
            normalized.append(100 * counts / counts.sum(axis=1, keepdims=True))
            scores.append([f1_score(reference, predicted, average="macro"),
                           accuracy_score(reference, predicted),
                           balanced_accuracy_score(reference, predicted)])
        matrices[model] = np.mean(normalized, axis=0)
        f1, accuracy, balanced = np.mean(scores, axis=0)
        std = np.std(scores, axis=0, ddof=1)[0]
        np.testing.assert_allclose([f1, std, accuracy, balanced], summary.loc[model])
        print(f"{size} {model}: macro-F1 {f1:.3%}, sample SD {std:.3%}")
    return matrices


def acceleration():
    data = pd.read_csv(ROOT / "data/vibraciones_representativas_sensor_1.csv").sort_values("indice_muestra")
    groups = list(data.groupby("intervalo_seleccionado", sort=False))
    start, end, upper = 4000, 13500, 14800
    assert data.indice_muestra.between(0, upper).all()
    fig, panels = plt.subplots(
        3, 2, figsize=(15, 9), sharex="col", sharey="row",
        gridspec_kw={"width_ratios": [start, upper - end], "wspace": .033},
    )
    fig.subplots_adjust(left=.106, right=.985, bottom=.115, top=.865, hspace=.17)
    for (left, right), axis, color in zip(panels, "xyz", ["#2563eb", "#d97706", "#059669"]):
        for _, group in groups:
            idx = group.indice_muestra
            assert idx.max() < start or idx.min() > end
            panel = left if idx.max() < start else right
            panel.plot(idx, group["acceleration_" + axis], color=color, lw=.7)
        left.set_ylabel(f"{axis.upper()} acceleration\n(m/s²)", fontsize=17)
        left.spines["right"].set_visible(False)
        right.spines["left"].set_visible(False)
        right.tick_params(axis="y", left=False, labelleft=False)
        for panel, edge in ((left, 1), (right, 0)):
            panel.tick_params(labelsize=15)
            panel.grid(alpha=.2)
            panel.plot([edge, edge], [0, 1], transform=panel.transAxes, clip_on=False,
                       marker=[(-.6, -1), (.6, 1)], markersize=8, markeredgewidth=1,
                       color="#333333", linestyle="none")
    panels[-1, 0].set(xlim=(0, start), xticks=[0, 1000, 2000, 3000, start])
    panels[-1, 1].set(xlim=(end, upper), xticks=[end, 14000, 14500])
    for panel in panels[-1]:
        panel.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    panels[-1, 0].get_xticklabels()[-1].set_ha("right")
    panels[-1, 1].get_xticklabels()[0].set_ha("left")
    fig.suptitle(f"Sensor 1 acceleration during selected vibration intervals\n"
                 f"{len(data):,} readings across {len(groups)} intervals", y=.984, fontsize=23)
    fig.supxlabel(f"Original sample index (axis break from {start:,} to {end:,})", y=.022, fontsize=18)
    fig.savefig(OUTPUT / "fig2_filtered_acceleration.png", dpi=300)
    plt.close(fig)


def confusion_panels(matrices):
    plt.rcParams.update({"font.family":"DejaVu Sans","svg.fonttype":"none","font.size":10,"text.color":"#172536","axes.labelcolor":"#172536","xtick.color":"#172536","ytick.color":"#172536"})
    fig, axes = plt.subplots(2,2,figsize=(8.1,6.55))
    fig.subplots_adjust(left=.172,right=.887,bottom=.114,top=.935,wspace=.105,hspace=.26)
    labels = ["Low","Intermediate","High"]
    for i,(ax,(model,pct)) in enumerate(zip(axes.flat,matrices.items())):
        mesh = ax.pcolormesh(np.arange(4),np.arange(4),pct,cmap="Blues",norm=Normalize(0,100),edgecolors="white",linewidth=1.05)
        ax.invert_yaxis()
        ax.set_title(f"({chr(97+i)}) {model}",fontsize=13,weight="bold",pad=7)
        ax.set_xticks([.5,1.5,2.5],labels)
        ax.set_yticks([.5,1.5,2.5],labels)
        ax.tick_params(length=0,pad=5,labelsize=10,labelleft=i%2==0,labelbottom=i>=2)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for r,c in np.ndindex(pct.shape):
            v=pct[r,c]
            ax.text(c+.5,r+.5,f"{v:.1f}%",ha="center",va="center",fontsize=12.2,
                    color="white" if v>=60 else "#0a233d",weight="bold" if r==c else "normal")
    bar = fig.colorbar(mesh,cax=fig.add_axes([.911,.114,.017,.821]),ticks=range(0,101,20),format=PercentFormatter(100,0))
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0,pad=4,labelsize=9.2)
    fig.text(.5295,.026,"Predicted variability",ha="center",weight="medium",fontsize=12)
    fig.text(.024,.5245,"True variability",rotation=90,va="center",ha="center",weight="medium",fontsize=12)
    fig.savefig(OUTPUT / "fig3_confusion_matrices_24.png", dpi=600, bbox_inches="tight", pad_inches=.09)
    plt.close(fig)


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    evaluate(12)
    main_matrices = evaluate(24)
    acceleration()
    confusion_panels(main_matrices)
