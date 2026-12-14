"""
OliveSmart - Enhanced Phase 7 Reporting
=========================================
Generates professional-grade PDF reports, comparison charts, and per-model graphs.

Structure:
  1. generate_all_graphs()   - produces 6+ PNG files
  2. generate_phase7_reports() - produces PDF with cover, summary, per-model sections
"""

import json
import math
import textwrap
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from fpdf import FPDF

import config
from src.logger import get_logger

logger = get_logger("olivesmart")

# ─────────────────────────────────────────────────────────────────────────────
# Colour palette
# ─────────────────────────────────────────────────────────────────────────────
PALETTE = {
    "Baseline_GlobalMean":    "#aaaaaa",
    "Baseline_CountryMean":   "#78909c",
    "Baseline_Persistence_y1":"#546e7a",
    "Baseline_Persistence_y2":"#37474f",
    "Baseline":               "#aaaaaa",
    "Ridge":                  "#4e9af1",
    "RandomForest":           "#2ecc71",
    "XGBoost":                "#e67e22",
    "MLP_adam":               "#9b59b6",
    "MLP_adamw":              "#c0392b",
    "MLP_sgd":                "#1abc9c",
}
DEFAULT_COLOR = "#607d8b"

MODEL_DESCRIPTIONS = {
    "Baseline_GlobalMean": (
        "Baseline 1 : predit la moyenne globale du rendement calculee uniquement sur Train."
    ),
    "Baseline_CountryMean": (
        "Baseline 2 : predit la moyenne historique par pays calculee uniquement sur Train."
    ),
    "Baseline_Persistence_y1": (
        "Baseline 3 (persistance t-1) : predit directement le rendement historique de la campagne precedente (y1 / lag1)."
    ),
    "Baseline_Persistence_y2": (
        "Baseline 4 (persistance t-2) : predit directement le rendement historique de deux campagnes precedentes (y2)."
    ),
    "Baseline": (
        "Modele de reference : predit toujours la moyenne du rendement observee "
        "sur l'ensemble d'entrainement. Aucun hyperparametre. Sert de borne "
        "inferieure : tout modele serieux doit faire mieux."
    ),
    "Ridge": (
        "Regression lineaire avec regularisation L2 (Ridge). Penalise les grands "
        "coefficients pour reduire le surapprentissage. L'hyperparametre alpha "
        "controle la force de la regularisation et est selectionne par validation "
        "croisee chronologique (TimeSeriesSplit)."
    ),
    "RandomForest": (
        "Ensemble de N arbres de decision entraines sur des sous-echantillons "
        "aleatoires (bootstrap). Chaque arbre vote; la moyenne forme la prediction. "
        "Robuste aux valeurs aberrantes et aux interactions non-lineaires entre "
        "variables. Hyperparametres optimises par RandomizedSearchCV."
    ),
    "XGBoost": (
        "Gradient Boosting eXtreme : ensemble d'arbres construits sequentiellement, "
        "chacun corrigeant les erreurs du precedent. Regularisation L1/L2 integree. "
        "Tres performant sur des donnees tabulaires structurees. Hyperparametres "
        "selectionnes par validation croisee chronologique."
    ),
    "MLP_adam": (
        "Reseau de neurones multicouches (Perceptron) entraine avec l'optimiseur "
        "Adam (Adaptive Moment Estimation). Adam adapte le taux d'apprentissage par "
        "parametre. Architecture et hyperparametres recherches par Optuna (30 essais "
        "TPE). Early stopping sur holdout interne (20% du train)."
    ),
    "MLP_adamw": (
        "Identique au MLP_adam mais avec AdamW : variante d'Adam qui applique la "
        "decroissance des poids (weight decay) directement sur les parametres et non "
        "sur le gradient. Meilleure generalisation en theorie. Meme recherche Optuna."
    ),
    "MLP_sgd": (
        "Reseau de neurones avec descente de gradient stochastique classique (SGD). "
        "Plus lent a converger qu'Adam mais peut trouver de meilleurs minima en "
        "generalisation avec un bon reglage. Sensible au taux d'apprentissage initial."
    ),
}


# ─────────────────────────────────────────────────────────────────────────────
# Data helpers
# ─────────────────────────────────────────────────────────────────────────────

def _read_all_results(results_dir: Path, datasets: Optional[Sequence[str]]) -> List[Dict]:
    out = []
    if not results_dir.exists():
        return out
    for path in sorted(results_dir.glob("*.json")):
        try:
            with path.open("r", encoding="utf-8") as f:
                r = json.load(f)
        except Exception:
            continue
        if datasets is None or r.get("dataset") in datasets:
            if r.get("status") == "completed":
                out.append(r)
    return out


def _safe(text: Any, maxlen: int = 5000) -> str:
    s = str(text)
    s = (s.replace("\u2013", "-")
          .replace("\u2014", "-")
          .replace("\u2018", "'")
          .replace("\u2019", "'")
          .replace("\u201c", '"')
          .replace("\u201d", '"')
          .replace("\u2022", "-")
          .replace("\u2192", "->")
          .replace("\u2605", "*")
          .replace("\u2713", "[OK]")
          .replace("\u26a0", "[!]")
          .replace("\u00b2", "2"))
    return s.encode("latin-1", errors="replace").decode("latin-1")[:maxlen]


def _fmt(val: Any, dec: int = 2) -> str:
    try:
        v = float(val)
        if not math.isfinite(v):
            return "n/d"
        return f"{v:.{dec}f}"
    except (TypeError, ValueError):
        return "n/d"


def _color(model: str) -> str:
    for key, col in PALETTE.items():
        if model.startswith(key) or model == key:
            return col
    return DEFAULT_COLOR


def _rank(results: List[Dict]) -> pd.DataFrame:
    metric = config.REPORTING["ranking_metric"]
    df = pd.DataFrame(results)
    if df.empty or metric not in df.columns:
        return df
    df[metric] = pd.to_numeric(df[metric], errors="coerce")
    return df.sort_values(metric, ascending=True).reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────────────
# Graph generators
# ─────────────────────────────────────────────────────────────────────────────

def _base_dataset_key(dataset_key: str) -> str:
    for suffix in ("_H-3", "_H-6", "_H-1"):
        if dataset_key.endswith(suffix):
            return dataset_key[: -len(suffix)]
    return dataset_key


def _dataset_unit(dataset_key: str) -> str:
    base_key = _base_dataset_key(dataset_key)
    return config.DATASETS.get(base_key, {}).get("target_unit", "unite non documentee")


def _load_json_safe(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _bar_metrics(results: List[Dict], metrics: List[str],
                 labels: List[str], title: str, out: Path,
                 unit: str = "unite") -> None:
    models = [r["model"] for r in results]
    n_m, n_metrics = len(models), len(metrics)
    x = np.arange(n_m)
    width = 0.8 / n_metrics

    fig, ax = plt.subplots(figsize=(max(10, n_m * 1.6), 6))
    for i, (metric, label) in enumerate(zip(metrics, labels)):
        vals = [float(r.get(metric, 0) or 0) for r in results]
        offset = (i - n_metrics / 2 + 0.5) * width
        bars = ax.bar(x + offset, vals, width * 0.9, label=label,
                      color=[_color(m) for m in models], alpha=0.85)
        for bar, v in zip(bars, vals):
            bar.set_alpha(0.65 + 0.35 * (i / max(n_metrics - 1, 1)))
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 10,
                    f"{v:.0f}", ha="center", va="bottom", fontsize=7.5)

    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=20, ha="right", fontsize=10)
    ax.set_ylabel(f"MAE ({unit})", fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=config.REPORTING["graph_dpi"])
    plt.close(fig)


def _overfitting_chart(results: List[Dict], out: Path, unit: str = "unite") -> None:
    models = [r["model"] for r in results]
    train_mae = [float(r.get("train_mae", 0) or 0) for r in results]
    val_mae   = [float(r.get("val_mae",   0) or 0) for r in results]
    test_mae  = [float(r.get("test_mae",  0) or 0) for r in results]

    x = np.arange(len(models))
    w = 0.26
    fig, ax = plt.subplots(figsize=(max(11, len(models) * 1.7), 6))
    b1 = ax.bar(x - w, train_mae, w, label="Train",      color="#2196f3", alpha=0.85)
    b2 = ax.bar(x,     val_mae,   w, label="Validation", color="#ff9800", alpha=0.85)
    b3 = ax.bar(x + w, test_mae,  w, label="Test",       color="#f44336", alpha=0.85)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 10,
                    f"{h:.0f}", ha="center", va="bottom", fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=20, ha="right", fontsize=10)
    ax.set_ylabel(f"MAE ({unit})", fontsize=11)
    ax.set_title("Analyse de surapprentissage - MAE Train / Validation / Test",
                 fontsize=13, fontweight="bold", pad=12)
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=config.REPORTING["graph_dpi"])
    plt.close(fig)


def _r2_chart(results: List[Dict], out: Path) -> None:
    models  = [r["model"] for r in results]
    r2_vals = [float(r.get("test_r2", 0) or 0) for r in results]
    colors  = [_color(m) for m in models]

    x = np.arange(len(models))
    fig, ax = plt.subplots(figsize=(max(10, len(models) * 1.5), 5))
    bars = ax.bar(x, r2_vals, color=colors, alpha=0.85, edgecolor="white")
    ax.axhline(0, color="black", linewidth=1.2, linestyle="--", alpha=0.5)
    for bar, v in zip(bars, r2_vals):
        ypos = v + 0.01 if v >= 0 else v - 0.03
        ax.text(bar.get_x() + bar.get_width() / 2, ypos,
                f"{v:.3f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=20, ha="right", fontsize=10)
    ax.set_ylabel("R2 (Test)", fontsize=11)
    ax.set_title("Coefficient de determination R2 sur le jeu de test",
                 fontsize=13, fontweight="bold", pad=12)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=config.REPORTING["graph_dpi"])
    plt.close(fig)


def _scatter_per_model(results: List[Dict], predictions_dir: Path,
                       dataset_key: str, out_dir: Path,
                       unit: str = "unite") -> Dict[str, Path]:
    paths = {}
    for r in results:
        model = r["model"]
        pred_path = predictions_dir / f"{dataset_key}_{model}_predictions.csv"
        if not pred_path.is_file():
            continue
        df = pd.read_csv(pred_path)
        test_df = df[df["split"] == "test"]
        if test_df.empty:
            continue
        actual    = pd.to_numeric(test_df["actual"],    errors="coerce").dropna().values
        predicted = pd.to_numeric(test_df["predicted"], errors="coerce").dropna().values
        n = min(len(actual), len(predicted))
        actual, predicted = actual[:n], predicted[:n]

        fig, ax = plt.subplots(figsize=(6, 6))
        col = _color(model)
        ax.scatter(actual, predicted, c=col, alpha=0.6, edgecolors="white",
                   linewidths=0.4, s=40)
        lo, hi = min(actual.min(), predicted.min()), max(actual.max(), predicted.max())
        ax.plot([lo, hi], [lo, hi], "k--", linewidth=1.2, label="Ideal")
        mae  = float(r.get("test_mae",  "nan"))
        rmse = float(r.get("test_rmse", "nan"))
        r2   = float(r.get("test_r2",   "nan"))
        ax.set_xlabel(f"Rendement observe ({unit})", fontsize=11)
        ax.set_ylabel(f"Rendement predit ({unit})", fontsize=11)
        ax.set_title(f"{model} - Observe vs Predit (Test)\n"
                     f"MAE={mae:.0f}  RMSE={rmse:.0f}  R2={r2:.3f}",
                     fontsize=11, fontweight="bold")
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        out_path = out_dir / f"scatter_{model}.png"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=config.REPORTING["graph_dpi"])
        plt.close(fig)
        paths[model] = out_path
    return paths


def _mlp_optimizer_comparison(results: List[Dict], out: Path, unit: str = "unite") -> None:
    mlp_results = [r for r in results if r["model"].startswith("MLP_")]
    if not mlp_results:
        return
    opts  = [r["model"].replace("MLP_", "").upper() for r in mlp_results]
    inner = [float(r.get("cv_mae", 0) or 0)        for r in mlp_results]
    val   = [float(r.get("val_mae", 0) or 0)        for r in mlp_results]
    test  = [float(r.get("test_mae", 0) or 0)       for r in mlp_results]
    epochs= [int(r.get("best_params", {}).get("selected_epochs", 0)) for r in mlp_results]

    x, w = np.arange(len(opts)), 0.28
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: MAE comparison
    ax = axes[0]
    ax.bar(x - w, inner, w, label="Inner MAE (Optuna)", color="#bdbdbd", alpha=0.9)
    ax.bar(x,     val,   w, label="Val MAE",            color="#ff9800", alpha=0.9)
    ax.bar(x + w, test,  w, label="Test MAE",           color="#f44336", alpha=0.9)
    for vals_arr, offset in zip([inner, val, test], [-w, 0, w]):
        for i, v in enumerate(vals_arr):
            ax.text(x[i] + offset, v + 8, f"{v:.0f}",
                    ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(opts, fontsize=12)
    ax.set_ylabel(f"MAE ({unit})")
    ax.set_title("Comparaison des optimiseurs MLP - MAE", fontweight="bold")
    ax.legend(fontsize=9); ax.grid(axis="y", alpha=0.3)

    # Right: selected epochs
    ax2 = axes[1]
    bars = ax2.bar(opts, epochs, color=["#9b59b6", "#c0392b", "#1abc9c"][:len(opts)], alpha=0.85)
    for bar, e in zip(bars, epochs):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                 str(e), ha="center", va="bottom", fontsize=12, fontweight="bold")
    ax2.set_ylabel("Epoque retenue (early stopping)")
    ax2.set_title("Meilleure epoque par optimiseur (Optuna)", fontweight="bold")
    ax2.grid(axis="y", alpha=0.3)

    fig.suptitle("Analyse comparative des optimiseurs MLP (PyTorch + Optuna)",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=config.REPORTING["graph_dpi"])
    plt.close(fig)


def _training_time_chart(results: List[Dict], out: Path) -> None:
    models = [r["model"] for r in results]
    times  = [float(r.get("train_time_s", 0) or 0) for r in results]
    colors = [_color(m) for m in models]

    fig, ax = plt.subplots(figsize=(max(10, len(models) * 1.5), 5))
    bars = ax.barh(models, times, color=colors, alpha=0.85, edgecolor="white")
    for bar, t in zip(bars, times):
        ax.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height() / 2,
                f"{t:.2f}s", va="center", fontsize=9)
    ax.set_xlabel("Temps d'entrainement (secondes)", fontsize=11)
    ax.set_title("Temps d'entrainement par modele", fontsize=13, fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=config.REPORTING["graph_dpi"])
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# PDF builder
# ─────────────────────────────────────────────────────────────────────────────

class OliveReport(FPDF):
    """Custom FPDF subclass with styled helpers."""

    PRIMARY   = (34, 85, 34)    # dark green
    SECONDARY = (100, 143, 90)  # medium green
    ACCENT    = (230, 126, 34)  # orange
    LIGHT_BG  = (245, 248, 245)
    TEXT      = (40, 40, 40)
    GRAY      = (120, 120, 120)

    def cell(self, *args, **kwargs):
        if len(args) >= 3 and isinstance(args[2], str):
            args = list(args)
            args[2] = _safe(args[2])
        elif "text" in kwargs and isinstance(kwargs["text"], str):
            kwargs["text"] = _safe(kwargs["text"])
        elif "txt" in kwargs and isinstance(kwargs["txt"], str):
            kwargs["txt"] = _safe(kwargs["txt"])
        return super().cell(*args, **kwargs)

    def multi_cell(self, *args, **kwargs):
        if len(args) >= 3 and isinstance(args[2], str):
            args = list(args)
            args[2] = _safe(args[2], maxlen=5000)
        elif "text" in kwargs and isinstance(kwargs["text"], str):
            kwargs["text"] = _safe(kwargs["text"], maxlen=5000)
        elif "txt" in kwargs and isinstance(kwargs["txt"], str):
            kwargs["txt"] = _safe(kwargs["txt"], maxlen=5000)
        return super().multi_cell(*args, **kwargs)

    def header(self):
        self.set_font("Helvetica", "B", 9)
        self.set_text_color(*self.SECONDARY)
        self.cell(0, 8, "OliveSmart - Rapport d'Experimentation ML/DL", align="L")
        self.set_text_color(*self.GRAY)
        self.cell(0, 8, datetime.now().strftime("%d/%m/%Y"), align="R", new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(*self.SECONDARY)
        self.set_line_width(0.4)
        self.line(self.l_margin, self.get_y(), self.w - self.r_margin, self.get_y())
        self.ln(3)

    def footer(self):
        self.set_y(-13)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(*self.GRAY)
        self.cell(0, 8, f"Page {self.page_no()} | OLV-5 - EMSI Deep Learning Project",
                  align="C")

    def cover_page(
        self,
        dataset: str,
        n_models: int,
        n_obs: int,
        n_features: int,
        dataset_label: str = "",
        split_desc: str = "Chronologique : Train 70% / Validation 15% / Test 15%",
    ):
        self.add_page()
        # Green header band
        self.set_fill_color(*self.PRIMARY)
        self.rect(0, 0, self.w, 60, "F")
        self.set_y(12)
        self.set_font("Helvetica", "B", 26)
        self.set_text_color(255, 255, 255)
        self.cell(0, 12, "OliveSmart", align="C", new_x="LMARGIN", new_y="NEXT")
        self.set_font("Helvetica", "", 14)
        self.cell(0, 8, "Rapport d'experimentation - Prediction du Rendement Olive",
                  align="C", new_x="LMARGIN", new_y="NEXT")
        self.set_font("Helvetica", "I", 11)
        self.cell(0, 7, "Projet universitaire OLV-5 | EMSI | Deep Learning",
                  align="C", new_x="LMARGIN", new_y="NEXT")

        self.set_y(70)
        self.set_text_color(*self.TEXT)
        self._info_box("Dataset", f"{dataset} ({dataset_label})" if dataset_label else dataset, self.SECONDARY)
        self._info_box("Observations", f"{n_obs} lignes (apres preparation)", self.SECONDARY)
        self._info_box("Features", f"{n_features} variables predictives + 1 cible", self.SECONDARY)
        self._info_box("Modeles evalues", str(n_models), self.SECONDARY)
        self._info_box("Partitionnement", split_desc, self.SECONDARY)
        self._info_box("Date de generation", datetime.now().strftime("%d %B %Y a %H:%M"),
                       self.SECONDARY)

        self.ln(10)
        self.set_font("Helvetica", "I", 9)
        self.set_text_color(*self.GRAY)
        note = ("Note scientifique : Le partitionnement est strictement chronologique "
                "pour respecter la structure temporelle des donnees agricoles. "
                "Les scalers et pipelines sont ajustes exclusivement sur le train. "
                "Aucune donnee de test n'est utilisee pendant la selection des hyperparametres.")
        self.multi_cell(0, 5, _safe(note))

    def _info_box(self, label: str, value: str, color: tuple):
        self.set_fill_color(*self.LIGHT_BG)
        self.set_draw_color(*color)
        self.set_line_width(0.3)
        self.rect(self.l_margin, self.get_y(), self.w - self.l_margin - self.r_margin, 10, "FD")
        self.set_x(self.l_margin + 3)
        self.set_font("Helvetica", "B", 10)
        self.set_text_color(*color)
        self.cell(45, 10, _safe(label + " :"))
        self.set_font("Helvetica", "", 10)
        self.set_text_color(*self.TEXT)
        self.cell(0, 10, _safe(value), new_x="LMARGIN", new_y="NEXT")
        self.ln(1)

    def section_title(self, text: str, level: int = 1):
        self.ln(4)
        if level == 1:
            self.set_fill_color(*self.PRIMARY)
            self.set_text_color(255, 255, 255)
            self.set_font("Helvetica", "B", 13)
            self.cell(0, 9, f"  {_safe(text)}", fill=True,
                      new_x="LMARGIN", new_y="NEXT")
        else:
            self.set_fill_color(*self.SECONDARY)
            self.set_text_color(255, 255, 255)
            self.set_font("Helvetica", "B", 11)
            self.cell(0, 8, f"  {_safe(text)}", fill=True,
                      new_x="LMARGIN", new_y="NEXT")
        self.set_text_color(*self.TEXT)
        self.ln(2)

    def body_text(self, text: str, indent: float = 0):
        self.set_x(self.l_margin + indent)
        self.set_font("Helvetica", "", 10)
        self.set_text_color(*self.TEXT)
        self.multi_cell(self.w - self.l_margin - self.r_margin - indent, 5, _safe(text, 1000))
        self.ln(1)

    def metrics_table(self, rows: List[tuple], headers: List[str], col_widths: List[float]):
        # Header
        self.set_fill_color(*self.PRIMARY)
        self.set_text_color(255, 255, 255)
        self.set_font("Helvetica", "B", 9)
        for h, w in zip(headers, col_widths):
            self.cell(w, 8, _safe(h, 25), border=1, fill=True, align="C")
        self.ln()
        # Rows
        self.set_text_color(*self.TEXT)
        for i, row in enumerate(rows):
            fill = i % 2 == 0
            self.set_fill_color(240, 248, 240) if fill else self.set_fill_color(255, 255, 255)
            self.set_font("Helvetica", "", 9)
            for val, w in zip(row, col_widths):
                self.cell(w, 7, _safe(str(val), 30), border=1, fill=fill, align="C")
            self.ln()
        self.ln(2)

    def embed_image(self, path: Path, caption: str = "", w: float = 170):
        if path is None or not path.is_file():
            return
        # check page space
        if self.get_y() > self.h - 80:
            self.add_page()
        self.image(str(path), x=self.l_margin, w=w)
        if caption:
            self.set_font("Helvetica", "I", 8)
            self.set_text_color(*self.GRAY)
            self.cell(0, 5, _safe(caption), align="C", new_x="LMARGIN", new_y="NEXT")
        self.ln(3)
        self.set_text_color(*self.TEXT)

    def highlight_box(self, text: str, color: tuple = None):
        color = color or self.ACCENT
        self.set_fill_color(*color)
        self.set_text_color(255, 255, 255)
        self.set_font("Helvetica", "B", 10)
        self.multi_cell(0, 7, f"  {_safe(text, 300)}", fill=True)
        self.set_text_color(*self.TEXT)
        self.ln(2)


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def generate_phase7_reports(
    model_results_dir: Optional[Path] = None,
    predictions_dir:   Optional[Path] = None,
    reports_dir:       Optional[Path] = None,
    graphs_dir:        Optional[Path] = None,
    datasets:          Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Generate all graphs and the professional PDF report."""

    model_results_dir = model_results_dir or (config.EXPERIMENTS_DIR / "model_results")
    predictions_dir   = predictions_dir   or (config.EXPERIMENTS_DIR / "predictions")
    reports_dir       = reports_dir       or config.REPORTS_DIR
    graphs_dir        = graphs_dir        or config.GRAPHS_DIR

    results = _read_all_results(model_results_dir, datasets)
    if not results:
        logger.warning("Aucun resultat complete trouve - rapport vide.")
        return {}

    experiments_dir = model_results_dir.parent
    ranked = _rank(results)
    # Save comparison CSV (scoped to requested datasets only)
    comparison_path = reports_dir / "BEST_MODELS_COMPARISON.csv"
    comparison_path.parent.mkdir(parents=True, exist_ok=True)
    ranked.to_csv(comparison_path, index=False)

    selected_datasets = list(datasets) if datasets else sorted(
        {r.get("dataset") for r in results if r.get("dataset")}
    )

    all_graph_paths: Dict[str, Path] = {}

    for dataset_key in selected_datasets:
        ds_results = [r for r in results if r.get("dataset") == dataset_key]
        if not ds_results:
            continue

        unit = _dataset_unit(dataset_key)
        ds_ranked = sorted(ds_results, key=lambda r: float(r.get("val_mae", 9e9)))
        ds_ranked_df = _rank(ds_results)
        ds_comparison_path = reports_dir / dataset_key / f"BEST_MODELS_COMPARISON_{dataset_key}.csv"
        ds_comparison_path.parent.mkdir(parents=True, exist_ok=True)
        ds_ranked_df.to_csv(ds_comparison_path, index=False)

        g_dir = graphs_dir / dataset_key
        g_dir.mkdir(parents=True, exist_ok=True)

        # ── 1. Bar chart: Val MAE + Test MAE
        path_mae = g_dir / "01_mae_comparison.png"
        _bar_metrics(
            ds_ranked,
            ["val_mae", "test_mae"],
            ["Validation MAE", "Test MAE"],
            f"{dataset_key} - Comparaison MAE (Validation & Test)",
            path_mae,
            unit=unit,
        )

        # ── 2. Overfitting chart
        path_overfit = g_dir / "02_overfitting_analysis.png"
        _overfitting_chart(ds_ranked, path_overfit, unit=unit)

        # ── 3. R2 test bar
        path_r2 = g_dir / "03_r2_test.png"
        _r2_chart(ds_ranked, path_r2)

        # ── 4. Per-model scatter
        scatter_paths = _scatter_per_model(
            ds_results, predictions_dir, dataset_key, g_dir, unit=unit
        )

        # ── 5. MLP optimizer comparison
        path_mlp = g_dir / "04_mlp_optimizer_comparison.png"
        _mlp_optimizer_comparison(ds_ranked, path_mlp, unit=unit)

        # ── 6. Training time
        path_time = g_dir / "05_training_time.png"
        _training_time_chart(ds_ranked, path_time)

        all_graph_paths.update({
            "mae": path_mae, "overfit": path_overfit, "r2": path_r2,
            "mlp": path_mlp, "time": path_time,
            **scatter_paths,
        })

        # ── Build PDF
        pdf_path = reports_dir / dataset_key / f"rapport_{dataset_key}_detailed.pdf"
        pdf_path.parent.mkdir(parents=True, exist_ok=True)

        _build_pdf(
            pdf_path=pdf_path,
            dataset_key=dataset_key,
            ds_ranked=ds_ranked,
            experiments_dir=experiments_dir,
            predictions_dir=predictions_dir,
            path_mae=path_mae,
            path_overfit=path_overfit,
            path_r2=path_r2,
            path_mlp=path_mlp,
            path_time=path_time,
            scatter_paths=scatter_paths,
        )
        logger.info(f"[OK] Rapport detaille : {pdf_path}")

    logger.info(f"Rapports phase 7 generes dans : {reports_dir}")
    return {
        "n_results": len(results),
        "comparison_csv": comparison_path,
        "reports_dir": reports_dir,
        "graphs": all_graph_paths,
    }


def _build_pdf(
    pdf_path: Path,
    dataset_key: str,
    ds_ranked: List[Dict],
    experiments_dir: Path,
    predictions_dir: Path,
    path_mae: Path,
    path_overfit: Path,
    path_r2: Path,
    path_mlp: Path,
    path_time: Path,
    scatter_paths: Dict[str, Path],
):
    base_key = _base_dataset_key(dataset_key)
    ds_cfg = config.DATASETS.get(base_key, {})
    unit = _dataset_unit(dataset_key)
    load_meta = _load_json_safe(experiments_dir / f"{base_key}_load_meta.json")
    eda_meta = _load_json_safe(experiments_dir / "eda" / base_key / f"{base_key}_eda_report.json")
    split_meta = _load_json_safe(experiments_dir / "splits" / f"{dataset_key}_split.json")

    n_obs = int(
        split_meta.get("n_total")
        or (ds_ranked[0].get("train_n", 0) + ds_ranked[0].get("val_n", 0) + ds_ranked[0].get("test_n", 0))
    )
    feature_cols = split_meta.get("feature_cols", [])
    n_features = len(feature_cols) if feature_cols else int(ds_ranked[0].get("n_features", 0))
    best       = ds_ranked[0]
    best_model = best["model"]
    split_strategy = split_meta.get("strategy", "chronological")
    split_desc = (
        f"{split_strategy} : Train {split_meta.get('n_train', ds_ranked[0].get('train_n', 0))} / "
        f"Val {split_meta.get('n_val', ds_ranked[0].get('val_n', 0))} / "
        f"Test {split_meta.get('n_test', ds_ranked[0].get('test_n', 0))}"
    )

    pdf = OliveReport(orientation="P", unit="mm", format="A4")
    pdf.set_margins(15, 20, 15)
    pdf.set_auto_page_break(auto=True, margin=18)

    # ══════════════════════════════════════════════════════════════════════
    # PAGE 1 - Cover
    # ══════════════════════════════════════════════════════════════════════
    pdf.cover_page(
        dataset_key,
        len(ds_ranked),
        n_obs,
        n_features,
        dataset_label=ds_cfg.get("name", dataset_key),
        split_desc=split_desc,
    )

    # ══════════════════════════════════════════════════════════════════════
    # PAGE 2 - Executive Summary
    # ══════════════════════════════════════════════════════════════════════
    pdf.add_page()
    pdf.section_title("1. Resume Executif - Meilleur Modele")

    pdf.highlight_box(
        f"MEILLEUR MODELE (sur validation) : {best_model}  "
        f"| Val MAE = {_fmt(best.get('val_mae'))} {unit}  "
        f"| Test R2 = {_fmt(best.get('test_r2'), 3)}",
        color=pdf.PRIMARY,
    )

    pdf.body_text(
        f"Dataset : {dataset_key} ({ds_cfg.get('name', dataset_key)}).\n"
        f"Le modele '{best_model}' obtient la meilleure MAE de validation "
        f"({_fmt(best.get('val_mae'))} {unit}) parmi les {len(ds_ranked)} modeles evalues. "
        f"Sur le jeu de test independant, il atteint une MAE de {_fmt(best.get('test_mae'))} {unit}, "
        f"un RMSE de {_fmt(best.get('test_rmse'))} {unit}, un sMAPE de {_fmt(best.get('test_smape'))} %, "
        f"un biais de {_fmt(best.get('test_bias'))} {unit} et un R2 de {_fmt(best.get('test_r2'), 3)}. "
        f"Le partitionnement ({split_strategy}) est applique sans utilisation du test lors du reglage."
    )

    # Summary table
    pdf.section_title("2. Tableau de Classement - Tous les Modeles", level=2)
    headers = ["Rang", "Modele", "Val MAE", "Test MAE", "Test RMSE", "Test R2", "sMAPE%", "Biais"]
    widths  = [10, 34, 22, 22, 24, 18, 20, 22]
    rows = []
    for i, r in enumerate(ds_ranked, 1):
        rows.append([
            str(i),
            r.get("model", ""),
            _fmt(r.get("val_mae")),
            _fmt(r.get("test_mae")),
            _fmt(r.get("test_rmse")),
            _fmt(r.get("test_r2"), 3),
            _fmt(r.get("test_smape")),
            _fmt(r.get("test_bias")),
        ])
    pdf.metrics_table(rows, headers, widths)

    pdf.body_text(
        f"Unite cible : {unit}. Legende : Val MAE / Test MAE = erreur absolue moyenne | "
        "R2 = coefficient de determination | sMAPE = erreur relative symetrique (%) | "
        "Biais = moyenne(predit - observe)."
    )

    # ══════════════════════════════════════════════════════════════════════
    # PAGE 3 - Graphs global
    # ══════════════════════════════════════════════════════════════════════
    pdf.add_page()
    pdf.section_title("3. Graphiques de Comparaison Globale")

    pdf.section_title("3.1 MAE Validation et Test par Modele", level=2)
    pdf.embed_image(path_mae, "Fig. 1 - Comparaison MAE validation et test pour tous les modeles")

    pdf.section_title("3.2 Analyse du Surapprentissage", level=2)
    pdf.body_text(
        "Un ecart important entre Train MAE et Val/Test MAE indique du surapprentissage (overfitting)."
    )
    pdf.embed_image(path_overfit, "Fig. 2 - Surapprentissage : MAE Train / Validation / Test")

    pdf.add_page()
    pdf.section_title("3.3 Coefficient de Determination R2 (Test)", level=2)
    pdf.body_text(
        "R2 = 1 : prediction parfaite | R2 = 0 : equivalent a la moyenne | "
        "R2 < 0 : pire que la prediction constante sur le jeu de test."
    )
    pdf.embed_image(path_r2, "Fig. 3 - R2 sur le jeu de test par modele")

    pdf.section_title("3.4 Temps d'Entrainement", level=2)
    pdf.embed_image(path_time, "Fig. 4 - Comparaison des temps d'entrainement")

    # ══════════════════════════════════════════════════════════════════════
    # PAGE - Dataset description, EDA, Preprocessing & Splits (computed)
    # ══════════════════════════════════════════════════════════════════════
    pdf.add_page()
    pdf.section_title("4. Description du Dataset, EDA et Protocole")

    raw_file = load_meta.get("file_path", str(ds_cfg.get("raw_path", "non renseigne")))
    eda_sum = eda_meta.get("summary", {})
    panel_audit = eda_sum.get("panel_audit", {})
    pdf.section_title("4.1 Source et qualite des donnees", level=2)
    source_lines = [
        f"Dataset : {dataset_key} - {ds_cfg.get('name', dataset_key)}",
        f"Fichier brut : {raw_file}",
        f"Cible : {ds_cfg.get('target_column', split_meta.get('target_col', '?'))} (unite : {unit})",
        f"Dimensions brutes : {eda_sum.get('n_rows', load_meta.get('n_rows', '?'))} lignes x "
        f"{eda_sum.get('n_cols', load_meta.get('n_cols', '?'))} colonnes | "
        f"Doublons : {eda_sum.get('n_duplicates', '?')} | "
        f"Manquants : {eda_sum.get('total_missing', '?')} ({eda_sum.get('missing_pct_overall', '?')}%)",
        f"Observations apres preparation : {n_obs} lignes | Features utilisees : {n_features}",
    ]
    if panel_audit:
        source_lines.append(
            f"Audit panel : {panel_audit.get('n_countries')} pays x "
            f"{panel_audit.get('n_campaigns_after_filter')} campagnes independantes "
            f"(periode {panel_audit.get('effective_year_range')}), "
            f"y1/y2 verifies par pays = {panel_audit.get('y1_exact_country_lag1')}/"
            f"{panel_audit.get('y2_exact_country_lag2')}."
        )
    if ds_cfg.get("notes"):
        source_lines.append(f"Notes : {ds_cfg['notes']}")
    pdf.body_text("\n".join(source_lines))

    pdf.section_title(f"4.2 Variables predictives ({n_features} features)", level=2)
    if feature_cols:
        pdf.body_text(", ".join(feature_cols))
    else:
        pdf.body_text("Liste des features non enregistree dans split_meta.")

    pdf.section_title("4.3 Partitions et pretraitement", level=2)
    r0 = ds_ranked[0]
    n_train = int(split_meta.get("n_train", r0.get("train_n", 0)))
    n_val   = int(split_meta.get("n_val",   r0.get("val_n",   0)))
    n_test  = int(split_meta.get("n_test",  r0.get("test_n",  0)))
    tr_p = split_meta.get("train_period") or {}
    va_p = split_meta.get("val_period") or {}
    te_p = split_meta.get("test_period") or {}
    pdf.body_text(
        f"Strategie : {split_strategy} | CV : {split_meta.get('cv_n_splits', '?')} blocs\n"
        f"Train : {n_train} obs ({tr_p.get('start', '?')} -> {tr_p.get('end', '?')})\n"
        f"Validation : {n_val} obs ({va_p.get('start', '?')} -> {va_p.get('end', '?')})\n"
        f"Test : {n_test} obs ({te_p.get('start', '?')} -> {te_p.get('end', '?')})\n"
        f"Les imputations, encodages et StandardScaler (pour Ridge/MLP) sont ajustes uniquement sur Train."
    )

    # ══════════════════════════════════════════════════════════════════════
    # PAGES - Per-model detailed sections
    # ══════════════════════════════════════════════════════════════════════
    pdf.add_page()
    pdf.section_title("5. Detail par Modele")

    for rank_i, r in enumerate(ds_ranked, 1):
        model = r["model"]
        if pdf.get_y() > pdf.h - 100:
            pdf.add_page()

        pdf.set_fill_color(*pdf.LIGHT_BG)
        pdf.set_draw_color(*pdf.SECONDARY)
        pdf.set_line_width(0.5)
        pdf.rect(pdf.l_margin, pdf.get_y(), pdf.w - pdf.l_margin - pdf.r_margin, 11, "FD")
        pdf.set_x(pdf.l_margin + 3)
        pdf.set_font("Helvetica", "B", 12)
        pdf.set_text_color(*pdf.PRIMARY)
        ranking_star = " * MEILLEUR" if rank_i == 1 else f" (rang {rank_i})"
        pdf.cell(0, 11, _safe(f"5.{rank_i}  {model}{ranking_star}"), new_x="LMARGIN", new_y="NEXT")
        pdf.set_text_color(*pdf.TEXT)
        pdf.ln(2)

        desc = MODEL_DESCRIPTIONS.get(model, MODEL_DESCRIPTIONS.get(
            next((k for k in MODEL_DESCRIPTIONS if model.startswith(k)), ""), ""
        ))
        if desc:
            pdf.body_text(desc)

        bp = r.get("best_params", {})
        if bp:
            pdf.set_font("Helvetica", "B", 10)
            pdf.set_text_color(*pdf.SECONDARY)
            pdf.cell(0, 6, "Meilleurs hyperparametres :", new_x="LMARGIN", new_y="NEXT")
            pdf.set_text_color(*pdf.TEXT)
            pdf.set_font("Helvetica", "", 9)
            for k, v in bp.items():
                label = k.replace("model__", "").replace("_", " ")
                pdf.cell(5); pdf.cell(60, 5, _safe(f"- {label}"))
                pdf.cell(0, 5, _safe(str(v)), new_x="LMARGIN", new_y="NEXT")
            pdf.ln(2)

        pdf.set_font("Helvetica", "B", 10)
        pdf.set_text_color(*pdf.SECONDARY)
        pdf.cell(0, 6, "Metriques d'evaluation :", new_x="LMARGIN", new_y="NEXT")
        pdf.set_text_color(*pdf.TEXT)
        pdf.metrics_table(
            rows=[
                ["Train",      _fmt(r.get("train_mae")),  _fmt(r.get("train_rmse")),  _fmt(r.get("train_r2"), 4),  _fmt(r.get("train_smape")), _fmt(r.get("train_bias")), str(int(r.get("train_n", 0)))],
                ["Validation", _fmt(r.get("val_mae")),    _fmt(r.get("val_rmse")),    _fmt(r.get("val_r2"), 4),    _fmt(r.get("val_smape")),   _fmt(r.get("val_bias")),   str(int(r.get("val_n", 0)))],
                ["Test",       _fmt(r.get("test_mae")),   _fmt(r.get("test_rmse")),   _fmt(r.get("test_r2"), 4),   _fmt(r.get("test_smape")),  _fmt(r.get("test_bias")),  str(int(r.get("test_n", 0)))],
            ],
            headers=["Split", f"MAE ({unit})", "RMSE", "R2", "sMAPE%", "Biais", "N"],
            col_widths=[24, 30, 26, 22, 24, 24, 16],
        )

        # Real residual error analysis from prediction CSV
        pred_file = predictions_dir / f"{dataset_key}_{model}_predictions.csv"
        if pred_file.is_file():
            try:
                pdf_df = pd.read_csv(pred_file)
                te_df = pdf_df[pdf_df["split"] == "test"]
                if not te_df.empty:
                    abs_err = (te_df["predicted"] - te_df["actual"]).abs()
                    pdf.set_font("Helvetica", "I", 9)
                    pdf.multi_cell(0, 5, _safe(
                        f"Analyse erreurs (test) : medAE={abs_err.median():.1f}, "
                        f"P90={abs_err.quantile(0.90):.1f}, maxAE={abs_err.max():.1f} {unit}."
                    ))
            except Exception:
                pass
        pdf.ln(3)

    # ══════════════════════════════════════════════════════════════════════
    # PAGE - MLP Analysis (strictly computed, no hardcoded epoch table)
    # ══════════════════════════════════════════════════════════════════════
    mlp_results = [r for r in ds_ranked if r["model"].startswith("MLP_")]
    if mlp_results:
        pdf.add_page()
        pdf.section_title("6. Analyse des Optimiseurs MLP (Resultats Mesures)")
        pdf.embed_image(path_mlp, "Fig. 5 - Comparaison Adam / AdamW / SGD (MAE et epoques retenues)")

        for r in mlp_results:
            bp = r.get("best_params", {})
            opt = r["model"].replace("MLP_", "").upper()
            pdf.set_font("Helvetica", "B", 10)
            pdf.set_text_color(*pdf.SECONDARY)
            pdf.cell(0, 6, _safe(f"Optimiseur : {opt}"), new_x="LMARGIN", new_y="NEXT")
            pdf.set_text_color(*pdf.TEXT)
            pdf.set_font("Helvetica", "", 9)
            pdf.body_text(
                f"Architecture : {bp.get('n_layers','?')} couches x {bp.get('units','?')} unites | "
                f"Dropout : {_fmt(bp.get('dropout', 0), 3)} | LR : {_fmt(bp.get('learning_rate', 0), 6)} | "
                f"Batch : {bp.get('batch_size','?')} | L2 : {_fmt(bp.get('weight_decay', 0), 6)}\n"
                f"Epoque retenue : {bp.get('selected_epochs','?')} | "
                f"Inner MAE : {_fmt(bp.get('inner_train_mae', r.get('cv_mae')))} {unit} | "
                f"Val MAE : {_fmt(r.get('val_mae'))} {unit} | Test MAE : {_fmt(r.get('test_mae'))} {unit}"
            )
            pdf.ln(1)

    # ══════════════════════════════════════════════════════════════════════
    # PAGE - Scatter plots
    # ══════════════════════════════════════════════════════════════════════
    if scatter_paths:
        pdf.add_page()
        pdf.section_title("7. Graphiques Observe vs Predit (Test Set)")
        items = list(scatter_paths.items())
        for i in range(0, len(items), 2):
            if pdf.get_y() > pdf.h - 110:
                pdf.add_page()
            pair = items[i:i+2]
            start_y = pdf.get_y()
            for j, (mdl, spath) in enumerate(pair):
                if spath.is_file():
                    x_pos = pdf.l_margin + j * 90
                    pdf.image(str(spath), x=x_pos, y=start_y, w=85)
            pdf.set_y(start_y + 90)
            for j, (mdl, _) in enumerate(pair):
                x_pos = pdf.l_margin + j * 90
                pdf.set_x(x_pos)
                pdf.set_font("Helvetica", "I", 7)
                pdf.set_text_color(*pdf.GRAY)
                pdf.cell(85, 4, _safe(f"Fig. - {mdl}: Observe vs Predit"), align="C")
            pdf.ln(5)
            pdf.set_text_color(*pdf.TEXT)

    # ══════════════════════════════════════════════════════════════════════
    # PAGE - Conclusion & Scientific Limits
    # ══════════════════════════════════════════════════════════════════════
    pdf.add_page()
    pdf.section_title("8. Conclusion et Limites Scientifiques")

    pdf.section_title("8.1 Synthese des resultats", level=2)
    pdf.body_text(
        f"Classement par MAE de validation ({unit}) :\n"
        + "\n".join([
            f"  {i}. {r['model']} - Val MAE={_fmt(r.get('val_mae'))} | "
            f"Test MAE={_fmt(r.get('test_mae'))} | R2={_fmt(r.get('test_r2'), 3)} | "
            f"sMAPE={_fmt(r.get('test_smape'))}%"
            for i, r in enumerate(ds_ranked, 1)
        ])
    )

    pdf.section_title("8.2 Limites scientifiques constatees", level=2)
    limits = [
        f"Unite de la cible : {unit}. Toute comparaison directe de MAE inter-datasets exige une verification prealable des unites.",
        f"Taille des partitions : Train={n_train}, Val={n_val}, Test={n_test} observations.",
        f"Strategie de partitionnement : {split_strategy}.",
        "La qualite predictive depend fortement de l'alternance biennale de l'olivier et de variables non observees (irrigation, pratiques culturales, varietes).",
    ]
    if panel_audit:
        limits.append(
            "Provenance des variables externes (ex. climat/NDVI) non embarquee dans le CSV source : a documenter via les sources primaires avant publication."
        )
    pdf.body_text("\n".join(f"- {lim}" for lim in limits))

    pdf.set_font("Helvetica", "I", 9)
    pdf.set_text_color(*pdf.GRAY)
    pdf.multi_cell(0, 5, _safe(
        f"Rapport genere automatiquement par OliveSmart | Dataset : {dataset_key} | "
        f"Date : {datetime.now().strftime('%d/%m/%Y %H:%M')}"
    ))

    pdf.output(str(pdf_path))
