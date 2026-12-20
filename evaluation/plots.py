"""Değerlendirme grafiklerini üretir.

Bu modül iki ana kullanım sunar:
1) Metrik sözlüklerinden model karşılaştırma grafiği üretmek
2) Karışıklık matrislerinden confusion matrix görselleri kaydetmek

Varsayılan senaryo: depodaki artifacts klasörlerindeki JSON sonuçlarını okuyup
PNG dosyalarını ``figures/`` altına yazmak.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


RESULT_FILES = {
    "Multinomial Naive Bayes": "artifacts_nb/nb_results.json",
    "Logistic Regression": "artifacts_lr/lr_results.json",
    "Linear SVM": "artifacts_svm/svm_results.json",
}

SHORT_NAMES = {
    "Multinomial Naive Bayes": "nb",
    "Logistic Regression": "lr",
    "Linear SVM": "svm",
}

VERSION_ORDER = ["raw", "clean"]
VERSION_LABELS = {"raw": "Ham metin", "clean": "Temizlenmiş metin"}


def load_result_records(repo_root: str | Path = ".") -> List[Dict[str, Any]]:
    """artifacts klasörlerindeki sonuç JSON dosyalarını okur."""
    repo_root = Path(repo_root)
    all_records: List[Dict[str, Any]] = []

    for expected_model_name, relative_path in RESULT_FILES.items():
        file_path = repo_root / relative_path
        with open(file_path, "r", encoding="utf-8") as f:
            records = json.load(f)

        for record in records:
            item = dict(record)
            item["model"] = expected_model_name
            all_records.append(item)

    return all_records


def build_metrics_dataframe(records: Iterable[Dict[str, Any]]) -> pd.DataFrame:
    """Sonuç kayıtlarını çizime uygun tabloya dönüştürür."""
    rows = []
    for record in records:
        test_metrics = record["test"]
        rows.append(
            {
                "model": record["model"],
                "version": record["version"],
                "accuracy": test_metrics["accuracy"],
                "precision_fake": test_metrics["precision_fake"],
                "recall_fake": test_metrics["recall_fake"],
                "f1_fake": test_metrics["f1_fake"],
                "macro_f1": test_metrics["macro_f1"],
                "confusion_matrix": record["confusion_matrix_test"],
            }
        )

    df = pd.DataFrame(rows)
    df["version"] = pd.Categorical(df["version"], categories=VERSION_ORDER, ordered=True)
    return df.sort_values(["version", "model"]).reset_index(drop=True)


def plot_model_f1_comparison(df: pd.DataFrame, output_path: str | Path) -> None:
    """Üç modelin ham ve temizlenmiş metinler için sahte sınıfı F1 skorlarını çizer."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    models = list(RESULT_FILES.keys())
    x = np.arange(len(models))
    width = 0.35

    raw_vals = []
    clean_vals = []
    for model in models:
        raw_vals.append(float(df[(df["model"] == model) & (df["version"] == "raw")]["f1_fake"].iloc[0]))
        clean_vals.append(float(df[(df["model"] == model) & (df["version"] == "clean")]["f1_fake"].iloc[0]))

    fig, ax = plt.subplots(figsize=(10, 6))
    bars1 = ax.bar(x - width / 2, raw_vals, width, label="Ham metin")
    bars2 = ax.bar(x + width / 2, clean_vals, width, label="Temizlenmiş metin")

    ax.set_title("Modellerin test F1-score karşılaştırması (sahte sınıfı)")
    ax.set_ylabel("F1-score")
    ax.set_xlabel("Model")
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=10)
    ax.set_ylim(0.90, 1.00)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    for bars in (bars1, bars2):
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"{height:.4f}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(
    cm: list[list[int]] | np.ndarray,
    title: str,
    output_path: str | Path,
    class_names: tuple[str, str] = ("Gerçek", "Sahte"),
) -> None:
    """Tek bir confusion matrix grafiği çizer ve kaydeder."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cm_array = np.asarray(cm)

    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    im = ax.imshow(cm_array, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax)

    ax.set_title(title)
    ax.set_xlabel("Tahmin")
    ax.set_ylabel("Gerçek")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)

    threshold = cm_array.max() / 2 if cm_array.size else 0
    for i in range(cm_array.shape[0]):
        for j in range(cm_array.shape[1]):
            value = cm_array[i, j]
            ax.text(
                j,
                i,
                f"{value}",
                ha="center",
                va="center",
                color="white" if value > threshold else "black",
                fontsize=11,
                fontweight="bold",
            )

    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def generate_all_figures(repo_root: str | Path = ".", figures_dir: str | Path = "figures") -> List[Path]:
    """Tüm gerekli grafik PNG dosyalarını üretir ve yollarını döndürür."""
    repo_root = Path(repo_root)
    figures_dir = repo_root / figures_dir
    figures_dir.mkdir(parents=True, exist_ok=True)

    records = load_result_records(repo_root)
    df = build_metrics_dataframe(records)

    created_files: List[Path] = []
    comparison_path = figures_dir / "model_f1_karsilastirma.png"
    plot_model_f1_comparison(df, comparison_path)
    created_files.append(comparison_path)

    for record in records:
        model = record["model"]
        version = record["version"]
        short_name = SHORT_NAMES.get(model, model.lower().replace(" ", "_"))
        version_label = VERSION_LABELS.get(version, version)
        title = f"{model} - {version_label}"
        out_path = figures_dir / f"{short_name}_confusion_matrix_{version}.png"
        plot_confusion_matrix(record["confusion_matrix_test"], title, out_path)
        created_files.append(out_path)

    return created_files


if __name__ == "__main__":
    files = generate_all_figures(repo_root=".", figures_dir="figures")
    print("Oluşturulan dosyalar:")
    for file_path in files:
        print(f"- {file_path}")
