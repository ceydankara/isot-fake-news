"""Ortak değerlendirme metrikleri.

Bu modül, grup projesindeki model çıktılarının aynı metriklerle
karşılaştırılabilmesi için bağımsız değerlendirme fonksiyonları sağlar.

Varsayılan kabul:
    0 = gerçek haber
    1 = sahte haber

Fonksiyonlar yalnızca ``y_true`` ve ``y_pred`` alır; böylece veri hazırlama,
TF-IDF ve model eğitim kodlarından bağımsız kullanılabilir.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, Optional, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


FAKE_LABEL = 1
REAL_LABEL = 0


def evaluate_predictions(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    model_name: Optional[str] = None,
    positive_label: int = FAKE_LABEL,
) -> Dict[str, Any]:
    """Gerçek ve tahmin etiketlerinden ortak metrikleri hesaplar.

    Args:
        y_true: Gerçek etiketler.
        y_pred: Tahmin etiketleri.
        model_name: İsteğe bağlı model adı.
        positive_label: Pozitif sınıf etiketi. Bu projede varsayılan olarak
            ``1`` kullanılır ve bu değer sahte haberi temsil eder.

    Returns:
        Kolayca tabloya veya JSON'a dönüştürülebilecek bir sözlük.
        ``confusion_matrix`` anahtarı, ``[[TN, FP], [FN, TP]]`` biçimindedir.
    """

    y_true_arr = np.asarray(list(y_true))
    y_pred_arr = np.asarray(list(y_pred))

    if y_true_arr.shape[0] != y_pred_arr.shape[0]:
        raise ValueError("y_true ve y_pred aynı uzunlukta olmalıdır.")
    if y_true_arr.ndim != 1 or y_pred_arr.ndim != 1:
        raise ValueError("y_true ve y_pred tek boyutlu diziler olmalıdır.")

    labels = [REAL_LABEL, positive_label]
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=labels)

    results: Dict[str, Any] = {
        "model": model_name,
        "n_samples": int(y_true_arr.shape[0]),
        "positive_label": int(positive_label),
        "accuracy": float(accuracy_score(y_true_arr, y_pred_arr)),
        "precision_fake": float(
            precision_score(
                y_true_arr,
                y_pred_arr,
                pos_label=positive_label,
                zero_division=0,
            )
        ),
        "recall_fake": float(
            recall_score(
                y_true_arr,
                y_pred_arr,
                pos_label=positive_label,
                zero_division=0,
            )
        ),
        "f1_fake": float(
            f1_score(
                y_true_arr,
                y_pred_arr,
                pos_label=positive_label,
                zero_division=0,
            )
        ),
        "macro_f1": float(
            f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)
        ),
        "confusion_matrix": cm.tolist(),
        "tn": int(cm[0, 0]),
        "fp": int(cm[0, 1]),
        "fn": int(cm[1, 0]),
        "tp": int(cm[1, 1]),
    }

    if model_name is None:
        results.pop("model")

    return results


def evaluate_many(
    experiments: Iterable[Dict[str, Any]],
    positive_label: int = FAKE_LABEL,
) -> list[Dict[str, Any]]:
    """Birden fazla deney için metrik hesaplar.

    Her deney sözlüğünde en az ``y_true`` ve ``y_pred`` bulunmalıdır.
    İsteğe bağlı alanlar: ``model`` ve ``version``.
    """

    all_results: list[Dict[str, Any]] = []
    for exp in experiments:
        if "y_true" not in exp or "y_pred" not in exp:
            raise KeyError("Her deney sözlüğü 'y_true' ve 'y_pred' anahtarlarını içermelidir.")

        result = evaluate_predictions(
            y_true=exp["y_true"],
            y_pred=exp["y_pred"],
            model_name=exp.get("model"),
            positive_label=positive_label,
        )
        if "version" in exp:
            result["version"] = exp["version"]
        all_results.append(result)

    return all_results


if __name__ == "__main__":
    # Küçük bir kullanım örneği
    y_true_demo = [1, 0, 1, 1, 0, 0, 1, 0]
    y_pred_demo = [1, 0, 1, 0, 0, 0, 1, 1]
    sonuc = evaluate_predictions(y_true_demo, y_pred_demo, model_name="DemoModel")
    for anahtar, deger in sonuc.items():
        print(f"{anahtar}: {deger}")
