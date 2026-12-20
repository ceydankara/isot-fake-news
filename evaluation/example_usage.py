"""Değerlendirme modülü için küçük kullanım örneği."""

from evaluation.evaluation import evaluate_predictions


def main() -> None:
    # 0 = gerçek, 1 = sahte
    y_true = [1, 0, 1, 1, 0, 0, 1, 0, 1, 0]
    y_pred = [1, 0, 1, 0, 0, 0, 1, 1, 1, 0]

    results = evaluate_predictions(y_true, y_pred, model_name="OrnekModel")

    print("Değerlendirme sonuçları")
    print("-" * 30)
    for key, value in results.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
