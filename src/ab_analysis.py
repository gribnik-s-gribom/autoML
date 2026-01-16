"""
A/B Analysis Module

Этот модуль помогает оценивать результаты A/B тестов:
- ML метрики (accuracy, precision, recall, F1, AUC)
- Статистическая значимость (t-test, chi-square)
- Анализ бизнес-метрик и времени отклика
- Автоматические рекомендации по продвижению модели
"""

import os
import sys
import pandas as pd
import numpy as np
from scipy import stats
from typing import Dict, Any, Optional, Tuple
from datetime import datetime
from dotenv import load_dotenv

# Загрузка переменных окружения
load_dotenv()

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOGS_PATH = os.path.join(PROJECT_ROOT, os.getenv("LOGS_PATH", "logs/predictions.csv"))
MLFLOW_MODEL_NAME = os.getenv("MLFLOW_MODEL_NAME", "titanic_classifier")

# Константы
ALPHA = 0.05
MIN_SAMPLES_PER_VARIANT = 30


def load_logs(path: str = LOGS_PATH, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
    """Загружаем логи предсказаний и фильтруем по дате."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Логи не найдены: {path}")
    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    if start_date:
        df = df[df["timestamp"] >= pd.to_datetime(start_date)]
    if end_date:
        df = df[df["timestamp"] <= pd.to_datetime(end_date)]
    return df


def attach_ground_truth(pred_df: pd.DataFrame, gt_df: pd.DataFrame, key: str = "user_id") -> pd.DataFrame:
    """Добавляем фактические метки к предсказаниям."""
    return pred_df.merge(gt_df[[key, "actual"]], on=key, how="left")


def compute_ml_metrics(preds: np.ndarray, actuals: np.ndarray, probs: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """Считаем ML метрики и матрицу ошибок."""
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

    metrics = {
        "accuracy": accuracy_score(actuals, preds),
        "precision": precision_score(actuals, preds, zero_division=0),
        "recall": recall_score(actuals, preds, zero_division=0),
        "f1": f1_score(actuals, preds, zero_division=0),
        "samples": len(preds)
    }

    if probs is not None and len(np.unique(actuals)) > 1:
        try:
            metrics["auc"] = roc_auc_score(actuals, probs)
        except ValueError:
            metrics["auc"] = None

    metrics["confusion_matrix"] = confusion_matrix(actuals, preds).tolist()
    return metrics


def ttest_independent(a: np.ndarray, b: np.ndarray) -> Dict[str, Any]:
    """T-тест Уэлча для независимых выборок."""
    t_stat, p_val = stats.ttest_ind(a, b, equal_var=False)
    return {
        "t_stat": float(t_stat),
        "p_value": float(p_val),
        "significant": p_val < ALPHA,
        "mean_a": float(np.mean(a)),
        "mean_b": float(np.mean(b)),
        "std_a": float(np.std(a)),
        "std_b": float(np.std(b)),
        "effect_size": float((np.mean(b) - np.mean(a)) / np.std(a)) if np.std(a) > 0 else 0
    }


def chi_square_test(success_a: int, total_a: int, success_b: int, total_b: int) -> Dict[str, Any]:
    """Хи-квадрат тест для двух пропорций."""
    obs = np.array([[success_a, total_a - success_a],
                    [success_b, total_b - success_b]])
    chi2, p_val, dof, _ = stats.chi2_contingency(obs)
    rate_a = success_a / total_a if total_a else 0
    rate_b = success_b / total_b if total_b else 0
    return {
        "chi2": float(chi2),
        "p_value": float(p_val),
        "dof": int(dof),
        "significant": p_val < ALPHA,
        "rate_a": float(rate_a),
        "rate_b": float(rate_b),
        "diff": float(rate_b - rate_a),
        "rel_improvement": float((rate_b - rate_a) / rate_a * 100) if rate_a > 0 else 0
    }


def conf_interval(values: np.ndarray, confidence: float = 0.95) -> Tuple[float, float]:
    """Доверительный интервал для среднего."""
    n = len(values)
    mean = np.mean(values)
    se = stats.sem(values)
    h = se * stats.t.ppf((1 + confidence) / 2, n - 1)
    return float(mean - h), float(mean + h)


def analyze_ab_test(logs_path: str = LOGS_PATH, ground_truth_path: Optional[str] = None) -> Dict[str, Any]:
    """Комплексный анализ A/B теста."""
    print("="*50)
    print("Начало анализа A/B теста")
    print("="*50)

    df = load_logs(logs_path)
    df_a = df[df["variant"] == "A"]
    df_b = df[df["variant"] == "B"]

    if len(df_a) < MIN_SAMPLES_PER_VARIANT or len(df_b) < MIN_SAMPLES_PER_VARIANT:
        return {"status": "insufficient_data", "samples_a": len(df_a), "samples_b": len(df_b)}

    results = {
        "status": "completed",
        "timestamp": datetime.now().isoformat(),
        "sample_sizes": {"total": len(df), "variant_a": len(df_a), "variant_b": len(df_b)},
        "models": {"variant_a": df_a["model_version"].iloc[0], "variant_b": df_b["model_version"].iloc[0]}
    }

    if ground_truth_path and os.path.exists(ground_truth_path):
        gt_df = pd.read_csv(ground_truth_path)
        df = attach_ground_truth(df, gt_df)
        df_a = df[df["variant"] == "A"].dropna(subset=["actual"])
        df_b = df[df["variant"] == "B"].dropna(subset=["actual"])

        metrics_a = compute_ml_metrics(df_a["prediction"].values, df_a["actual"].values,
                                       df_a["prediction_proba"].values if "prediction_proba" in df_a else None)
        metrics_b = compute_ml_metrics(df_b["prediction"].values, df_b["actual"].values,
                                       df_b["prediction_proba"].values if "prediction_proba" in df_b else None)
        results["ml_metrics"] = {"variant_a": metrics_a, "variant_b": metrics_b}

        correct_a = int(np.sum(df_a["prediction"] == df_a["actual"]))
        correct_b = int(np.sum(df_b["prediction"] == df_b["actual"]))
        results["chi_square"] = chi_square_test(correct_a, len(df_a), correct_b, len(df_b))

    results["response_time"] = ttest_independent(df_a["response_time_ms"].values, df_b["response_time_ms"].values)
    results["confidence_intervals"] = {
        "variant_a": conf_interval(df_a["response_time_ms"].values),
        "variant_b": conf_interval(df_b["response_time_ms"].values)
    }

    return results


def print_report(results: Dict[str, Any]):
    """Форматированный вывод отчёта A/B теста."""
    print("\n" + "="*50)
    print("ОТЧЁТ A/B ТЕСТА")
    print("="*50)
    print(f"Статус: {results.get('status')}")
    print(f"Время: {results.get('timestamp')}")
    samples = results.get("sample_sizes", {})
    print(f"Выборки: A={samples.get('variant_a')}, B={samples.get('variant_b')}, Всего={samples.get('total')}")
    if "ml_metrics" in results:
        print("\nML метрики:")
        for v in ["variant_a", "variant_b"]:
            m = results["ml_metrics"][v]
            print(f" {v}: acc={m['accuracy']:.4f}, f1={m['f1']:.4f}")
    if "chi_square" in results:
        chi = results["chi_square"]
        print(f"\nChi² тест: p={chi['p_value']:.4f}, значимо={chi['significant']}, diff={chi['diff']:.2%}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Запуск анализа A/B теста")
    parser.add_argument("--logs", type=str, default=LOGS_PATH)
    parser.add_argument("--ground-truth", type=str, default=None)
    args = parser.parse_args()

    res = analyze_ab_test(args.logs, args.ground_truth)
    print_report(res)
