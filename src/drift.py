"""
Модуль детекции дрифта данных

Позволяет отслеживать изменения распределений признаков между обучающими и текущими данными.
Реализованы метрики:
- PSI (Population Stability Index)
- KS-тест
- Chi² для категориальных признаков
- Анализ изменения средних значений
"""

import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from dotenv import load_dotenv

load_dotenv()

PSI_BINS = int(os.getenv("PSI_BINS", 10))
DRIFT_THRESHOLD = float(os.getenv("DRIFT_THRESHOLD", 0.2))


def psi_numeric(ref: np.ndarray, curr: np.ndarray, bins: int = PSI_BINS) -> float:
    """Вычисление PSI для числового признака."""
    if len(ref) == 0 or len(curr) == 0:
        return 0.0

    eps = 1e-10
    min_val = min(ref.min(), curr.min())
    max_val = max(ref.max(), curr.max())
    breaks = np.linspace(min_val - eps, max_val + eps, bins + 1)

    ref_counts, _ = np.histogram(ref, bins=breaks)
    curr_counts, _ = np.histogram(curr, bins=breaks)

    ref_pct = np.where(ref_counts / len(ref) == 0, eps, ref_counts / len(ref))
    curr_pct = np.where(curr_counts / len(curr) == 0, eps, curr_counts / len(curr))

    return float(np.sum((curr_pct - ref_pct) * np.log(curr_pct / ref_pct)))


def ks_numeric(ref: np.ndarray, curr: np.ndarray) -> Tuple[float, float]:
    """KS-тест для числового признака."""
    if len(ref) == 0 or len(curr) == 0:
        return 0.0, 1.0
    stat, p = stats.ks_2samp(ref, curr)
    return float(stat), float(p)


def mean_drift(ref: np.ndarray, curr: np.ndarray) -> float:
    """Относительное изменение среднего значения."""
    if len(ref) == 0 or len(curr) == 0:
        return 0.0
    ref_mean = np.mean(ref)
    curr_mean = np.mean(curr)
    return abs((curr_mean - ref_mean) / ref_mean) if ref_mean != 0 else abs(curr_mean)


def psi_categorical(ref: pd.Series, curr: pd.Series) -> float:
    """PSI для категориального признака."""
    eps = 1e-10
    categories = set(ref.dropna().unique()) | set(curr.dropna().unique())
    ref_counts = ref.value_counts(normalize=True)
    curr_counts = curr.value_counts(normalize=True)
    psi = 0.0
    for cat in categories:
        psi += (curr_counts.get(cat, eps) - ref_counts.get(cat, eps)) * \
               np.log((curr_counts.get(cat, eps)) / (ref_counts.get(cat, eps)))
    return float(psi)


def chi2_categorical(ref: pd.Series, curr: pd.Series) -> Tuple[float, float]:
    """Хи-квадрат тест для категориального признака."""
    categories = list(set(ref.dropna().unique()) | set(curr.dropna().unique()))
    ref_freq = [ref.value_counts().get(cat, 0) for cat in categories]
    curr_freq = [curr.value_counts().get(cat, 0) for cat in categories]
    try:
        chi2, p, _, _ = stats.chi2_contingency([ref_freq, curr_freq])
        return float(chi2), float(p)
    except Exception:
        return 0.0, 1.0


def feature_drift(ref_df: pd.DataFrame,
                  curr_df: pd.DataFrame,
                  numeric_features: Optional[List[str]] = None,
                  categorical_features: Optional[List[str]] = None) -> Dict[str, Dict[str, float]]:
    """Расчёт метрик дрифта для всех признаков."""
    result = {}

    if numeric_features is None:
        numeric_features = ref_df.select_dtypes(include=[np.number]).columns.tolist()
    if categorical_features is None:
        categorical_features = ref_df.select_dtypes(include=['object', 'category']).columns.tolist()

    num_common = [f for f in numeric_features if f in ref_df and f in curr_df]
    cat_common = [f for f in categorical_features if f in ref_df and f in curr_df]

    for f in num_common:
        r, c = ref_df[f].dropna().values, curr_df[f].dropna().values
        result[f] = {
            "type": "numeric",
            "psi": psi_numeric(r, c),
            "ks_stat": ks_numeric(r, c)[0],
            "ks_pvalue": ks_numeric(r, c)[1],
            "mean_drift": mean_drift(r, c),
            "has_drift": psi_numeric(r, c) >= DRIFT_THRESHOLD
        }

    for f in cat_common:
        r, c = ref_df[f].dropna(), curr_df[f].dropna()
        result[f] = {
            "type": "categorical",
            "psi": psi_categorical(r, c),
            "chi2_stat": chi2_categorical(r, c)[0],
            "chi2_pvalue": chi2_categorical(r, c)[1],
            "has_drift": psi_categorical(r, c) >= DRIFT_THRESHOLD
        }

    return result


def overall_drift(ref_df: pd.DataFrame,
                  curr_df: pd.DataFrame,
                  numeric_features: Optional[List[str]] = None,
                  method: str = "max_psi") -> Tuple[float, Dict[str, Dict[str, float]]]:
    """Вычисляем общий показатель дрифта и метрики по признакам."""
    feature_results = feature_drift(ref_df, curr_df, numeric_features)
    if not feature_results:
        return 0.0, {}
    psi_vals = [v["psi"] for v in feature_results.values()]
    if method == "max_psi":
        overall = max(psi_vals)
    elif method == "mean_psi":
        overall = np.mean(psi_vals)
    else:
        overall = max(psi_vals)
    return float(overall), feature_results


def check_drift(ref_df: pd.DataFrame,
                curr_df: pd.DataFrame,
                threshold: float = DRIFT_THRESHOLD,
                numeric_features: Optional[List[str]] = None) -> Tuple[bool, float, Dict[str, Dict[str, float]]]:
    """Проверяем, превышает ли общий дрифт порог."""
    overall, features = overall_drift(ref_df, curr_df, numeric_features)
    return overall >= threshold, overall, features


def drift_report(ref_df: pd.DataFrame, curr_df: pd.DataFrame, threshold: float = DRIFT_THRESHOLD) -> str:
    """Формируем читаемый отчёт по дрифту данных."""
    drifted, overall, features = check_drift(ref_df, curr_df, threshold)
    lines = [
        "="*60,
        "ОТЧЁТ ПО ДРИФТУ ДАННЫХ",
        "="*60,
        f"Порог дрифта: {threshold}",
        f"Общий дрифт: {overall:.4f}",
        f"Дрифт обнаружен: {'ДА' if drifted else 'НЕТ'}",
        "",
        "Дрифт по признакам:",
        "-"*60
    ]
    for f, m in features.items():
        status = "ДРИФТ" if m["has_drift"] else "ОК"
        if m["type"] == "categorical":
            lines.append(f"  {f} (кат): PSI={m['psi']:.4f} Chi2={m['chi2_stat']:.4f} (p={m['chi2_pvalue']:.4f}) [{status}]")
        else:
            lines.append(f"  {f}: PSI={m['psi']:.4f} KS={m['ks_stat']:.4f} (p={m['ks_pvalue']:.4f}) [{status}]")
    lines.append("="*60)
    return "\n".join(lines)


if __name__ == "__main__":
    # Пример работы с синтетическими данными
    np.random.seed(42)
    train_df = pd.DataFrame({
        "f1": np.random.normal(0, 1, 1000),
        "f2": np.random.normal(5, 2, 1000),
        "f3": np.random.exponential(1, 1000)
    })
    curr_df = pd.DataFrame({
        "f1": np.random.normal(0, 1, 500),
        "f2": np.random.normal(6, 2.5, 500),
        "f3": np.random.exponential(1, 500)
    })
    print(drift_report(train_df, curr_df))
