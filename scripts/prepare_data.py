"""
Подготовка данных Titanic для обучения и мониторинга.

Скрипт:
- загружает реальный датасет Titanic (или генерирует синтетический)
- формирует train / current выборки
- добавляет контролируемый data drift
- сохраняет данные в CSV
"""

import os
import numpy as np
import pandas as pd
from typing import Tuple

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")


def load_titanic_dataset() -> pd.DataFrame:
    """Загрузка датасета Titanic или генерация синтетических данных."""
    try:
        import seaborn as sns
        df = sns.load_dataset("titanic")

        df = df.rename(columns={
            "survived": "Survived",
            "pclass": "Pclass",
            "sex": "Sex",
            "age": "Age",
            "sibsp": "SibSp",
            "parch": "Parch",
            "fare": "Fare",
            "embarked": "Embarked"
        })

        print(f"Загружен оригинальный датасет Titanic ({len(df)} строк)")
        return df

    except Exception:
        print("Не удалось загрузить seaborn Titanic — используется синтетика")
        return generate_synthetic_data()


def generate_synthetic_data(n: int = 900) -> pd.DataFrame:
    """Генерация упрощённого синтетического датасета Titanic."""
    np.random.seed(42)

    df = pd.DataFrame({
        "Pclass": np.random.choice([1, 2, 3], n, p=[0.25, 0.2, 0.55]),
        "Sex": np.random.choice(["male", "female"], n, p=[0.65, 0.35]),
        "Age": np.clip(np.random.normal(30, 14, n), 1, 80),
        "SibSp": np.random.randint(0, 5, n),
        "Parch": np.random.randint(0, 4, n),
        "Fare": np.abs(np.random.exponential(30, n)),
        "Embarked": np.random.choice(["S", "C", "Q"], n, p=[0.7, 0.2, 0.1]),
    })

    survival_score = (
        (df["Pclass"] == 1) * 0.3 +
        (df["Sex"] == "female") * 0.4 +
        (df["Age"] < 16) * 0.2 +
        np.random.rand(n) * 0.1
    )

    df["Survived"] = (survival_score > 0.5).astype(int)
    return df


def apply_drift(df: pd.DataFrame, strength: float = 0.6) -> pd.DataFrame:
    """Искусственное смещение распределений признаков."""
    drifted = df.copy()

    for col in ["Age", "Fare"]:
        shift = drifted[col].std() * strength
        drifted[col] += shift
        print(f"Drift applied: {col} +{shift:.2f}")

    mask = np.random.rand(len(drifted)) < 0.2
    drifted.loc[mask, "Embarked"] = np.random.choice(["C", "Q"], mask.sum())

    return drifted


def split_dataset(
    df: pd.DataFrame,
    train_ratio: float = 0.7,
    with_drift: bool = True
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Разделение датасета на train и current."""
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    split = int(len(df) * train_ratio)

    train = df.iloc[:split].copy()
    current = df.iloc[split:].copy()

    if with_drift:
        current = apply_drift(current)

    return train, current


def main():
    print("=" * 60)
    print("DATA PREPARATION PIPELINE")
    print("=" * 60)

    os.makedirs(DATA_DIR, exist_ok=True)

    df = load_titanic_dataset()
    df.to_csv(os.path.join(DATA_DIR, "titanic_full.csv"), index=False)

    train_df, current_df = split_dataset(df)
    train_df.to_csv(os.path.join(DATA_DIR, "train_data.csv"), index=False)
    current_df.to_csv(os.path.join(DATA_DIR, "current_data.csv"), index=False)

    _, no_drift_df = split_dataset(df, with_drift=False)
    no_drift_df.to_csv(os.path.join(DATA_DIR, "current_data_no_drift.csv"), index=False)

    print("\nSUMMARY")
    print(f"Train size: {len(train_df)}")
    print(f"Current size: {len(current_df)}")
    print("Target column: Survived")


if __name__ == "__main__":
    main()
