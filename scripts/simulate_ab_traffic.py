"""
Эмуляция пользовательского трафика для A/B тестирования.

Скрипт отправляет запросы к Flask API:
- случайные или реальные пассажиры Titanic
- поддержка режима ground truth
- расчёт accuracy и latency
"""

import os
import sys
import json
import time
import random
import requests
import pandas as pd
from datetime import datetime
from typing import Dict, List, Tuple, Optional

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from dotenv import load_dotenv
load_dotenv(os.path.join(PROJECT_ROOT, ".env"))

FLASK_HOST = os.getenv("FLASK_HOST", "localhost")
FLASK_PORT = os.getenv("FLASK_PORT", "5001")
BASE_URL = f"http://{FLASK_HOST}:{FLASK_PORT}"

DATA_PATH = os.path.join(PROJECT_ROOT, "data", "titanic_full.csv")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "data", "ab_results")


def load_labeled_data() -> pd.DataFrame:
    """Загрузка Titanic с известными метками."""
    df = pd.read_csv(DATA_PATH)
    if "Survived" not in df.columns:
        raise ValueError("Нет колонки Survived")
    return df.dropna(subset=["Survived"])


def extract_passenger(df: pd.DataFrame, idx: int) -> Tuple[Dict, int]:
    """Формирование запроса из строки датасета."""
    row = df.iloc[idx % len(df)]

    features = {
        "Pclass": int(row["Pclass"]),
        "Sex": row["Sex"],
        "Age": float(row["Age"]),
        "SibSp": int(row["SibSp"]),
        "Parch": int(row["Parch"]),
        "Fare": float(row["Fare"]),
        "Embarked": row["Embarked"]
    }

    return features, int(row["Survived"])


def random_passenger() -> Dict:
    """Случайный пассажир Titanic."""
    return {
        "Pclass": random.choice([1, 2, 3]),
        "Sex": random.choice(["male", "female"]),
        "Age": random.randint(1, 80),
        "SibSp": random.randint(0, 4),
        "Parch": random.randint(0, 4),
        "Fare": round(random.uniform(10, 300), 2),
        "Embarked": random.choice(["S", "C", "Q"])
    }


def request_prediction(user_id: str, features: Dict) -> Dict:
    """Отправка запроса в Flask API."""
    try:
        r = requests.post(
            f"{BASE_URL}/predict",
            json={"user_id": user_id, "features": features},
            timeout=5
        )
        return r.json()
    except Exception as e:
        return {"error": str(e)}


def simulate_requests(
    n: int = 100,
    delay_ms: int = 50,
    ground_truth: bool = False
) -> List[Dict]:
    """Основной цикл симуляции трафика."""
    results = []
    counts = {"A": 0, "B": 0}

    gt_df = load_labeled_data() if ground_truth else None
    indices = list(range(len(gt_df))) if gt_df is not None else []
    random.shuffle(indices)

    print(f"Sending {n} requests to {BASE_URL}")
    print(f"Ground truth mode: {ground_truth}")
    print("=" * 60)

    for i in range(n):
        user_id = f"user_{i:04d}"

        if gt_df is not None:
            features, actual = extract_passenger(gt_df, indices[i])
        else:
            features = random_passenger()
            actual = None

        response = request_prediction(user_id, features)

        if actual is not None:
            response["actual"] = actual
            response["correct"] = response.get("prediction") == actual

        if "variant" in response:
            counts[response["variant"]] += 1

        results.append(response)

        if (i + 1) % 10 == 0:
            print(f"{i+1}/{n} | A={counts['A']} B={counts['B']}")

        time.sleep(delay_ms / 1000)

    if ground_truth:
        save_results(results)
        print_metrics(results)

    return results


def save_results(results: List[Dict]) -> None:
    """Сохранение результатов симуляции."""
    os.makedirs(RESULTS_DIR, exist_ok=True)

    path = os.path.join(
        RESULTS_DIR,
        f"ab_test_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    )

    pd.DataFrame(results).to_csv(path, index=False)
    print(f"Results saved to {path}")


def print_metrics(results: List[Dict]) -> None:
    """Расчёт accuracy по вариантам."""
    print("\nQUALITY METRICS")
    print("=" * 60)

    for v in ["A", "B"]:
        subset = [r for r in results if r.get("variant") == v and "correct" in r]
        if not subset:
            print(f"{v}: no data")
            continue

        acc = sum(r["correct"] for r in subset) / len(subset)
        print(f"{v}: accuracy = {acc:.2%} ({len(subset)} samples)")


def api_is_alive() -> bool:
    try:
        return requests.get(f"{BASE_URL}/health", timeout=3).status_code == 200
    except Exception:
        return False


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("-n", type=int, default=100)
    parser.add_argument("--ground-truth", action="store_true")
    args = parser.parse_args()

    if not api_is_alive():
        print("Flask API is not available")
        sys.exit(1)

    simulate_requests(
        n=args.n,
        ground_truth=args.ground_truth
    )
