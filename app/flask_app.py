"""
Flask-сервис для A/B тестирования ML-моделей.

Функциональность:
- /predict        — онлайн-предсказание с A/B маршрутизацией
- /predict/batch  — пакетные предсказания
- /config         — просмотр и изменение параметров A/B теста
- /reload_models  — повторная загрузка моделей из MLflow
- /stats          — базовая статистика по предсказаниям
- /health         — проверка состояния сервиса
"""

import os
import sys
import csv
import random
import hashlib
from datetime import datetime
from typing import Dict, Any, Optional, Tuple
from threading import Lock

from flask import Flask, request, jsonify
from flask_cors import CORS
from dotenv import load_dotenv

# --------------------------------------------------
# Настройка путей и окружения
# --------------------------------------------------

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

load_dotenv(os.path.join(PROJECT_ROOT, ".env"))

from src.mlflow_utils import get_model_by_stage

# --------------------------------------------------
# Конфигурационные параметры
# --------------------------------------------------

FLASK_HOST = os.getenv("FLASK_HOST", "0.0.0.0")
FLASK_PORT = int(os.getenv("FLASK_PORT", 5001))
FLASK_DEBUG = os.getenv("FLASK_DEBUG", "False").lower() == "true"

MLFLOW_MODEL_NAME = os.getenv("MLFLOW_MODEL_NAME", "titanic_classifier")
LOGS_PATH = os.path.join(PROJECT_ROOT, os.getenv("LOGS_PATH", "logs/predictions.csv"))
ROUTING_METHOD = os.getenv("AB_ROUTING_METHOD", "probability")

# --------------------------------------------------
# Инициализация Flask
# --------------------------------------------------

app = Flask(__name__)
CORS(app)

# --------------------------------------------------
# Глобальное состояние приложения
# --------------------------------------------------

models: Dict[str, Any] = {
    "production": None,
    "staging": None
}

model_info: Dict[str, Optional[Dict]] = {
    "production": None,
    "staging": None
}

config = {
    "traffic_split_a": float(os.getenv("TRAFFIC_SPLIT_A", 0.7)),
    "traffic_split_b": float(os.getenv("TRAFFIC_SPLIT_B", 0.3)),
    "routing_method": ROUTING_METHOD,
    "model_name": MLFLOW_MODEL_NAME
}

model_lock = Lock()
log_lock = Lock()

# --------------------------------------------------
# Вспомогательные функции
# --------------------------------------------------

def init_log_file() -> None:
    """Создаёт CSV-файл для логирования предсказаний, если он отсутствует."""
    os.makedirs(os.path.dirname(LOGS_PATH), exist_ok=True)

    if not os.path.exists(LOGS_PATH):
        with open(LOGS_PATH, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "timestamp",
                "user_id",
                "variant",
                "model_name",
                "model_version",
                "model_stage",
                "input_features",
                "prediction",
                "prediction_proba",
                "response_time_ms"
            ])


def load_models() -> None:
    """Загружает Production и Staging модели из MLflow."""
    global models, model_info

    with model_lock:
        print("Загрузка моделей из MLflow")

        prod_model, prod_info = get_model_by_stage(MLFLOW_MODEL_NAME, "Production")
        if prod_model:
            models["production"] = prod_model
            model_info["production"] = prod_info
            print(f"Production модель загружена (v{prod_info['version']})")

        staging_model, staging_info = get_model_by_stage(MLFLOW_MODEL_NAME, "Staging")
        if staging_model:
            models["staging"] = staging_model
            model_info["staging"] = staging_info
            print(f"Staging модель загружена (v{staging_info['version']})")


def choose_variant(user_id: Optional[str] = None) -> str:
    """
    Определяет вариант A/B для запроса.

    Поддерживает:
    - случайное распределение по вероятности
    - консистентный роутинг по user_id
    """
    if config["routing_method"] == "user_id_hash" and user_id:
        value = int(hashlib.md5(user_id.encode()).hexdigest(), 16) % 100
        return "A" if value < config["traffic_split_a"] * 100 else "B"

    return "A" if random.random() < config["traffic_split_a"] else "B"


def get_model(variant: str) -> Tuple[Any, Optional[Dict]]:
    """Возвращает модель и метаданные для выбранного варианта."""
    if variant == "A":
        return models["production"], model_info["production"]
    return models["staging"], model_info["staging"]


def log_prediction(
    user_id: str,
    variant: str,
    info: Optional[Dict],
    features: Dict,
    prediction: Any,
    proba: Optional[float],
    response_time: float
) -> None:
    """Записывает результат предсказания в CSV."""
    with log_lock:
        with open(LOGS_PATH, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                datetime.now().isoformat(),
                user_id,
                variant,
                info.get("model_name") if info else "unknown",
                info.get("version") if info else "unknown",
                info.get("stage") if info else "unknown",
                str(features),
                prediction,
                proba,
                f"{response_time:.2f}"
            ])


def preprocess_input(data: Dict) -> Dict:
    """Приводит входные данные к ожидаемому формату модели Titanic."""
    schema = {
        "Pclass": int,
        "Sex": str,
        "Age": float,
        "SibSp": int,
        "Parch": int,
        "Fare": float,
        "Embarked": str
    }

    result = {}
    for key, cast in schema.items():
        if key in data:
            try:
                result[key] = cast(data[key])
            except Exception:
                result[key] = data[key]

    return result

# --------------------------------------------------
# API endpoints
# --------------------------------------------------

@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "models_loaded": {
            "production": model_info["production"] is not None,
            "staging": model_info["staging"] is not None
        }
    })


@app.route("/config", methods=["GET"])
def read_config():
    return jsonify(config)


@app.route("/config", methods=["POST"])
def update_config():
    data = request.get_json()

    if "traffic_split_a" in data:
        config["traffic_split_a"] = float(data["traffic_split_a"])
        config["traffic_split_b"] = 1.0 - config["traffic_split_a"]

    if "routing_method" in data:
        if data["routing_method"] not in ["probability", "user_id_hash"]:
            return jsonify({"error": "unsupported routing method"}), 400
        config["routing_method"] = data["routing_method"]

    return jsonify({"status": "updated", "config": config})


@app.route("/reload_models", methods=["POST"])
def reload_models():
    load_models()
    return jsonify({"status": "models reloaded"})


@app.route("/predict", methods=["POST"])
def predict():
    import pandas as pd
    import time

    start = time.time()
    payload = request.get_json()

    if not payload or "features" not in payload:
        return jsonify({"error": "features are required"}), 400

    user_id = payload.get("user_id", f"anon_{random.randint(1000,9999)}")
    features = preprocess_input(payload["features"])

    variant = choose_variant(user_id)
    model, info = get_model(variant)

    if model is None:
        return jsonify({"error": "model unavailable"}), 503

    df = pd.DataFrame([features])

    try:
        from pycaret.classification import predict_model
        out = predict_model(model, data=df)
        pred = out["prediction_label"].iloc[0]
        proba = out.get("prediction_score", [None])[0]
    except Exception:
        pred = model.predict(df)[0]
        proba = None

    elapsed = (time.time() - start) * 1000

    log_prediction(user_id, variant, info, features, pred, proba, elapsed)

    return jsonify({
        "user_id": user_id,
        "variant": variant,
        "prediction": int(pred),
        "probability": proba,
        "response_time_ms": elapsed
    })


@app.route("/stats", methods=["GET"])
def stats():
    import pandas as pd

    if not os.path.exists(LOGS_PATH):
        return jsonify({"error": "no logs"}), 404

    df = pd.read_csv(LOGS_PATH)
    if df.empty:
        return jsonify({"message": "no data yet"})

    return jsonify({
        "total_predictions": len(df),
        "by_variant": df["variant"].value_counts().to_dict(),
        "avg_latency_ms": df["response_time_ms"].mean()
    })

# --------------------------------------------------
# Запуск приложения
# --------------------------------------------------

def create_app():
    init_log_file()
    load_models()
    return app


if __name__ == "__main__":
    init_log_file()
    load_models()

    print("Flask A/B ML service started")
    print(f"Listening on {FLASK_HOST}:{FLASK_PORT}")

    app.run(
        host=FLASK_HOST,
        port=FLASK_PORT,
        debug=FLASK_DEBUG
    )
