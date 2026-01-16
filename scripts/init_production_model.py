"""
Начальная инициализация Production-модели.

Скрипт выполняет:
- проверку наличия обучающих данных
- первичное обучение модели
- регистрацию модели в MLflow
- перевод последней версии в стадию Production

Используется для первого запуска A/B системы.
"""

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from dotenv import load_dotenv
load_dotenv(os.path.join(PROJECT_ROOT, ".env"))

from src.retrain import retrain_pipeline
from src.mlflow_utils import (
    transition_model_stage,
    get_latest_model_version,
    get_model_stages
)

TRAIN_DATA_PATH = os.path.join(
    PROJECT_ROOT,
    os.getenv("TRAIN_DATA_PATH", "data/train_data.csv")
)

MLFLOW_MODEL_NAME = os.getenv("MLFLOW_MODEL_NAME", "titanic_classifier")


def initialize_production_model() -> bool:
    """Обучение и установка первой Production-модели."""
    print("=" * 60)
    print("START: PRODUCTION MODEL INITIALIZATION")
    print("=" * 60)

    # Проверка данных
    if not os.path.exists(TRAIN_DATA_PATH):
        print("Обучающие данные не найдены.")
        print("Запуск подготовки данных...")

        prepare_script = os.path.join(PROJECT_ROOT, "scripts", "prepare_data.py")
        os.system(f"python {prepare_script}")

    # Обучение модели
    print("\n[1/4] Обучение базовой модели")
    result = retrain_pipeline(
        data_path=TRAIN_DATA_PATH,
        drift_score=None
    )

    if result.get("status") != "success":
        print("Ошибка обучения модели")
        print(result)
        return False

    # Получение версии
    print("\n[2/4] Получение версии модели из MLflow")
    version = get_latest_model_version(MLFLOW_MODEL_NAME)

    if version is None:
        print("Не удалось определить версию модели")
        return False

    print(f"Последняя версия модели: v{version}")

    # Перевод в Production
    print("\n[3/4] Перевод модели в Production")
    transition_model_stage(
        model_name=MLFLOW_MODEL_NAME,
        version=version,
        stage="Production",
        archive_existing=True
    )

    # Проверка
    print("\n[4/4] Проверка текущих стадий")
    stages = get_model_stages(MLFLOW_MODEL_NAME)
    print(stages)

    print("\n" + "=" * 60)
    print("PRODUCTION MODEL READY")
    print("=" * 60)
    print(f"Активная Production модель: {MLFLOW_MODEL_NAME} (v{version})")
    print("\nДля запуска сервиса:")
    print("  python app/flask_app.py")

    return True


if __name__ == "__main__":
    ok = initialize_production_model()
    sys.exit(0 if ok else 1)

