"""
Переобучение моделей PyCaret с MLflow

Автоматическая тренировка модели с логированием в MLflow, сохранением артефактов
и регистрацией модели в Model Registry.
"""

import os
from datetime import datetime
from typing import Optional, Dict, Any, Tuple

import pandas as pd
import mlflow
from dotenv import load_dotenv

load_dotenv()

# Конфигурация по умолчанию
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
MLFLOW_EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "titanic_drift_experiment")
MLFLOW_MODEL_NAME = os.getenv("MLFLOW_MODEL_NAME", "titanic_classifier")
TARGET = os.getenv("PYCARET_TARGET", "Survived")
METRIC = os.getenv("PYCARET_METRIC", "AUC")
N_SELECT = int(os.getenv("PYCARET_N_SELECT", 3))
MODELS_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")


def setup_mlflow():
    """Настройка MLflow tracking и эксперимента."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    if mlflow.get_experiment_by_name(MLFLOW_EXPERIMENT_NAME) is None:
        mlflow.create_experiment(MLFLOW_EXPERIMENT_NAME)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)


def load_training_data(data_path: str) -> pd.DataFrame:
    """Загрузка CSV с обучающими данными."""
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Данные не найдены: {data_path}")
    df = pd.read_csv(data_path)
    print(f"Данные загружены: {len(df)} строк, {len(df.columns)} столбцов")
    return df


def preprocess_titanic_data(df: pd.DataFrame) -> pd.DataFrame:
    """Предобработка датасета Titanic: выбор признаков и заполнение пропусков."""
    core_features = ["Survived", "Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
    df = df[[f for f in core_features if f in df.columns]].copy()
    if "Age" in df.columns:
        df["Age"].fillna(df["Age"].median(), inplace=True)
    if "Embarked" in df.columns:
        df["Embarked"].fillna(df["Embarked"].mode()[0], inplace=True)
    if "Fare" in df.columns:
        df["Fare"].fillna(df["Fare"].median(), inplace=True)
    return df


def train_model(data_path: str, drift_score: Optional[float] = None, data_version: Optional[str] = None) -> Tuple[Any, str, Dict[str, Any]]:
    """
    Тренировка модели с PyCaret и логированием в MLflow.

    Args:
        data_path: путь к CSV с обучающими данными
        drift_score: опциональный показатель дрифта
        data_version: версия данных

    Returns:
        (лучшая модель, run_id, метрики лучшей модели)
    """
    from pycaret.classification import setup, compare_models, pull, save_model

    setup_mlflow()
    df = preprocess_titanic_data(load_training_data(data_path))

    if TARGET not in df.columns:
        raise ValueError(f"Целевая колонка '{TARGET}' отсутствует в данных")

    with mlflow.start_run() as run:
        run_id = run.info.run_id
        mlflow.set_tag("run_type", "retrain")
        if drift_score is not None:
            mlflow.log_param("drift_score", drift_score)
        if data_version is not None:
            mlflow.set_tag("data_version", data_version)
        mlflow.set_tag("timestamp", datetime.now().isoformat())

        setup(data=df, target=TARGET, session_id=42, log_experiment=True,
              experiment_name=MLFLOW_EXPERIMENT_NAME, verbose=False, html=False)

        best_model = compare_models(sort=METRIC, n_select=1, verbose=False)
        results_df = pull()

        os.makedirs(MODELS_PATH, exist_ok=True)
        comparison_path = os.path.join(MODELS_PATH, "model_comparison.csv")
        results_df.to_csv(comparison_path, index=False)
        mlflow.log_artifact(comparison_path, artifact_path="comparison")

        # Логируем метрики лучшей модели
        best_metrics = results_df.iloc[0].to_dict()
        for k, v in best_metrics.items():
            if isinstance(v, (int, float)):
                mlflow.log_metric(f"best_{k.lower().replace(' ', '_')}", v)

        # Логируем гиперпараметры
        try:
            if hasattr(best_model, "get_params"):
                for k, v in best_model.get_params().items():
                    if v is not None and not callable(v):
                        mlflow.log_param(f"model_{k}", str(v)[:250])
            mlflow.log_param("model_type", best_metrics.get("Model", "unknown"))
        except Exception as e:
            print(f"Не удалось залогировать гиперпараметры: {e}")

        # Сохраняем модель локально и в MLflow
        model_filename = f"model_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        model_path = os.path.join(MODELS_PATH, model_filename)
        save_model(best_model, model_path)
        mlflow.log_artifact(f"{model_path}.pkl")
        mlflow.sklearn.log_model(best_model, "model", registered_model_name=MLFLOW_MODEL_NAME)

    return best_model, run_id, best_metrics


def retrain_pipeline(data_path: str, drift_score: Optional[float] = None) -> Dict[str, Any]:
    """Полный пайплайн переобучения с MLflow и сохранением результатов."""
    timestamp = datetime.now().isoformat()
    data_version = f"v_{datetime.now().strftime('%Y%m%d')}"
    try:
        model, run_id, metrics = train_model(data_path, drift_score, data_version)
        result = {
            "status": "success",
            "run_id": run_id,
            "model_name": MLFLOW_MODEL_NAME,
            "metrics": metrics,
            "timestamp": timestamp,
            "data_version": data_version,
            "drift_score": drift_score
        }
        print("Переобучение успешно завершено")
    except Exception as e:
        result = {"status": "failed", "error": str(e), "timestamp": timestamp}
        print(f"Ошибка переобучения: {e}")
        raise
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Переобучение модели с PyCaret")
    parser.add_argument("--data-path", type=str, default=os.getenv("TRAIN_DATA_PATH", "data/train_data.csv"))
    parser.add_argument("--drift-score", type=float, default=None)
    args = parser.parse_args()

    res = retrain_pipeline(args.data_path, args.drift_score)
    print("\nРезультат:")
    print(res)
