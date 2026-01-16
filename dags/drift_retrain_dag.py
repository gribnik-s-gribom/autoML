"""
Airflow DAG: Мониторинг дрифта данных и автоматическое переобучение модели

Что делает DAG:
1. Загружает train и current данные
2. Рассчитывает метрики дрифта
3. Ветвится: если дрифт превышает порог — запускается переобучение
4. Регистрирует новую модель в MLflow
"""

import os
import sys
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator, BranchPythonOperator
from airflow.operators.empty import EmptyOperator

# Добавление корня проекта в путь
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from dotenv import load_dotenv
load_dotenv(os.path.join(PROJECT_ROOT, ".env"))

# Конфигурация
TRAIN_DATA_PATH = os.path.join(PROJECT_ROOT, os.getenv("TRAIN_DATA_PATH", "data/train_data.csv"))
CURRENT_DATA_PATH = os.path.join(PROJECT_ROOT, os.getenv("CURRENT_DATA_PATH", "data/current_data.csv"))
DRIFT_THRESHOLD = float(os.getenv("DRIFT_THRESHOLD", 0.2))
MLFLOW_MODEL_NAME = os.getenv("MLFLOW_MODEL_NAME", "titanic_classifier")

# Параметры DAG по умолчанию
default_args = {
    "owner": "airflow",
    "depends_on_past": False,
    "email_on_failure": False,
    "email_on_retry": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}

# ----------------------
# Python callable функции
# ----------------------

def load_data(**context):
    """Загрузка train и current данных для анализа дрифта."""
    import pandas as pd

    print(f"Loading train data: {TRAIN_DATA_PATH}")
    print(f"Loading current data: {CURRENT_DATA_PATH}")

    if not os.path.exists(TRAIN_DATA_PATH):
        raise FileNotFoundError(f"Train data not found: {TRAIN_DATA_PATH}")
    if not os.path.exists(CURRENT_DATA_PATH):
        raise FileNotFoundError(f"Current data not found: {CURRENT_DATA_PATH}")

    train_df = pd.read_csv(TRAIN_DATA_PATH)
    current_df = pd.read_csv(CURRENT_DATA_PATH)

    print(f"Train shape: {train_df.shape}")
    print(f"Current shape: {current_df.shape}")

    # Сохранение путей для последующих тасков
    context["ti"].xcom_push(key="train_path", value=TRAIN_DATA_PATH)
    context["ti"].xcom_push(key="current_path", value=CURRENT_DATA_PATH)

    return {
        "train_rows": len(train_df),
        "current_rows": len(current_df),
        "train_columns": list(train_df.columns),
        "current_columns": list(current_df.columns)
    }


def calculate_drift(**context):
    """Рассчитываем дрифт признаков между train и current данными."""
    import pandas as pd
    from src.drift import check_drift, generate_drift_report

    ti = context["ti"]

    train_path = ti.xcom_pull(task_ids="load_data", key="train_path")
    current_path = ti.xcom_pull(task_ids="load_data", key="current_path")

    train_df = pd.read_csv(train_path)
    current_df = pd.read_csv(current_path)

    target_col = os.getenv("PYCARET_TARGET", "Survived")
    train_features = train_df.drop(columns=[target_col], errors="ignore")
    current_features = current_df.drop(columns=[target_col], errors="ignore")

    drift_detected, drift_score, feature_drift = check_drift(
        train_features, current_features, threshold=DRIFT_THRESHOLD
    )

    report = generate_drift_report(train_features, current_features, DRIFT_THRESHOLD)
    print(report)

    ti.xcom_push(key="drift_detected", value=drift_detected)
    ti.xcom_push(key="drift_score", value=drift_score)
    ti.xcom_push(key="feature_drift", value=feature_drift)

    return {
        "drift_detected": drift_detected,
        "drift_score": drift_score,
        "features_with_drift": [f for f, info in feature_drift.items() if info.get("has_drift", False)]
    }


def branch_if_drift(**context):
    """Ветвление DAG: если дрифт превышен — retrain, иначе skip."""
    ti = context["ti"]
    drift_detected = ti.xcom_pull(task_ids="calculate_drift", key="drift_detected")
    drift_score = ti.xcom_pull(task_ids="calculate_drift", key="drift_score")

    print(f"Drift score: {drift_score:.3f} | Threshold: {DRIFT_THRESHOLD} | Detected: {drift_detected}")

    return "retrain_model" if drift_detected else "skip_retrain"


def retrain_model(**context):
    """Переобучение модели на объединённых данных train + current."""
    import pandas as pd
    from src.retrain import retrain_pipeline

    ti = context["ti"]
    drift_score = ti.xcom_pull(task_ids="calculate_drift", key="drift_score")

    print(f"Starting retrain due to drift score: {drift_score:.3f}")

    train_df = pd.read_csv(TRAIN_DATA_PATH)
    current_df = pd.read_csv(CURRENT_DATA_PATH)
    combined_df = pd.concat([train_df, current_df], ignore_index=True)

    combined_path = os.path.join(PROJECT_ROOT, "data", "combined_retrain_data.csv")
    combined_df.to_csv(combined_path, index=False)
    print(f"Combined retrain data saved: {combined_path} ({len(combined_df)} rows)")

    result = retrain_pipeline(data_path=combined_path, drift_score=drift_score)

    ti.xcom_push(key="retrain_result", value=result)
    ti.xcom_push(key="run_id", value=result.get("run_id"))
    return result


def register_model(**context):
    """Регистрация новой модели в MLflow, установка стадии Staging."""
    from src.mlflow_utils import transition_model_stage, get_latest_model_version

    ti = context["ti"]
    run_id = ti.xcom_pull(task_ids="retrain_model", key="run_id")

    if not run_id:
        print("No run_id found — skipping registration")
        return {"status": "skipped", "reason": "no_run_id"}

    latest_version = get_latest_model_version(MLFLOW_MODEL_NAME)
    if latest_version:
        res = transition_model_stage(
            model_name=MLFLOW_MODEL_NAME,
            version=latest_version,
            stage="Staging",
            archive_existing=True
        )
        print(f"Model version {latest_version} moved to Staging")
        return res
    else:
        print("No model version found for registration")
        return {"status": "failed", "reason": "no_version_found"}


# ----------------------
# Определение DAG
# ----------------------
with DAG(
    dag_id="drift_monitoring_retrain",
    default_args=default_args,
    description="DAG для мониторинга дрифта и автоматического retrain",
    schedule_interval=os.getenv("AIRFLOW_DAG_SCHEDULE", "@daily"),
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["ml", "drift", "retrain"]
) as dag:

    task_load_data = PythonOperator(
        task_id="load_data",
        python_callable=load_data,
        provide_context=True
    )

    task_calc_drift = PythonOperator(
        task_id="calculate_drift",
        python_callable=calculate_drift,
        provide_context=True
    )

    task_branch = BranchPythonOperator(
        task_id="branch_if_drift",
        python_callable=branch_if_drift,
        provide_context=True
    )

    task_retrain = PythonOperator(
        task_id="retrain_model",
        python_callable=retrain_model,
        provide_context=True
    )

    task_skip = EmptyOperator(task_id="skip_retrain")

    task_register = PythonOperator(
        task_id="register_model",
        python_callable=register_model,
        provide_context=True
    )

    task_end = EmptyOperator(task_id="end", trigger_rule="none_failed_min_one_success")

    # ----------------------
    # Определение зависимостей
    # ----------------------
    task_load_data >> task_calc_drift >> task_branch
    task_branch >> task_retrain >> task_register >> task_end
    task_branch >> task_skip >> task_end
