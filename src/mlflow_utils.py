"""
Утилиты для работы с MLflow

Содержит функции для:
- Регистрации моделей
- Перехода между стадиями (Staging, Production, Archived)
- Загрузки моделей по стадии
- Получения метрик и сравнения версий
"""

import os
from typing import Optional, Dict, Any, List, Tuple

import mlflow
from mlflow.tracking import MlflowClient
from dotenv import load_dotenv

load_dotenv()

# Конфигурация по умолчанию
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
MLFLOW_MODEL_NAME = os.getenv("MLFLOW_MODEL_NAME", "titanic_classifier")
PRODUCTION_STAGE = os.getenv("PRODUCTION_STAGE", "Production")
STAGING_STAGE = os.getenv("STAGING_STAGE", "Staging")


def get_client() -> MlflowClient:
    """Создаём MLflow клиента с заданным URI."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    return MlflowClient()


def register_model(run_id: str, model_path: str = "model", model_name: str = MLFLOW_MODEL_NAME) -> str:
    """
    Регистрируем модель в MLflow Model Registry.

    Args:
        run_id: ID запуска MLflow
        model_path: путь к артефакту модели внутри run
        model_name: имя модели для регистрации

    Returns:
        Версия зарегистрированной модели
    """
    client = get_client()
    model_uri = f"runs:/{run_id}/{model_path}"
    result = mlflow.register_model(model_uri, model_name)
    print(f"Модель зарегистрирована: {model_name} версия {result.version}")
    return result.version


def transition_model_stage(
    model_name: str = MLFLOW_MODEL_NAME,
    version: Optional[str] = None,
    stage: str = STAGING_STAGE,
    archive_existing: bool = True
) -> Dict[str, Any]:
    """
    Переводим модель в указанную стадию.

    Args:
        model_name: имя модели
        version: версия (если None, берём последнюю)
        stage: целевая стадия
        archive_existing: архивировать существующие модели на этой стадии

    Returns:
        Информация о переходе
    """
    client = get_client()

    if version is None:
        versions = client.get_latest_versions(model_name)
        if not versions:
            raise ValueError(f"Версии для модели {model_name} не найдены")
        version = versions[0].version

    if archive_existing and stage in [PRODUCTION_STAGE, STAGING_STAGE]:
        existing = client.get_latest_versions(model_name, stages=[stage])
        for mv in existing:
            if mv.version != version:
                client.transition_model_version_stage(model_name, mv.version, "Archived")
                print(f"Архивирована версия {mv.version}")

    client.transition_model_version_stage(model_name, version, stage)
    print(f"Версия {version} переведена в {stage}")

    return {"model_name": model_name, "version": version, "stage": stage, "status": "success"}


def get_model_by_stage(model_name: str = MLFLOW_MODEL_NAME, stage: str = PRODUCTION_STAGE) -> Tuple[Optional[Any], Optional[Dict[str, Any]]]:
    """
    Загружаем модель по стадии из MLflow.

    Returns:
        Кортеж (модель, информация) или (None, None) если не найдена
    """
    client = get_client()
    try:
        versions = client.get_latest_versions(model_name, stages=[stage])
        if not versions:
            print(f"Модель {stage} не найдена для {model_name}")
            return None, None

        mv = versions[0]
        run_id = mv.run_id
        version = mv.version

        models_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")
        os.makedirs(models_dir, exist_ok=True)
        version_model_path = os.path.join(models_dir, f"model_v{version}")

        model = None
        try:
            artifacts = client.list_artifacts(run_id)
            pkl_artifact = next((a.path for a in artifacts if a.path.endswith(".pkl") and a.path.startswith("model_")), None)
            if pkl_artifact:
                local_path = client.download_artifacts(run_id, pkl_artifact, models_dir)
                import shutil
                target_path = f"{version_model_path}.pkl"
                if local_path != target_path:
                    shutil.copy(local_path, target_path)
                from pycaret.classification import load_model as pycaret_load
                model = pycaret_load(version_model_path)
                print(f"Загружена PyCaret модель v{version}")
        except Exception as e:
            print(f"Ошибка загрузки PyCaret артефакта: {e}")

        if model is None:
            try:
                model_uri = f"models:/{model_name}/{stage}"
                model = mlflow.sklearn.load_model(model_uri)
                print(f"Загружена sklearn модель v{version}")
            except Exception as e:
                print(f"sklearn загрузка не удалась: {e}")

        if model is None:
            model_uri = f"models:/{model_name}/{stage}"
            model = mlflow.pyfunc.load_model(model_uri)
            print(f"Загружена pyfunc модель v{version}")

        info = {
            "model_name": model_name,
            "version": version,
            "stage": stage,
            "run_id": run_id,
            "creation_timestamp": mv.creation_timestamp,
            "last_updated_timestamp": mv.last_updated_timestamp
        }
        return model, info

    except Exception as e:
        print(f"Ошибка загрузки модели: {e}")
        return None, None


def get_latest_model_version(model_name: str = MLFLOW_MODEL_NAME) -> Optional[str]:
    """Возвращаем последнюю версию модели."""
    client = get_client()
    try:
        versions = client.search_model_versions(f"name='{model_name}'")
        if versions:
            return max(versions, key=lambda v: int(v.version)).version
        return None
    except Exception as e:
        print(f"Ошибка получения последней версии: {e}")
        return None


def get_model_stages(model_name: str = MLFLOW_MODEL_NAME) -> Dict[str, Optional[str]]:
    """Получаем текущие версии модели по стадиям."""
    client = get_client()
    stages = {"Production": None, "Staging": None, "Archived": None, "None": None}
    try:
        for s in stages.keys():
            versions = client.get_latest_versions(model_name, stages=[s])
            if versions:
                stages[s] = versions[0].version
    except Exception as e:
        print(f"Ошибка получения стадий: {e}")
    return stages


def promote_staging_to_production(model_name: str = MLFLOW_MODEL_NAME) -> Dict[str, Any]:
    """Переводим Staging версию модели в Production с архивированием предыдущей Production."""
    client = get_client()
    staging_versions = client.get_latest_versions(model_name, stages=[STAGING_STAGE])
    if not staging_versions:
        raise ValueError(f"Staging модель не найдена для {model_name}")
    staging_version = staging_versions[0].version

    prod_versions = client.get_latest_versions(model_name, stages=[PRODUCTION_STAGE])
    for mv in prod_versions:
        client.transition_model_version_stage(model_name, mv.version, "Archived")
        print(f"Архивирована предыдущая Production версия {mv.version}")

    client.transition_model_version_stage(model_name, staging_version, PRODUCTION_STAGE)
    print(f"Версия {staging_version} продвинута из Staging в Production")

    return {"model_name": model_name, "version": staging_version, "previous_stage": STAGING_STAGE, "new_stage": PRODUCTION_STAGE, "status": "success"}


def list_model_versions(model_name: str = MLFLOW_MODEL_NAME) -> List[Dict[str, Any]]:
    """Список всех версий модели с деталями."""
    client = get_client()
    try:
        versions = client.search_model_versions(f"name='{model_name}'")
        return [{
            "version": v.version,
            "stage": v.current_stage,
            "run_id": v.run_id,
            "status": v.status,
            "creation_timestamp": v.creation_timestamp
        } for v in sorted(versions, key=lambda x: int(x.version), reverse=True)]
    except Exception as e:
        print(f"Ошибка получения списка версий: {e}")
        return []


def get_run_metrics(run_id: str) -> Dict[str, float]:
    """Возвращает метрики MLflow run по ID."""
    client = get_client()
    try:
        run = client.get_run(run_id)
        return run.data.metrics
    except Exception as e:
        print(f"Ошибка получения метрик: {e}")
        return {}
