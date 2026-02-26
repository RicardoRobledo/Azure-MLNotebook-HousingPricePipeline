"""
Módulo de Entrenamiento - Housing Pipeline
===========================================
Entrena un modelo RandomForestRegressor con MLflow tracking.
Incluye preprocesamiento con sklearn Pipeline.
"""

import argparse
import logging
import os

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Configuración de logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Constantes del modelo (configurables via environment variables)
N_ESTIMATORS = int(os.getenv("MODEL_N_ESTIMATORS", "100"))
MAX_DEPTH = os.getenv("MODEL_MAX_DEPTH", None)
MAX_DEPTH = int(MAX_DEPTH) if MAX_DEPTH and MAX_DEPTH != "None" else None
MIN_SAMPLES_SPLIT = int(os.getenv("MODEL_MIN_SAMPLES_SPLIT", "2"))
MIN_SAMPLES_LEAF = int(os.getenv("MODEL_MIN_SAMPLES_LEAF", "1"))
RANDOM_STATE = int(os.getenv("MODEL_RANDOM_STATE", "42"))
N_JOBS = int(os.getenv("MODEL_N_JOBS", "-1"))

TARGET_COLUMN = "price"


def load_training_data(train_data_path: str):
    """Carga los datos de entrenamiento."""
    train_path = os.path.join(train_data_path, "train.csv")
    logger.info(f"Cargando datos de entrenamiento desde: {train_path}")

    train = pd.read_csv(train_path)

    X = train.drop(TARGET_COLUMN, axis=1)
    y = train[TARGET_COLUMN]

    logger.info(f"Features: {list(X.columns)}")
    logger.info(f"Samples de entrenamiento: {len(X)}")

    return X, y


def create_pipeline(X: pd.DataFrame) -> TransformedTargetRegressor:
    """
    Crea el pipeline completo con preprocesamiento y modelo.
    Detecta automáticamente columnas numéricas y categóricas.
    """
    num_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    cat_cols = X.select_dtypes(
        include=["object", "category", "bool", "string"]).columns.tolist()

    logger.info(f"Columnas numéricas: {num_cols}")
    logger.info(f"Columnas categóricas: {cat_cols}")

    num_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="mean")),
        ("scaler", StandardScaler())
    ])

    cat_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    transformers = []
    if num_cols:
        transformers.append(("num", num_pipeline, num_cols))
    if cat_cols:
        transformers.append(("cat", cat_pipeline, cat_cols))

    preprocessor = ColumnTransformer(transformers=transformers)

    model = RandomForestRegressor(
        n_estimators=N_ESTIMATORS,
        max_depth=MAX_DEPTH,
        min_samples_split=MIN_SAMPLES_SPLIT,
        min_samples_leaf=MIN_SAMPLES_LEAF,
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS
    )

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    # TransformedTargetRegressor aplica log1p al target para mejorar el modelo
    final_pipeline = TransformedTargetRegressor(
        regressor=pipeline,
        func=np.log1p,
        inverse_func=np.expm1
    )

    logger.info("Pipeline creado con parámetros:")
    logger.info(f"  n_estimators: {N_ESTIMATORS}")
    logger.info(f"  max_depth: {MAX_DEPTH}")
    logger.info(f"  min_samples_split: {MIN_SAMPLES_SPLIT}")
    logger.info(f"  min_samples_leaf: {MIN_SAMPLES_LEAF}")
    logger.info(f"  random_state: {RANDOM_STATE}")

    return final_pipeline


def save_model(pipeline, model_output: str):
    """Guarda el pipeline entrenado."""
    os.makedirs(model_output, exist_ok=True)

    model_path = os.path.join(model_output, "model.pkl")
    joblib.dump(pipeline, model_path)
    logger.info(f"Pipeline guardado en: {model_path}")


def main(args):
    """Función principal de entrenamiento."""
    logger.info("Iniciando proceso de entrenamiento...")

    mlflow.sklearn.autolog(log_models=False)

    # Cargar datos
    X, y = load_training_data(args.train_data)

    # Log de parámetros
    mlflow.log_param("target_column", TARGET_COLUMN)
    mlflow.log_param("n_features", X.shape[1])
    mlflow.log_param("n_training_samples", X.shape[0])
    mlflow.log_params({
        "n_estimators": N_ESTIMATORS,
        "max_depth": MAX_DEPTH,
        "min_samples_split": MIN_SAMPLES_SPLIT,
        "min_samples_leaf": MIN_SAMPLES_LEAF,
        "random_state": RANDOM_STATE
    })

    # Crear y entrenar pipeline
    pipeline = create_pipeline(X)

    logger.info("Iniciando entrenamiento...")
    pipeline.fit(X, y)
    logger.info("Entrenamiento completado.")

    # Log de feature importances (del RandomForest dentro del pipeline)
    try:
        rf_model = pipeline.regressor_.named_steps["model"]
        preprocessor = pipeline.regressor_.named_steps["preprocessor"]
        feature_names = preprocessor.get_feature_names_out()
        feature_importance = dict(
            zip(feature_names, rf_model.feature_importances_))
        logger.info("Feature importances:")
        for feature, importance in sorted(feature_importance.items(), key=lambda x: x[1], reverse=True):
            logger.info(f"  {feature}: {importance:.4f}")
            mlflow.log_metric(
                f"importance_{feature.replace(' ', '_')}", importance)
    except Exception as e:
        logger.warning(f"No se pudieron registrar feature importances: {e}")

    # Guardar pipeline
    save_model(pipeline, args.model_output)

    logger.info("Proceso de entrenamiento completado exitosamente.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Entrena modelo de predicción de precios de vivienda"
    )
    parser.add_argument("--train_data", type=str, required=True)
    parser.add_argument("--model_output", type=str, required=True)

    args = parser.parse_args()
    main(args)
