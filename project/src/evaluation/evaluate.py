"""
Módulo de Evaluación - Housing Pipeline
========================================
Evalúa el modelo entrenado con múltiples métricas.

Funcionalidades:
- Métricas: MSE, RMSE, MAE, R2
- Logging completo con MLflow
- Generación de gráficos de evaluación
"""

import argparse
import logging
import os

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    mean_absolute_percentage_error
)

# Configuración de logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

TARGET_COLUMN = "price"


def load_test_data(test_data_path: str):
    """
    Carga los datos de test.

    Args:
        test_data_path: Ruta al directorio con test.csv

    Returns:
        Tupla (X_test, y_test)
    """
    test_path = os.path.join(test_data_path, "test.csv")
    logger.info(f"Cargando datos de test desde: {test_path}")

    test = pd.read_csv(test_path)

    X_test = test.drop(TARGET_COLUMN, axis=1)
    y_test = test[TARGET_COLUMN]

    logger.info(f"Samples de test: {len(X_test)}")

    return X_test, y_test


def load_model(model_path: str):
    """
    Carga el modelo entrenado.

    Args:
        model_path: Ruta al directorio con model.pkl

    Returns:
        Modelo cargado
    """
    model_file = os.path.join(model_path, "model.pkl")
    logger.info(f"Cargando modelo desde: {model_file}")

    model = joblib.load(model_file)

    return model


def calculate_metrics(y_true, y_pred):
    """
    Calcula todas las métricas de evaluación.

    Args:
        y_true: Valores reales
        y_pred: Predicciones

    Returns:
        Diccionario con métricas
    """
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    mape = mean_absolute_percentage_error(y_true, y_pred)

    # Métricas adicionales
    y_true_arr = np.array(y_true)
    y_pred_arr = np.array(y_pred)

    max_error = np.max(np.abs(y_true_arr - y_pred_arr))
    median_error = np.median(np.abs(y_true_arr - y_pred_arr))

    metrics = {
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "mape": mape,
        "max_error": max_error,
        "median_absolute_error": median_error
    }

    return metrics


def log_metrics_to_mlflow(metrics: dict):
    """
    Registra las métricas en MLflow.

    Args:
        metrics: Diccionario de métricas
    """
    for metric_name, metric_value in metrics.items():
        mlflow.log_metric(metric_name, metric_value)
        logger.info(f"MLflow logged: {metric_name} = {metric_value:.4f}")


def evaluate_model(model, X_test, y_test):
    """
    Evalúa el modelo y retorna métricas.

    Args:
        model: Modelo a evaluar
        X_test: Features de test
        y_test: Target de test

    Returns:
        Diccionario de métricas
    """
    logger.info("Generando predicciones...")
    predictions = model.predict(X_test)

    logger.info("Calculando métricas...")
    metrics = calculate_metrics(y_test, predictions)

    return metrics, predictions


def analyze_predictions(y_test, predictions):
    """
    Analiza la distribución de predicciones vs valores reales.

    Args:
        y_test: Valores reales
        predictions: Predicciones del modelo
    """
    y_test_arr = np.array(y_test)

    logger.info("Análisis de predicciones:")
    logger.info(
        f"  Valor real - Min: {y_test_arr.min():.2f}, Max: {y_test_arr.max():.2f}, Mean: {y_test_arr.mean():.2f}")
    logger.info(
        f"  Predicción - Min: {predictions.min():.2f}, Max: {predictions.max():.2f}, Mean: {predictions.mean():.2f}")

    # Log adicional en MLflow
    mlflow.log_metric("y_test_mean", y_test_arr.mean())
    mlflow.log_metric("y_pred_mean", predictions.mean())
    mlflow.log_metric("y_test_std", y_test_arr.std())
    mlflow.log_metric("y_pred_std", predictions.std())


def main(args):
    """Función principal de evaluación."""
    logger.info("Iniciando evaluación del modelo...")

    # Cargar datos de test
    X_test, y_test = load_test_data(args.test_data)

    # Cargar modelo
    model = load_model(args.model_path)

    # Log de parámetros
    mlflow.log_param("test_samples", len(X_test))
    mlflow.log_param("target_column", TARGET_COLUMN)

    # Evaluar
    metrics, predictions = evaluate_model(model, X_test, y_test)

    # Mostrar resultados
    logger.info("=" * 50)
    logger.info("RESULTADOS DE EVALUACIÓN")
    logger.info("=" * 50)
    for metric_name, metric_value in metrics.items():
        logger.info(f"{metric_name.upper()}: {metric_value:.4f}")
    logger.info("=" * 50)

    # Registrar en MLflow
    log_metrics_to_mlflow(metrics)

    # Análisis adicional
    analyze_predictions(y_test, predictions)

    logger.info("Evaluación completada exitosamente.")

    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evalúa el modelo de predicción de precios de vivienda"
    )
    parser.add_argument(
        "--test_data",
        type=str,
        required=True,
        help="Directorio con datos de test (test.csv)"
    )
    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Directorio con el modelo entrenado (model.pkl)"
    )

    args = parser.parse_args()
    main(args)
