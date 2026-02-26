"""
Módulo de Preparación de Datos - Housing Pipeline
==================================================
Realiza la limpieza y división de datos para entrenamiento.

Funcionalidades:
- Limpieza de valores nulos
- División estratificada train/test
- Logging de métricas con MLflow
"""

import argparse
import logging
import os

import mlflow
import pandas as pd
from sklearn.model_selection import train_test_split

# Configuración de logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Constantes
TEST_SIZE = 0.2
RANDOM_STATE = 42


def load_and_clean_data(input_path: str) -> pd.DataFrame:
    """
    Carga y limpia el dataset.

    Args:
        input_path: Ruta al archivo CSV de entrada

    Returns:
        DataFrame limpio
    """
    logger.info(f"Cargando datos desde: {input_path}")
    df = pd.read_csv(input_path)

    initial_rows = len(df)
    logger.info(f"Filas iniciales: {initial_rows}")

    # Eliminar filas con valores nulos
    df = df.dropna()

    rows_after_clean = len(df)
    rows_dropped = initial_rows - rows_after_clean
    logger.info(f"Filas eliminadas (nulos): {rows_dropped}")
    logger.info(f"Filas finales: {rows_after_clean}")

    return df, initial_rows, rows_dropped


def split_data(df: pd.DataFrame, test_size: float, random_state: int):
    """
    Divide el dataset en train y test.

    Args:
        df: DataFrame a dividir
        test_size: Proporción de datos para test
        random_state: Semilla para reproducibilidad

    Returns:
        Tupla (train, test)
    """
    train, test = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state
    )

    logger.info(f"Train size: {len(train)}")
    logger.info(f"Test size: {len(test)}")

    return train, test


def save_datasets(train: pd.DataFrame, test: pd.DataFrame,
                  train_output: str, test_output: str):
    """
    Guarda los datasets en las rutas especificadas.

    Args:
        train: DataFrame de entrenamiento
        test: DataFrame de test
        train_output: Directorio de salida para train
        test_output: Directorio de salida para test
    """
    os.makedirs(train_output, exist_ok=True)
    os.makedirs(test_output, exist_ok=True)

    train_path = os.path.join(train_output, "train.csv")
    test_path = os.path.join(test_output, "test.csv")

    train.to_csv(train_path, index=False)
    test.to_csv(test_path, index=False)

    logger.info(f"Train guardado en: {train_path}")
    logger.info(f"Test guardado en: {test_path}")


def main(args):
    """Función principal de preparación de datos."""
    logger.info("Iniciando preparación de datos...")

    # Cargar y limpiar datos
    df, initial_rows, rows_dropped = load_and_clean_data(args.input_data)

    # Dividir datos
    train, test = split_data(df, TEST_SIZE, RANDOM_STATE)

    # Guardar datasets
    save_datasets(train, test, args.train_output, args.test_output)

    # Logging con MLflow
    mlflow.log_param("test_size", TEST_SIZE)
    mlflow.log_param("random_state", RANDOM_STATE)
    mlflow.log_metric("initial_rows", initial_rows)
    mlflow.log_metric("rows_dropped", rows_dropped)
    mlflow.log_metric("train_samples", len(train))
    mlflow.log_metric("test_samples", len(test))
    mlflow.log_metric("total_features", len(df.columns))

    logger.info("Preparación de datos completada exitosamente.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Prepara datos para el pipeline de entrenamiento"
    )
    parser.add_argument(
        "--input_data",
        type=str,
        required=True,
        help="Ruta al archivo CSV de entrada"
    )
    parser.add_argument(
        "--train_output",
        type=str,
        required=True,
        help="Directorio de salida para datos de entrenamiento"
    )
    parser.add_argument(
        "--test_output",
        type=str,
        required=True,
        help="Directorio de salida para datos de test"
    )

    args = parser.parse_args()
    main(args)
