"""
Azure ML Training Pipeline - Housing Price Prediction
======================================================
Pipeline con MLflow tracking para entrenamiento de modelo de predicción
de precios de vivienda con preparación de datos, entrenamiento y evaluación.

Buenas prácticas implementadas:
- Configuración externalizada via variables de entorno
- Manejo de errores robusto
- MLflow autolog habilitado
- Seguridad mediante DefaultAzureCredential (soporta Managed Identity)
- Registro de modelo automático
"""

import os
import logging
from pathlib import Path

from azure.ai.ml import MLClient, command, dsl, Input, Output
from azure.ai.ml.entities import Environment, AmlCompute
from azure.ai.ml.constants import AssetTypes
from azure.identity import DefaultAzureCredential
from azure.core.exceptions import ResourceNotFoundError

# ======================================================
# Configuración de Logging
# ======================================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# ======================================================
# Configuración del Pipeline (Variables de Entorno)
# ======================================================


class PipelineConfig:
    """Configuración centralizada del pipeline."""

    # Compute
    COMPUTE_NAME = os.getenv("AML_COMPUTE_NAME", "cpu-cluster")
    COMPUTE_SIZE = os.getenv("AML_COMPUTE_SIZE", "STANDARD_DS3_V2")
    COMPUTE_MIN_INSTANCES = int(os.getenv("AML_COMPUTE_MIN_INSTANCES", "0"))
    COMPUTE_MAX_INSTANCES = int(os.getenv("AML_COMPUTE_MAX_INSTANCES", "2"))
    COMPUTE_IDLE_TIME = int(os.getenv("AML_COMPUTE_IDLE_TIME", "120"))

    # Environment
    ENV_NAME = os.getenv("AML_ENV_NAME", "housing-env")
    ENV_IMAGE = os.getenv(
        "AML_ENV_IMAGE",
        "mcr.microsoft.com/azureml/openmpi4.1.0-ubuntu20.04"
    )

    # Dataset
    DATA_ASSET_NAME = os.getenv("AML_DATA_ASSET_NAME", "housing_data_test")
    DATA_ASSET_VERSION = os.getenv("AML_DATA_ASSET_VERSION", "1")

    # Experiment
    EXPERIMENT_NAME = os.getenv(
        "AML_EXPERIMENT_NAME", "housing-training-pipeline")

    # Paths (relativos al directorio del pipeline)
    BASE_PATH = Path(__file__).parent.parent
    ENV_PATH = BASE_PATH / "environment" / "conda.yaml"
    SRC_PATH = BASE_PATH / "src"


def get_ml_client() -> MLClient:
    """
    Crea cliente de Azure ML con autenticación segura.
    Soporta DefaultAzureCredential que maneja:
    - Managed Identity (en Azure)
    - Azure CLI (desarrollo local)
    - Environment Variables
    - VS Code / Azure PowerShell
    """
    try:
        credential = DefaultAzureCredential()
        ml_client = MLClient.from_config(credential=credential)
        logger.info(f"Conectado a workspace: {ml_client.workspace_name}")
        return ml_client
    except Exception as e:
        logger.error(f"Error conectando a Azure ML: {e}")
        raise


def ensure_compute_exists(ml_client: MLClient, config: PipelineConfig) -> str:
    """Crea el cluster de compute si no existe."""
    try:
        ml_client.compute.get(config.COMPUTE_NAME)
        logger.info(f"Compute '{config.COMPUTE_NAME}' ya existe.")
    except ResourceNotFoundError:
        logger.info(f"Creando compute '{config.COMPUTE_NAME}'...")
        compute = AmlCompute(
            name=config.COMPUTE_NAME,
            size=config.COMPUTE_SIZE,
            min_instances=config.COMPUTE_MIN_INSTANCES,
            max_instances=config.COMPUTE_MAX_INSTANCES,
            idle_time_before_scale_down=config.COMPUTE_IDLE_TIME
        )
        ml_client.compute.begin_create_or_update(compute).result()
        logger.info("Compute creado correctamente.")

    return config.COMPUTE_NAME


def register_environment(ml_client: MLClient, config: PipelineConfig) -> Environment:
    """Registra el environment de conda."""
    env = Environment(
        name=config.ENV_NAME,
        description="Housing training environment with MLflow",
        conda_file=str(config.ENV_PATH),
        image=config.ENV_IMAGE
    )
    registered_env = ml_client.environments.create_or_update(env)
    logger.info(
        f"Environment registrado: {registered_env.name}:{registered_env.version}")
    return registered_env


def create_pipeline_components(config: PipelineConfig, env_name: str, compute_name: str):
    """
    Define los componentes del pipeline.
    Retorna los componentes de preparación, entrenamiento y evaluación.
    """

    # Componente de Preparación de Datos
    prep_component = command(
        name="prepare_data",
        display_name="Preparar Datos",
        description="Divide los datos en train/test y realiza limpieza",
        code=str(config.SRC_PATH / "data"),
        command=(
            "python prepare_data.py "
            "--input_data ${{inputs.raw_data}} "
            "--train_output ${{outputs.train_data}} "
            "--test_output ${{outputs.test_data}}"
        ),
        inputs={
            "raw_data": Input(type=AssetTypes.URI_FILE)
        },
        outputs={
            "train_data": Output(
                type=AssetTypes.URI_FOLDER,
                path="azureml://datastores/testsaresource/paths/housing/train/"
            ),
            "test_data": Output(
                type=AssetTypes.URI_FOLDER,
                path="azureml://datastores/testsaresource/paths/housing/test/"
            )
        },
        environment=env_name,
        compute=compute_name
    )

    # Componente de Entrenamiento
    train_component = command(
        name="train_model",
        display_name="Entrenar Modelo",
        description="Entrena RandomForestRegressor con MLflow tracking",
        code=str(config.SRC_PATH / "training"),
        command=(
            "python train.py "
            "--train_data ${{inputs.train_data}} "
            "--model_output ${{outputs.model}}"
        ),
        inputs={
            "train_data": Input(type=AssetTypes.URI_FOLDER)
        },
        outputs={
            "model": Output(
                type=AssetTypes.URI_FOLDER,
                path="azureml://datastores/testsaresource/paths/housing/model/"
            )
        },
        environment=env_name,
        compute=compute_name
    )

    # Componente de Evaluación
    eval_component = command(
        name="evaluate_model",
        display_name="Evaluar Modelo",
        description="Evalúa el modelo con métricas MSE, RMSE, MAE, R2",
        code=str(config.SRC_PATH / "evaluation"),
        command=(
            "python evaluate.py "
            "--test_data ${{inputs.test_data}} "
            "--model_path ${{inputs.model}}"
        ),
        inputs={
            "test_data": Input(type=AssetTypes.URI_FOLDER),
            "model": Input(type=AssetTypes.URI_FOLDER)
        },
        environment=env_name,
        compute=compute_name
    )

    return prep_component, train_component, eval_component


def build_pipeline(config: PipelineConfig, prep_component, train_component, eval_component):
    """Construye el pipeline completo."""

    @dsl.pipeline(
        name="housing-training-pipeline",
        description="Pipeline de entrenamiento de modelo de housing con MLflow",
        default_compute=config.COMPUTE_NAME
    )
    def housing_pipeline(raw_data: Input):
        """
        Pipeline de entrenamiento de precios de vivienda.

        Args:
            raw_data: Dataset de entrada con los datos de vivienda
        """
        # Paso 1: Preparar datos
        prep_step = prep_component(raw_data=raw_data)

        # Paso 2: Entrenar modelo
        train_step = train_component(
            train_data=prep_step.outputs.train_data
        )

        # Paso 3: Evaluar modelo
        eval_step = eval_component(
            test_data=prep_step.outputs.test_data,
            model=train_step.outputs.model
        )

        return {
            "trained_model": train_step.outputs.model
        }

    return housing_pipeline


def main():
    """Punto de entrada principal del pipeline."""
    logger.info("Iniciando pipeline de entrenamiento de Housing...")

    # Configuración
    config = PipelineConfig()

    # Conectar a Azure ML
    ml_client = get_ml_client()

    # Asegurar que existe el compute
    compute_name = ensure_compute_exists(ml_client, config)

    # Registrar environment
    registered_env = register_environment(ml_client, config)
    env_name = f"azureml:{registered_env.name}:{registered_env.version}"

    # Crear componentes
    prep_component, train_component, eval_component = create_pipeline_components(
        config, env_name, compute_name
    )

    # Construir pipeline
    housing_pipeline = build_pipeline(
        config, prep_component, train_component, eval_component)

    # Instanciar pipeline con datos de entrada
    data_asset_path = f"azureml:{config.DATA_ASSET_NAME}:{config.DATA_ASSET_VERSION}"
    pipeline_job = housing_pipeline(
        raw_data=Input(type=AssetTypes.URI_FILE, path=data_asset_path)
    )

    # Configurar experiment y MLflow
    pipeline_job.experiment_name = config.EXPERIMENT_NAME
    pipeline_job.settings.default_compute = compute_name

    # Enviar pipeline
    returned_job = ml_client.jobs.create_or_update(pipeline_job)

    logger.info(f"Pipeline enviado exitosamente!")
    logger.info(f"Job ID: {returned_job.name}")
    logger.info(f"Experiment: {config.EXPERIMENT_NAME}")
    logger.info(f"Studio URL: {returned_job.studio_url}")

    return returned_job


if __name__ == "__main__":
    main()
