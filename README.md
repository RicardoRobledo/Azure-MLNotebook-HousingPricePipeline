# 🏠 Housing Price Prediction — Azure ML Pipeline

Machine Learning pipeline on Azure ML to predict housing prices, with full MLflow tracking.

> **Dataset:** [Housing Price – Kaggle](https://www.kaggle.com/datasets/jenyraja/housing-price)

---

## 📁 Project Structure

```
project/
├── environment/
│   └── conda.yaml              # Conda environment dependencies
├── pipeline/
│   └── training_pipeline.py    # Pipeline definition and execution
└── src/
    ├── data/
    │   └── prepare_data.py     # Data cleaning and splitting
    ├── training/
    │   └── train.py            # Model training
    └── evaluation/
        └── evaluate.py         # Evaluation and metrics
```

---

## ⚙️ What does this pipeline do?

The pipeline is divided into **3 sequential steps**:

### 1. `prepare_data.py` — Data Preparation
- Loads the input CSV from the Azure ML datastore
- Drops rows with null values
- Splits data into **train (80%)** and **test (20%)** with `random_state=42`
- Saves both splits as CSV back to the datastore
- Logs metrics to MLflow: `initial_rows`, `rows_dropped`, `train_samples`, `test_samples`

### 2. `train.py` — Model Training
- Automatically detects **numeric** and **categorical** columns
- Applies preprocessing via `sklearn.Pipeline`:
  - Numeric: `SimpleImputer(mean)` + `StandardScaler`
  - Categorical: `SimpleImputer(most_frequent)` + `OneHotEncoder`
- Trains a `RandomForestRegressor` with configurable hyperparameters
- Applies log transformation to the target (`log1p/expm1`) via `TransformedTargetRegressor` to improve predictions
- Logs feature importances and parameters to MLflow
- Saves the model as `model.pkl` using `joblib`

### 3. `evaluate.py` — Model Evaluation
- Loads the trained model and test data
- Generates predictions and computes full metrics
- Logs everything to MLflow

---

## 📊 Model Results

| Metric | Value |
|--------|-------|
| **R²** | 0.5968 |
| **MAE** | 1,021,590.30 |
| **RMSE** | 1,427,586.10 |
| **MSE** | 2,038,002,075,536.91 |
| **MAPE** | 20.91% |
| **Max Error** | 5,856,296.55 |
| **Median Absolute Error** | 738,996.03 |
| **Prediction Mean** | 4,646,858.36 |
| **Actual Mean** | 5,007,536.70 |

> The model explains ~60% of price variance. A MAPE of 20.9% indicates moderate relative error, with room for improvement through hyperparameter tuning or additional feature engineering.

---

## 🧪 Environment (`conda.yaml`)

| Library | Version |
|---------|---------|
| Python | 3.10 |
| scikit-learn | 1.3.2 |
| pandas | 2.1.1 |
| numpy | 1.26.2 |
| mlflow | 2.9.2 |
| azureml-mlflow | 1.56.0 |
| azure-ai-ml | 1.12.0 |
| azure-identity | 1.15.0 |

---

## 📈 MLflow Tracking

Each pipeline step automatically logs to MLflow:

- **Parameters:** model hyperparameters, split sizes, columns used
- **Metrics:** R², MAE, RMSE, MSE, MAPE, feature importances
- **Artifacts:** trained model (`model.pkl`)

You can visualize experiments in **Azure ML Studio → Experiments → `housing-training-pipeline`**.
