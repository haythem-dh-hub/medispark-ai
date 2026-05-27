# MediSpark AI

MediSpark AI is a modular healthcare AI platform for cardiovascular disease prediction on large medical datasets. It separates the Streamlit frontend, Flask REST API, Spark ETL layer, ML training layer, inference, and PostgreSQL persistence so each part can scale independently.

## Architecture Overview

- `frontend/`: Streamlit application and reusable UI components.
- `src/api/`: Flask app factory, route blueprints, services, middleware, and response utilities.
- `src/spark/`: PySpark session singleton, ingestion, quality reporting, transformations, and ML preprocessing pipeline.
- `src/ml/`: XGBoost and TensorFlow training, evaluation, model comparison, and filesystem registry.
- `src/inference/`: Runtime predictor that loads the best registered model.
- `src/database/`: PostgreSQL connection helpers, lightweight models, and repositories.
- `data/`, `models/`, `reports/`: runtime storage for raw uploads, Parquet datasets, trained artifacts, and generated reports.

## Project Structure

```text
medispark-ai/
├── frontend/
│   ├── streamlit_app.py
│   ├── pages/
│   └── components/
├── src/
│   ├── api/
│   ├── spark/
│   ├── ml/
│   ├── inference/
│   ├── database/
│   └── config/
├── models/
├── data/
│   ├── raw/
│   └── processed/
├── reports/
├── requirements.txt
├── README.md
└── docker-compose.yml
```

## Setup

```bash
cd medispark-ai
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

Start PostgreSQL locally or use Docker Compose:

```bash
docker compose up --build
```

The Streamlit upload limit is configured to 4 GB for large Parquet files. Runtime datasets, model artifacts, reports, and `.env` files are ignored by git and Docker build context so the repository stays lightweight for clients to clone.

Local API:

```bash
set PYTHONPATH=%CD%
python -m src.api.app
```

Local Streamlit frontend:

```bash
set PYTHONPATH=%CD%
streamlit run frontend/streamlit_app.py
```

## API Documentation

Base URL: `http://localhost:5000`

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `POST` | `/api/data/upload` | Upload CSV, Excel, JSON, or Parquet data. Multipart field: `file`; optional form field: `label_column`. |
| `GET` | `/api/data/records` | Paginated records. Query params: `page`, `page_size`, repeated `columns`, and Spark SQL `filter`. |
| `GET` | `/api/data/quality` | Data quality report with schema, null counts, missing percentages, and distributions. |
| `POST` | `/api/model/train` | Train selected models. JSON: `{"models":["xgboost","tensorflow"],"label_column":"target"}`. |
| `GET` | `/api/model/metrics` | Latest metrics and model comparison. |
| `POST` | `/api/model/predict` | Predict one patient risk score. JSON: `{"patient_data": {...}}`. |
| `GET` | `/api/model/compare` | Model comparison table sorted by ROC-AUC. |

## Spark Setup

MediSpark AI uses a singleton Spark session configured by environment variables:

- `SPARK_MASTER`, default `local[*]`
- `SPARK_DRIVER_MEMORY`, default `4g`
- `SPARK_EXECUTOR_MEMORY`, default `4g`
- `SPARK_SHUFFLE_PARTITIONS`, default `64`
- `CACHE_DATAFRAMES`, default `false`; enable only when the cluster has enough memory.
- `RUN_FULL_PREPROCESSING_ON_UPLOAD`, default `false`; keep upload fast and run training preprocessing later.
- `QUALITY_DISTRIBUTION_COLUMNS`, default `6`; limits expensive distribution profiling on wide datasets.

Uploaded data is loaded as Spark DataFrames and made queryable through:

```python
df.createOrReplaceTempView("records")
```

The processed dataset is saved as Parquet in `data/processed/cardio_records.parquet`.

For large Parquet files, upload uses fast ingestion by default: it writes optimized Parquet and generates a bounded quality profile without fitting the full Spark ML feature pipeline in the request. Set `RUN_FULL_PREPROCESSING_ON_UPLOAD=true` only when you intentionally want upload to run duplicate removal, IQR filtering, and Spark ML feature assembly immediately.

## Model Training

The training service loads the processed Spark dataset, removes Spark vector columns, and converts to pandas only for model training. If the dataset exceeds `MAX_TRAINING_ROWS` records, the Spark DataFrame is sampled before pandas conversion.

Implemented models:

- XGBoost classifier with histogram tree method and imbalance-aware `scale_pos_weight`.
- TensorFlow/Keras neural network with Dense, BatchNormalization, Dropout, EarlyStopping, ReduceLROnPlateau, and ModelCheckpoint.

Evaluation includes accuracy, precision, recall, F1-score, ROC-AUC, confusion matrix, ROC curves, and model comparison. The best model is selected automatically using ROC-AUC and written to `models/registry.json`.

## Streamlit Pages

- Dashboard Page: system overview, dataset metrics, model metrics.
- Data Ingestion Page: uploader, upload status, schema preview, row count.
- Dataset Explorer Page: paginated table, Spark SQL filter, null analysis, current-page CSV export.
- Model Training Page: model training, evaluation metrics, confusion matrix.
- Prediction Page: patient input form, risk score, confidence score, model used.
- Analytics Dashboard Page: distributions, prevalence, risk histogram, correlation heatmap.

## Scalability Notes

- Spark handles ETL, filtering, quality checks, caching, repartitioning, and Parquet output.
- Streamlit requests only paginated API data and never loads the full dataset into memory.
- Previews are capped with `PREVIEW_LIMIT`, default `1000`.
- Large training datasets are sampled before pandas conversion for memory safety.
- Runtime secrets and configuration belong in environment variables, not source code.
- PostgreSQL persistence is accessed through repositories to keep storage concerns isolated.

## Screenshot Placeholders

Add screenshots after running the app:

- `reports/screenshots/dashboard.png`
- `reports/screenshots/data-ingestion.png`
- `reports/screenshots/dataset-explorer.png`
- `reports/screenshots/model-training.png`
- `reports/screenshots/prediction.png`
- `reports/screenshots/analytics.png`
