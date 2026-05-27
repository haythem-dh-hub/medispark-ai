"""XGBoost training entrypoint."""

from typing import Any

from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.ml.evaluation import classification_metrics, roc_curve_points, save_feature_importance_chart
from src.ml.model_registry import save_sklearn_artifact
from src.ml.preprocessing import TrainingData


def train_xgboost(data: TrainingData) -> dict[str, Any]:
    """Train and evaluate an XGBoost binary classifier."""

    negative = max((data.y_train == 0).sum(), 1)
    positive = max((data.y_train == 1).sum(), 1)
    classifier = XGBClassifier(
        n_estimators=150,
        max_depth=5,
        learning_rate=0.06,
        subsample=0.85,
        colsample_bytree=0.85,
        eval_metric="logloss",
        tree_method="hist",
        scale_pos_weight=negative / positive,
        random_state=42,
    )
    classifier.fit(data.x_train, data.y_train)
    probabilities = classifier.predict_proba(data.x_test)[:, 1]
    metrics = classification_metrics(data.y_test, probabilities)
    save_feature_importance_chart(classifier.feature_importances_.tolist(), "xgboost")
    pipeline = Pipeline([("preprocessor", data.preprocessor), ("model", classifier)])
    save_sklearn_artifact(
        pipeline,
        "xgboost",
        {"metrics": metrics, "features": data.feature_columns, "label": data.label_column},
    )
    return {"metrics": metrics, "roc_curve": roc_curve_points(data.y_test, probabilities)}
