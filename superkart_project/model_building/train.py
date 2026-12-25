import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import make_column_transformer
from sklearn.pipeline import make_pipeline
import xgboost as xgb
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error, mean_absolute_percentage_error
import joblib
import mlflow

mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000"))
mlflow.set_experiment("superkart-training-experiment")

MODEL_DIR = "superkart_project/deployment"
MODEL_PATH = os.path.join(MODEL_DIR, "superkart_sales_model_v1.joblib")

# Xtrain/Xtest/ytrain/ytest are downloaded from the previous job's artifact
Xtrain = pd.read_csv("Xtrain.csv")
Xtest  = pd.read_csv("Xtest.csv")
ytrain = pd.read_csv("ytrain.csv").squeeze()
ytest  = pd.read_csv("ytest.csv").squeeze()

numeric_features = ["Product_Weight", "Product_Allocated_Area", "Product_MRP", "Store_Age"]
categorical_features = ["Product_Sugar_Content", "Product_Type", "Store_Size",
                        "Store_Location_City_Type", "Store_Type"]

preprocessor = make_column_transformer(
    (StandardScaler(), numeric_features),
    (OneHotEncoder(handle_unknown="ignore"), categorical_features)
)

xgb_model = xgb.XGBRegressor(random_state=42)

param_grid = {
    "xgbregressor__n_estimators": [50, 200],
    "xgbregressor__max_depth": [2, 4],
    "xgbregressor__colsample_bytree": [0.4, 0.6],
    "xgbregressor__colsample_bylevel": [0.4, 0.6],
    "xgbregressor__learning_rate": [0.01, 0.1],
    "xgbregressor__reg_lambda": [0.4, 0.6],
}

model_pipeline = make_pipeline(preprocessor, xgb_model)


def regression_metrics(model, X, y, prefix):
    pred = model.predict(X)
    r2 = r2_score(y, pred)
    n, k = X.shape
    return {
        f"{prefix}_rmse": float(np.sqrt(mean_squared_error(y, pred))),
        f"{prefix}_mae": float(mean_absolute_error(y, pred)),
        f"{prefix}_r2": float(r2),
        f"{prefix}_adj_r2": float(1 - (1 - r2) * (n - 1) / (n - k - 1)),
        f"{prefix}_mape": float(mean_absolute_percentage_error(y, pred)),
    }


with mlflow.start_run():
    grid_search = GridSearchCV(model_pipeline, param_grid, cv=5, scoring="r2", n_jobs=-1)
    grid_search.fit(Xtrain, ytrain)

    # Log every parameter combination as a nested run
    results = grid_search.cv_results_
    for i in range(len(results["params"])):
        with mlflow.start_run(nested=True):
            mlflow.log_params(results["params"][i])
            mlflow.log_metric("mean_test_score", results["mean_test_score"][i])
            mlflow.log_metric("std_test_score", results["std_test_score"][i])

    mlflow.log_params(grid_search.best_params_)

    best_model = grid_search.best_estimator_
    print("Best params:", grid_search.best_params_)

    metrics = {**regression_metrics(best_model, Xtrain, ytrain, "train"),
               **regression_metrics(best_model, Xtest, ytest, "test")}
    mlflow.log_metrics(metrics)
    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    # Save next to app.py so the Streamlit app can load it directly,
    # and log it as an MLflow artifact for traceability
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)
    mlflow.log_artifact(MODEL_PATH, artifact_path="model")
    print(f"Model saved to {MODEL_PATH}")
