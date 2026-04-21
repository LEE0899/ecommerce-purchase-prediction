import os
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from xgboost import XGBClassifier

from feature_engineering import DEFAULT_FEATURES_PATH, ensure_dummy_feature_data


LEGACY_DATA_PATH = Path(__file__).resolve().parent / "data" / "dummy_data.csv"
DATA_PATH = Path(os.environ.get("TRAINING_DATA_PATH", str(DEFAULT_FEATURES_PATH)))


def resolve_training_data_path() -> Path:
    if DATA_PATH.exists():
        return DATA_PATH

    if DATA_PATH == DEFAULT_FEATURES_PATH:
        return ensure_dummy_feature_data()

    if LEGACY_DATA_PATH.exists():
        return LEGACY_DATA_PATH

    raise FileNotFoundError(f"Training data not found: {DATA_PATH}")


def load_training_data() -> tuple[pd.DataFrame, Path]:
    resolved_path = resolve_training_data_path()
    df = pd.read_csv(resolved_path)
    if "purchase" not in df.columns:
        raise ValueError("The training CSV must include a 'purchase' column.")

    return df, resolved_path


def main() -> None:
    dummy_df, data_path = load_training_data()

    X_dummy = dummy_df.drop("purchase", axis=1)
    y_dummy = dummy_df["purchase"]

    rf_model = RandomForestClassifier(random_state=42)
    rf_model.fit(X_dummy, y_dummy)

    xgb_model = XGBClassifier(
        random_state=42,
        n_estimators=50,
        max_depth=3,
        learning_rate=0.1,
        eval_metric="logloss",
    )
    xgb_model.fit(X_dummy, y_dummy)

    y_pred_rf = rf_model.predict(X_dummy)
    y_prob_rf = rf_model.predict_proba(X_dummy)[:, 1]

    y_pred_xgb = xgb_model.predict(X_dummy)
    y_prob_xgb = xgb_model.predict_proba(X_dummy)[:, 1]

    print(f"Loaded {len(dummy_df)} rows from {data_path.name}")
    print("RandomForest train accuracy:", round(accuracy_score(y_dummy, y_pred_rf), 4))
    print("RandomForest sample probabilities:", y_prob_rf[:10].round(4).tolist())
    print("XGBoost train accuracy:", round(accuracy_score(y_dummy, y_pred_xgb), 4))
    print("XGBoost sample probabilities:", y_prob_xgb[:10].round(4).tolist())


if __name__ == "__main__":
    main()
