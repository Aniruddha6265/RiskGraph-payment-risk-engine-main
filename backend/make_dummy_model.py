import json
from pathlib import Path
import numpy as np
import xgboost as xgb

config_path = Path("model/feature_config.json")
with open(config_path, "r") as f:
    config = json.load(f)

features = config["feature_order"]
print(f"Found {len(features)} features: {features}")

# Generate synthetic data matching the exact 19-feature order
rng = np.random.default_rng(42)
X = rng.random((100, len(features)))
y = rng.integers(0, 2, size=100)

dtrain = xgb.DMatrix(X, label=y, feature_names=features)
params = {
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "max_depth": 3,
    "eta": 0.1,
}
model = xgb.train(params, dtrain, num_boost_round=10)

output_path = Path("model/final_risk_model.json")
model.save_model(output_path)
print(f"Saved placeholder model to {output_path.resolve()}")