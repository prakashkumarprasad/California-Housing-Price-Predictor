import pandas as pd
import joblib
from sklearn.metrics import root_mean_squared_error

MODEL_FILE = "model/model.pkl"
PIPELINE_FILE = "model/pipeline.pkl"
INPUT_FILE = "data/input.csv"
OUTPUT_FILE = "data/output.csv"



model = joblib.load(MODEL_FILE)
pipeline = joblib.load(PIPELINE_FILE)

input_data = pd.read_csv(INPUT_FILE)

has_labels = "median_house_value" in input_data.columns and input_data["median_house_value"].notna().all()
features = input_data.drop(columns=["median_house_value"]) if has_labels else input_data.copy()

transformed_input = pipeline.transform(features)
predictions = model.predict(transformed_input)

result = features.copy()
result["predicted_median_house_value"] = predictions

if has_labels:
    rmse = root_mean_squared_error(input_data["median_house_value"], predictions)
    print(f"RMSE on this input set: {rmse:.0f}")
    result["actual_median_house_value"] = input_data["median_house_value"].values

result.to_csv(OUTPUT_FILE, index=False)
print(f"Inference complete. Results saved to {OUTPUT_FILE}")



