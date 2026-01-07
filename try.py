import json
import requests

INFERENCE_URL = "http://127.0.0.1:8000/predict_batch"
DATA_PATH = "synthetic/synthetic_data.json"

with open(DATA_PATH) as f:
    rows = json.load(f)

# Remove label before sending
for r in rows:
    r.pop("is_fraud", None)

payload = {"rows": rows}

resp = requests.post(INFERENCE_URL, json=payload)
resp.raise_for_status()

out = resp.json()
print("Inference response:")
print(json.dumps(out, indent=2))
print(f"✅ Inference completed on {len(rows)} rows")