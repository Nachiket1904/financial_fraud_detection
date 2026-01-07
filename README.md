
```mermaid
flowchart LR
  %% ============================================
  %% End-to-End Fraud Detection System (Demo)
  %% Training + Serving (5-POD Inference Architecture)
  %% ============================================

  %% ---------------------------
  %% OFFLINE: DATA + TRAINING
  %% ---------------------------
  subgraph OFFLINE["OFFLINE PIPELINE — Data, Preprocessing, Model Build"]
    A["PaySim Dataset\n~6.4M transactions\n~845 fraud cases (highly imbalanced)"]
    B["GPU Preprocessing (RAPIDS)\n- cleaning / type casting\n- basic transforms\n- light feature engineering\n(no aggressive balancing)"]
    C["Train/Test Split\nImbalance retained\nDemo focus: inference performance"]
    D["Model Training: XGBoost\nChosen for:\n- strong baseline performance\n- low-latency inference\n- GPU support"]
    E["Model Artifact Export\n- saved XGBoost model\n- feature schema\n- encoders/metadata"]
    F["Threshold Selection\nFixed threshold = 0.11\nFraud if prob ≥ 0.11"]

    A --> B --> C --> D --> E --> F
  end

  %% ---------------------------
  %% ONLINE: 5-POD SERVING
  %% ---------------------------
  subgraph POD1["POD 1 — Client / Demo UI"]
    UI["Streamlit Demo App\n- Single Txn Prediction\n- Batch Processing\n- Displays prob + label"]
  end

  subgraph POD2["POD 2 — API & Orchestration"]
    API["FastAPI Inference Service\nPOST /predict (single)\nPOST /predict-batch (batch)"]
    VAL["Input Validation\n- schema checks\n- required fields\n- data types"]
    RESP["JSON Output\n{probability, label,\nthreshold=0.11}"]
  end

  subgraph POD3["POD 3 — Real-time Preprocessing & Feature Engineering"]
    FE["Runtime Feature Engineering\n- same transforms as training\n- consistent feature order\nGPU-accelerated via RAPIDS when possible"]
    SCHEMA["Feature Schema + Encoders\n(from offline pipeline)"]
  end

  subgraph POD4["POD 4 — Hardware-aware Model Inference"]
    ROUTE["GPU/CPU Router\nUses GPU if available\nFallback to CPU"]
    GPU["GPU Inference\nXGBoost GPU / RAPIDS stack"]
    CPU["CPU Inference\nXGBoost CPU"]
    DECIDE["Classification Logic\nprobability → fraud/not fraud\nusing threshold 0.11"]
  end

  subgraph POD5["POD 5 — Alerting & Observability"]
    ALERT["Fraud Alert Trigger\nIf fraud:\n- flag txn\n- raise alert event"]
    METRICS["Metrics / Logs\n- latency\n- throughput\n- errors\n- GPU utilization (optional)"]
  end

  %% ---------------------------
  %% Connections: Offline → Online
  %% ---------------------------
  E -->|"Deploy model + schema"| POD3
  F -->|"Deploy threshold"| DECIDE

  %% ---------------------------
  %% Request Flow
  %% ---------------------------
  UI -->|"Transaction JSON\n(single/batch)"| API
  API --> VAL --> FE
  FE <--> SCHEMA
  FE --> ROUTE
  ROUTE --> GPU
  ROUTE --> CPU
  GPU --> DECIDE
  CPU --> DECIDE
  DECIDE --> RESP -->|"Response to UI"| UI

  %% ---------------------------
  %% Alerts + telemetry
  %% ---------------------------
  DECIDE -->|"If Fraud"| ALERT
  API --> METRICS
  FE --> METRICS
  GPU --> METRICS
  CPU --> METRICS
  ALERT --> METRICS
```
