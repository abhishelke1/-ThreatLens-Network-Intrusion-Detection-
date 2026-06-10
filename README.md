# 🛡️ ThreatLens — Network Intrusion Detection System (IDS)

ThreatLens is an end-to-end, machine learning-powered Network Intrusion Detection System built on the **NSL-KDD** dataset. It processes network connection metadata, applies feature engineering to prune redundancy, trains high-performing classification models, and exposes prediction capabilities through a FastAPI backend and an interactive Streamlit dashboard.

---

## 🚀 Key Features

* **Advanced Preprocessing**: Assigns standard NSL-KDD columns, applies label encoding to categorical fields, handles severe class imbalances using **SMOTE** (on training data), and normalizes numerical attributes.
* **Correlation Pruning**: Automatically drops features with high redundancy ($r > 0.95$) to improve model performance and training velocity.
* **Engineered Insights**: Incorporates three engineered features to flag suspicious traffic properties:
  * `byte_ratio`: Measures traffic asymmetry (source vs. destination bytes).
  * `connection_rate`: Measures destination port/service scanning intensity.
  * `error_rate`: Combines SYN/REJ network connection errors.
* **Multi-Model Pipeline**: Compares **XGBoost**, **Random Forest**, and **Isolation Forest** (unsupervised anomaly detection) under 5-fold cross-validation.
* **FastAPI Backend**: Serves predictions via a low-latency REST API with threat tags, confidence scores, and dynamically generated risk factors.
* **Rich Streamlit Dashboard**: Renders manual inspection forms, CSV batch uploads, classification distributions, and model performance metrics (confusion matrices and feature importances).

---

## 📁 Project Structure

```
ThreatLens/
├── data/                      # Raw NSL-KDD dataset (.txt format)
│   ├── KDDTrain+.txt
│   └── KDDTest+.txt
├── models/                    # Serialized models and configurations
│   ├── threat_model.pkl       # Best performing model (XGBoost)
│   ├── scaler.pkl             # Fitted StandardScaler
│   ├── label_encoders.pkl     # Categorical label encoders
│   ├── cat_to_int.pkl         # Category to index mapping
│   ├── feature_names.pkl      # Features used by the model
│   └── metrics.json           # Detailed evaluation logs
├── download_data.py           # Fetches dataset from repository
├── preprocess.py              # Step 1: Preprocessing pipeline
├── feature_engineering.py     # Step 2: Feature correlation & engineering
├── train.py                   # Step 3: Model training & evaluation (Oversampling & CV)
├── main.py                    # Step 4: FastAPI REST API service
├── dashboard.py               # Step 5: Interactive Streamlit UI
├── FINDINGS.md                # Step 6: Detailed model analysis and production recommendations
├── requirements.txt           # Pinned project dependencies
└── README.md                  # Project documentation (this file)
```

---

## 🛠️ Setup & Installation

### 1. Install Dependencies
Clone the repository and install the dependencies from `requirements.txt`:
```bash
pip install -r requirements.txt
```

### 2. Download Dataset
Run the download script to fetch the train and test files:
```bash
python download_data.py
```

### 3. Train the Models
Execute the training script to preprocess the data, apply feature engineering, and run Stratified 5-Fold Cross-Validation on the classifiers:
```bash
python train.py
```
This saves all model assets and performance metrics under the `models/` directory.

---

## 🖥️ Running the Application

### 1. Launch FastAPI Backend
Start the Uvicorn web server to host the API endpoints:
```bash
uvicorn main:app --port 8000
```
The API docs will be available at `http://127.0.0.1:8000/docs`.

### 2. Launch Streamlit UI
Run the frontend dashboard to monitor threats interactively:
```bash
streamlit run dashboard.py --server.port 8501
```
Open `http://localhost:8501` in your browser.

---

## 🔌 API Documentation

### `GET /health`
* **Description**: Returns server status and details on the loaded model.
* **Response**:
```json
{
  "status": "healthy",
  "model_loaded": true,
  "model_type": "XGBClassifier"
}
```

### `GET /stats`
* **Description**: Returns full metric reports (accuracies, recalls, F1 scores, and confusion matrices) from `metrics.json`.

### `POST /predict`
* **Description**: Predicts the class category of a network connection request.
* **Payload**:
```json
{
  "duration": 0.0,
  "protocol_type": "tcp",
  "service": "http",
  "flag": "SF",
  "src_bytes": 220.0,
  "dst_bytes": 1200.0,
  "land": 0.0,
  "wrong_fragment": 0.0,
  "urgent": 0.0
}
```
* **Response**:
```json
{
  "threat_category": "Normal",
  "confidence": 0.9973,
  "is_threat": false,
  "top_risk_factors": [
    "connection_rate",
    "byte_ratio",
    "dst_bytes"
  ]
}
```

---

## 📊 Champion Model Metrics (XGBoost)

* **Overall Test Accuracy**: **79.72%**
* **Weighted Test F1-Score**: **76.40%**
* **Area Under ROC**: **96.33%**
* **CV Training Accuracy**: **99.97%**
* **False Positive Rate**: **30.97%**

### Multiclass Test Metrics
| Category | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Normal** | 70.38% | 97.22% | 81.65% | 9,711 |
| **DoS** | 96.56% | 83.08% | 89.31% | 7,458 |
| **Probe** | 84.52% | 82.07% | 83.28% | 2,421 |
| **R2L** | 97.36% | 12.06% | 21.45% | 2,754 |
| **U2R** | 75.00% | 7.50% | 13.64% | 200 |
