# Brisbane River Basin Water Quality Monitor & Predictor

An end-to-end Machine Learning pipeline and web application designed to evaluate water potability and safety. The project analyzes a real-world telemetry dataset of environmental observations from the Brisbane River Basin, trains a high-precision classification model, and hosts an interactive glassmorphic web dashboard for testing.

---

## 📊 Dataset & Features

The model is trained on the Brisbane Water Quality dataset (`brisbane_water_quality.csv`) which contains **30,894 entries** and **20 raw columns** consisting of physical sensor readings and data validation flags.

The dataset can be downloaded or referenced from the following sources:
*   **Kaggle**: [Water Quality Monitoring Dataset by Dan Becker](https://www.kaggle.com/datasets/dansbecker/water-quality-monitoring-dataset)
*   **Official Source**: [Queensland Government Open Data Portal - Colmslie Monitoring Buoy](https://www.data.qld.gov.au/dataset/brisbane-river-colmslie-site-water-quality-monitoring-buoy)

### Data Dictionary

| Parameter | Type | Description |
| :--- | :--- | :--- |
| **pH** | Float | Acidity/Basicity of water (Neutral is 7.0) |
| **Turbidity** | Float | Water clarity measured in NTU (suspended solids index) |
| **Dissolved Oxygen** | Float | Amount of oxygen dissolved in water (mg/L) |
| **Dissolved Oxygen (%Saturation)** | Float | Percentage saturation of oxygen in water |
| **Temperature** | Float | Water temperature in Celsius (°C) |
| **Salinity** | Float | Dissolved salt content in water |
| **Specific Conductance** | Float | Water's ability to pass electrical flow |
| **Chlorophyll** | Float | Green pigment concentration indicating algae presence |
| **Average Water Speed** | Float | Surface water flow velocity |
| **Average Water Direction** | Float | Water flow direction vector in degrees |

---

## ⚙️ Data Preprocessing & Target Definition

Before training, the dataset goes through a robust preprocessing pipeline:
1. **Column Cleanup**: Whitespaces are stripped from headers. `Timestamp` and `Record number` metadata are dropped.
2. **Quality Flag Removal**: Sensor validation quality flag columns (e.g. `pH [quality]`, `Turbidity [quality]`) are dropped.
3. **Missing Value Imputation**: Missing records are imputed using a **K-Nearest Neighbors (KNN) Imputer** ($k=5$) to maintain structural integrity.
4. **Target Variable Construction**: A binary safety classification target variable (`Target`) is constructed based on regional safety thresholds:
   - **Potable / Good Quality (1)**:
     - pH is within the neutral range $[6.5, 8.5]$
     - Turbidity is within safe limits $\le 5.0$ NTU
     - Dissolved Oxygen is $\ge 5.0$ mg/L
   - **Non-Potable / Poor Quality (0)**: Fails any of the above safety constraints.
   
*This yields a class distribution of **26,317 good quality** and **4,577 poor quality** samples.*

---

## 📈 Machine Learning Models & Metrics

Two classification models were evaluated using an 80/20 train/test stratified split:

### 1. XGBoost Classifier (Full Feature Set)
Trains on all 10 physical and flow features.
* **Accuracy**: **99.76%**
* **Classification Report**:
  ```text
                precision    recall  f1-score   support
             0       0.99      0.99      0.99       915
             1       1.00      1.00      1.00      5264
  ```

### 2. Random Forest Classifier (Sensor-Only Feature Set)
Trains on only **pH** and **Turbidity** (representing standard, cost-effective telemetry sensors). This model is deployed for the interactive web app to minimize user input friction.
* **Accuracy**: **99.45%**
* **Classification Report**:
  ```text
                precision    recall  f1-score   support
             0       0.98      0.98      0.98       915
             1       1.00      1.00      1.00      5264
  ```

---

## 🚀 Setup & Execution Instructions

### Prerequisites
Make sure you have Python 3.10+ installed. Install dependencies using pip:
```bash
pip install pandas numpy scikit-learn joblib flask xgboost
```

### 1. Training the Model
Run the automated training script to perform preprocessing, train the Random Forest model, and serialize the assets:
```bash
python train.py
```
This generates:
* `model.pkl`: Serialized Random Forest model.
* `scaler.pkl`: Serialized Standard Scaler for inference normalization.

### 2. Running the Web Application
Launch the Flask development server to test predictions:
```bash
python app.py
```
After running, open your web browser and navigate to:
```url
http://127.0.0.1:5000/
```

---

## 💻 Web App Interface Features
* **Glassmorphism Card Design**: Modern marine-themed translucent card design with glowing borders indicating state.
* **Smart Validation**: Blocks out-of-range inputs (e.g. negative turbidity or pH outside 0–14).
* **Detailed Diagnostics**: In case of unsafe water prediction, the backend dynamically describes why it failed (e.g. pH out of bounds or excess turbidity).
* **Offline Fallback**: Displays an action banner if the machine learning model has not been trained.
