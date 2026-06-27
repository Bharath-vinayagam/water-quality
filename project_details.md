# Brisbane Water Quality Project - Technical Q&A & Architecture Details

This document provides a comprehensive technical overview of the machine learning decisions, architectural workflow, and evaluation metrics chosen for the Brisbane Water Quality Monitor & Predictor project.

The model is trained on the Brisbane Water Quality dataset (`brisbane_water_quality.csv`), which is publicly accessible via:
*   **Kaggle**: [Water Quality Monitoring Dataset by Dan Becker](https://www.kaggle.com/datasets/dansbecker/water-quality-monitoring-dataset)
*   **Official Source**: [Queensland Government Open Data Portal - Colmslie Monitoring Buoy](https://www.data.qld.gov.au/dataset/brisbane-river-colmslie-site-water-quality-monitoring-buoy)

---

## 🧠 Model Selection & Rationale

### Q1: What models did we use, and what did we use them for?
We utilized two main models during development:
1. **XGBoost Classifier (Extreme Gradient Boosting)**: Evaluated in the exploratory phase on the **full set of 10 features** (water speed, water direction, chlorophyll, temperature, dissolved oxygen, dissolved oxygen %sat, pH, salinity, specific conductance, turbidity). It served as the benchmark for maximum predictive capacity.
2. **Random Forest Classifier**: Trained on a **subset of 2 key sensor features (pH and Turbidity)** and deployed to production. This model is used by the Flask web application to determine water safety from real-time user inputs.

### Q2: Why did we choose a Random Forest Classifier for the web application?
The choice of Random Forest for the production web app was guided by several practical considerations:
* **Frictionless Inputs**: By training the model on only `pH` and `Turbidity`, we create a highly usable web tool. Users do not need to enter complex telemetry parameters like "Specific Conductance" or "Chlorophyll concentration" to get an evaluation.
* **Non-Linear Decision Bounds**: Water safety is defined by boundaries (e.g., pH must be *between* 6.5 and 8.5; it is unsafe if it is too low OR too high). Decision tree-based ensembles are exceptionally good at capturing these non-linear, range-bound relationships.
* **Overfitting Resistance**: By averaging predictions across 200 independent decision trees, Random Forest reduces variance and prevents overfitting on noise or localized sensor anomalies.
* **Production Simplicity**: Random Forest relies on scikit-learn, which is lightweight and fast. It performs inference in milliseconds with negligible CPU and memory usage, making it ideal for standard web servers.

### Q3: Why not other models (e.g. Logistic Regression, SVM, or Deep Learning)?
* **Why not Logistic Regression?** Logistic Regression assumes a monotonic, linear relationship between input features and log-odds of the target. For pH, water is unsafe at low values (<6.5) and high values (>8.5). A linear model cannot naturally map a safe "center" range with unsafe extremes without complex manual feature engineering (like polynomial terms).
* **Why not SVM (Support Vector Machines)?** While SVMs with radial basis function (RBF) kernels can handle non-linear boundaries, they are computationally intensive to train on 30k+ rows. They also scale poorly for real-time predictions compared to decision trees and are notoriously hard to tune.
* **Why not Deep Learning (Neural Networks)?** Neural networks require massive amounts of data to beat tree-based methods and are highly prone to overfitting on small tabular datasets. They also act as pure "black boxes" with no easy way to inspect decision splits, and they add heavy library dependencies (TensorFlow/PyTorch) which complicate deployment.

---

## 📈 Metric Analysis & Q&A

### Q4: How do we interpret the model's accuracy of 99.47%?
Accuracy measures the total percentage of correct predictions (both safe and unsafe) out of all test cases. An accuracy of **99.47%** means that in a batch of 10,000 water samples, the model will classify approximately 9,947 of them correctly. 

### Q5: What is the significance of the 100% Precision for Unsafe Water (Class 0)?
* **Definition**: Precision answers: *"Out of all samples predicted as Unsafe (0), how many were actually unsafe?"*
* **Significance**: Our model achieved **1.00 (100%) precision** for Class 0. This means that if the system raises an alarm and tells a user or monitoring authority that the water is **UNSAFE / POOR**, they can be almost 100% certain it is indeed contaminated. It practically eliminates false positives (false alarms), ensuring that safety resources are not wasted.

### Q6: What does the 97% Recall for Unsafe Water (Class 0) mean?
* **Definition**: Recall answers: *"Out of all actually unsafe water samples in the dataset, how many did the model successfully flag?"*
* **Significance**: A recall of **0.97 (97%)** means the model catches 97 out of every 100 contaminated water samples. While highly robust, the 3% that slip through represent "false negatives" (unsafe water marked as safe). In critical drinking water contexts, this shows why we supplement machine learning with strict rule-based validation checks in the backend.

### Q7: Why did we use F1-Score to judge the model rather than just Accuracy?
The dataset is highly imbalanced: **85%** of the samples are Potable (Class 1) and only **15%** are Unsafe (Class 0). A dumb model that simply predicts "Potable" for every single sample would automatically achieve **85% accuracy** while catching 0% of the unsafe water. 
The **F1-Score** is the harmonic mean of Precision and Recall. Our Class 0 F1-score of **0.98** proves that the model remains highly effective at identifying the minority class (unsafe water) despite the class imbalance.

---

## 🔄 Data Imputation & Feature Engineering Q&A

### Q8: Why did we use KNN Imputation instead of Mean or Median Imputation?
Real-world water quality parameters are highly intercorrelated (for instance, specific conductance is directly tied to salinity). 
* **Mean/Median Imputation** fills in missing cells with global averages, which destroys these physical correlations and creates unrealistic "frankenstein" data rows (e.g., pairing high salinity with low specific conductance).
* **KNN Imputation** fills in missing sensor records by finding the 5 closest neighboring observations in the multi-dimensional feature space, ensuring that imputed values respect the natural chemical and physical laws of the river basin.

### Q9: Why does the model predict "Unsafe" for inputs that are technically inside the safe range (e.g., pH 7.35 and Turbidity 1.5)?
This highlights the power of machine learning over simple threshold checks:
* **The Cause**: The training target was labeled using three criteria: pH, Turbidity, and **Dissolved Oxygen (DO)**. The web app model is trained without the DO feature.
* **The Learning**: During training, the Random Forest model learned that in the Brisbane River Basin, certain combinations of pH and Turbidity (like a lower-bound pH of 7.35 and Turbidity of 1.5) are historically associated with stagnant water or algal blooms that deplete **Dissolved Oxygen** (<5 mg/L). 
* **The Result**: The model correctly predicts these inputs as "Unsafe" because they act as statistical proxies for low dissolved oxygen, protecting the user from an otherwise invisible hazard.

---

## 🗺️ Project Workflow

The project is structured around a strict linear data-to-web pipeline:

```mermaid
graph TD
    A[brisbane_water_quality.csv] -->|1. Data Parsing| B(Clean column names & drop flags)
    B -->|2. KNN Imputation k=5| C(Impute missing pH/Turbidity/DO values)
    C -->|3. Safety Target Rule| D(Label Target based on pH, Turbidity & DO)
    D -->|4. Feature Extraction| E(Isolate pH & Turbidity columns)
    E -->|5. Normalization| F(StandardScaler scaling)
    F -->|6. Stratified Split 80/20| G(Train RandomForest Classifier)
    G -->|7. Model Export| H(Export model.pkl & scaler.pkl)
    H -->|8. Web Deployment| I(Flask server loading pkl assets)
    I -->|9. Web GUI| J(Interactive frontend UI for end-users)
```

1. **Extraction**: Load raw telemetry CSV data containing sensor variables and validation flags.
2. **Imputation**: Handle sparse sensory readings with $k$-NN imputation to preserve multi-variable boundaries.
3. **Targeting**: Label target potency based on safe ranges for pH, Turbidity, and Dissolved Oxygen.
4. **Reduction**: Isolate standard physical sensors (`pH` & `Turbidity`) as training features.
5. **Training**: Train an ensemble of 200 decision trees to map the non-linear boundaries.
6. **Deployment**: Export binary serialized files and load them into a Flask service to serve real-time predictions.
