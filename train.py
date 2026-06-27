import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import KNNImputer
from sklearn.metrics import classification_report, accuracy_score

def train_model():
    print("Loading dataset...")
    df = pd.read_csv("brisbane_water_quality.csv")
    print(f"Original shape: {df.shape}")

    # Strip whitespaces from column names
    df.columns = df.columns.str.strip()

    # Drop non-sensor columns
    df = df.drop(columns=['Timestamp', 'Record number'], errors='ignore')

    # Drop quality columns
    quality_cols = [col for col in df.columns if '[quality]' in col]
    df = df.drop(columns=quality_cols, errors='ignore')
    print(f"Features after dropping non-sensors/quality columns: {list(df.columns)}")

    # Handle missing values using KNN Imputation (matches notebook)
    print("Imputing missing values with KNN Imputer (k=5)...")
    imputer = KNNImputer(n_neighbors=5)
    df_imputed = pd.DataFrame(imputer.fit_transform(df), columns=df.columns)
    
    # Define Target column based on specific domain rules
    # 1 = Good / Potable water: pH in [6.5, 8.5], Turbidity <= 5, and Dissolved Oxygen >= 5
    # 0 = Poor / Not Potable water: otherwise
    print("Generating Target column...")
    df_imputed['Target'] = np.where(
        (df_imputed['pH'].between(6.5, 8.5)) &
        (df_imputed['Turbidity'] <= 5) &
        (df_imputed['Dissolved Oxygen'] >= 5),
        1,  # Good
        0   # Poor
    )

    print("Target distribution:")
    print(df_imputed['Target'].value_counts())

    # Define training features (sensor features pH & Turbidity)
    features = ['pH', 'Turbidity']
    X = df_imputed[features]
    y = df_imputed['Target']

    # Scale the features
    print("Scaling features...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Split dataset into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Train Random Forest Classifier
    print("Training Random Forest Classifier (n_estimators=200)...")
    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)

    # Evaluate the model
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nModel Accuracy: {accuracy:.6f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    # Save the model and scaler
    print("Saving model.pkl and scaler.pkl...")
    joblib.dump(model, 'model.pkl')
    joblib.dump(scaler, 'scaler.pkl')
    print("Saved successfully!")

if __name__ == "__main__":
    train_model()
