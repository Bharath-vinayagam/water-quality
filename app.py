import os
import joblib
import numpy as np
from flask import Flask, request, jsonify, render_template

app = Flask(__name__)

# Global variables for model and scaler
model = None
scaler = None

def load_model_and_scaler():
    global model, scaler
    model_path = 'model.pkl'
    scaler_path = 'scaler.pkl'
    
    if os.path.exists(model_path) and os.path.exists(scaler_path):
        try:
            model = joblib.load(model_path)
            scaler = joblib.load(scaler_path)
            print("Model and Scaler loaded successfully!")
            return True
        except Exception as e:
            print(f"Error loading model/scaler: {e}")
            return False
    else:
        print("Warning: model.pkl or scaler.pkl not found. Please run train.py to train the model first.")
        return False

# Load at startup
load_model_and_scaler()

@app.route('/')
def index():
    # Check if model is trained, pass status to frontend
    model_trained = (model is not None and scaler is not None)
    # If not loaded yet, try to load it again (in case it was trained after startup)
    if not model_trained:
         model_trained = load_model_and_scaler()
    return render_template('index.html', model_trained=model_trained)

@app.route('/predict', methods=['POST'])
def predict():
    global model, scaler
    
    # Reload model if it was trained after server started
    if model is None or scaler is None:
        if not load_model_and_scaler():
            return jsonify({
                'success': False,
                'error': 'Model has not been trained yet. Please run `python train.py` first to generate model.pkl and scaler.pkl.'
            }), 400

    try:
        data = request.get_json()
        if not data:
            return jsonify({'success': False, 'error': 'No data provided'}), 400
            
        ph = data.get('ph')
        turbidity = data.get('turbidity')
        
        # Validation
        if ph is None or turbidity is None:
            return jsonify({'success': False, 'error': 'Missing pH or turbidity values'}), 400
            
        try:
            ph = float(ph)
            turbidity = float(turbidity)
        except ValueError:
            return jsonify({'success': False, 'error': 'pH and turbidity must be numeric values'}), 400
            
        if not (0 <= ph <= 14):
            return jsonify({'success': False, 'error': 'pH value must be between 0 and 14'}), 400
            
        if turbidity < 0:
            return jsonify({'success': False, 'error': 'Turbidity value cannot be negative'}), 400

        # Preprocess input (Scale using standard scaler)
        sample = np.array([[ph, turbidity]])
        sample_scaled = scaler.transform(sample)

        # Run prediction
        prediction = int(model.predict(sample_scaled)[0])
        probabilities = model.predict_proba(sample_scaled)[0]
        confidence = float(probabilities[prediction])

        is_potable = (prediction == 1)
        message = "GOOD / POTABLE" if is_potable else "POOR / NOT POTABLE"
        
        # Detailed feedback reason
        reasons = []
        if not (6.5 <= ph <= 8.5):
            reasons.append(f"pH level ({ph}) is outside the safe range of 6.5 - 8.5.")
        if turbidity > 5:
            reasons.append(f"Turbidity ({turbidity} NTU) exceeds the acceptable limit of 5 NTU.")
            
        if reasons:
            feedback = " ".join(reasons)
        elif is_potable:
            feedback = "All input safety parameters (pH and turbidity) are within acceptable drinking water guidelines."
        else:
            feedback = "The Machine Learning model predicts this water is UNSAFE. While pH and Turbidity inputs are within standard ranges, historical patterns in the Brisbane dataset suggest other parameters (such as low dissolved oxygen or abnormal conductance) may be compromised under these specific conditions."

        return jsonify({
            'success': True,
            'prediction': prediction,
            'potable': is_potable,
            'message': message,
            'confidence': confidence,
            'feedback': feedback,
            'details': {
                'ph': ph,
                'turbidity': turbidity
            }
        })

    except Exception as e:
        return jsonify({'success': False, 'error': f'An error occurred: {str(e)}'}), 500

if __name__ == '__main__':
    # Run server locally on port 5000
    app.run(debug=True, host='127.0.0.1', port=5000)
