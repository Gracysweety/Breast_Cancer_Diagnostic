import joblib
import numpy as np

def predict_cancer(patient_features):
    # 1. Load the saved model and scaler
    model = joblib.load('models/cancer_model.pkl')
    scaler = joblib.load('models/scaler.pkl')
    
    # 2. Reshape and scale the incoming patient data
    data_array = np.array(patient_features).reshape(1, -1)
    scaled_data = scaler.transform(data_array)
    
    # 3. Make the prediction
    prediction = model.predict(scaled_data)
    
    if prediction == 0:
        return "Malignant (Cancerous)"
    else:
        return "Benign (Non-Cancerous)"

# Example test with a dummy patient row (30 features)
dummy_patient = [17.99, 10.38, 122.8, 1001.0, 0.1184, 0.2776, 0.3001, 0.1471, 0.2419, 0.07871,
                 1.095, 0.9053, 8.589, 153.4, 0.006399, 0.04904, 0.05373, 0.01587, 0.03003, 0.006193,
                 25.38, 17.33, 184.6, 2019.0, 0.1622, 0.6656, 0.7119, 0.2654, 0.4601, 0.1189]

result = predict_cancer(dummy_patient)
print(f"Prediction for Test Patient: {result}")