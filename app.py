from flask import Flask, render_template, request
import numpy as np
import pandas as pd
import pickle
import os

app = Flask(__name__)

feature_columns = [
    'age', 'sex', 'chest_pain_type', 'resting_blood_pressure',
    'cholestoral', 'fasting_blood_sugar', 'rest_ecg',
    'Max_heart_rate', 'exercise_induced_angina', 'oldpeak',
    'slope', 'vessels_colored_by_flourosopy', 'thalassemia'
]

# Load model and scaler
def load_model():
    try:
        with open('model/trained_predictor.pkl', 'rb') as f:
            model, scaler = pickle.load(f)
        print("✅ Model loaded successfully!")
        return model, scaler
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return None, None

model, scaler = load_model()

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Extract input data
        data = [float(request.form.get(col)) for col in [
            'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
            'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal'
        ]]

        # Map to feature names
        input_data = dict(zip(feature_columns, data))
        df = pd.DataFrame([input_data])

        # Scale and predict
        scaled = scaler.transform(df)
        pred = model.predict(scaled)[0]
        proba = model.predict_proba(scaled)[0]

        if pred == 1:
            result = "🚨 High Risk of Heart Disease"
            color = "red"
            message = "Consult a cardiologist immediately!"
        else:
            result = "💚 Low Risk of Heart Disease"
            color = "green"
            message = "Maintain a healthy lifestyle."

        return render_template('result.html',
                               prediction=result,
                               confidence=f"{max(proba)*100:.2f}%",
                               color=color,
                               message=message)
    except Exception as e:
        return f"<h3>Error: {str(e)}</h3><a href='/'>Go Back</a>"

if __name__ == '__main__':
    app.run(debug=True)
