import pandas as pd
import numpy as np
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import warnings

warnings.filterwarnings('ignore')

print("="*70)
print("🚀 TRAINING HEART DISEASE PREDICTION MODEL")
print("="*70)

# Load dataset
print("\n📊 Loading dataset...")
df = pd.read_csv('UCI_CLEANED_DATASET.csv')

# Clean data
df.replace('?', np.nan, inplace=True)
df.dropna(inplace=True)
df = df.apply(pd.to_numeric, errors='coerce')
df.dropna(inplace=True)

print(f"✅ Dataset loaded: {df.shape[0]} samples, {df.shape[1]} features")

# Define feature columns (13 key medical parameters)
feature_columns = [
    'age', 'sex', 'chest_pain_type', 'resting_blood_pressure',
    'cholestoral', 'fasting_blood_sugar', 'rest_ecg',
    'Max_heart_rate', 'exercise_induced_angina', 'oldpeak',
    'slope', 'vessels_colored_by_flourosopy', 'thalassemia'
]

# Separate features and target
X = df[feature_columns]
y = df['target']

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train model
model = RandomForestClassifier(
    n_estimators=300,
    max_depth=15,
    random_state=42,
    class_weight='balanced'
)
model.fit(X_train_scaled, y_train)

# Evaluate
y_pred = model.predict(X_test_scaled)
acc = accuracy_score(y_test, y_pred)

print(f"\n✅ Model trained successfully!")
print(f"🎯 Test Accuracy: {acc:.2%}")
print("\n📋 Classification Report:")
print(classification_report(y_test, y_pred, target_names=['No Disease', 'Disease']))

# Save model
os.makedirs('model', exist_ok=True)
with open('model/trained_predictor.pkl', 'wb') as f:
    pickle.dump((model, scaler), f)

print("\n💾 Model saved at: model/trained_predictor.pkl")
print("="*70)
print("🎉 Training Completed! Run the Flask App using: python app.py")
print("="*70)
