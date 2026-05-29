import pandas as pd
import numpy as np
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# 1. Load data
df = pd.read_csv('disease_prediction.csv')

# 2. Drop patient_id (not a feature)
df = df.drop(columns=['patient_id'])

# 3. Encode categorical columns with SEPARATE encoders (saved for use in app.py)
encoders = {}

binary_cols = ['gender', 'smoking', 'alcohol_consumption', 'family_history']
for col in binary_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

# Physical activity: High=0, Low=1, Medium=2 (alphabetical by LabelEncoder)
le_pa = LabelEncoder()
df['physical_activity'] = le_pa.fit_transform(df['physical_activity'])
encoders['physical_activity'] = le_pa

# Target: No=0, Yes=1
le_disease = LabelEncoder()
df['disease'] = le_disease.fit_transform(df['disease'])
encoders['disease'] = le_disease

# 4. Define Features (X) and Target (y)
X = df[['age', 'gender', 'glucose_mg_dl', 'cholesterol_mg_dl', 'systolic_bp',
        'diastolic_bp', 'bmi', 'heart_rate', 'smoking', 'alcohol_consumption',
        'physical_activity', 'family_history']]
y = df['disease']

# 5. Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 6. Train RandomForestClassifier (high accuracy for tabular classification)
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    class_weight='balanced'
)
model.fit(X_train, y_train)

# 7. Evaluate
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {acc * 100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['No Disease', 'Disease']))

# 8. Save model and encoders
with open('model.pkl', 'wb') as f:
    pickle.dump(model, f)

with open('encoders.pkl', 'wb') as f:
    pickle.dump(encoders, f)

print("\nSuccess! model.pkl and encoders.pkl have been created.")
