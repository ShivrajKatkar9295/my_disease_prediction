from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load pre-trained model and encoders
model   = pickle.load(open('model.pkl', 'rb'))
encoders = pickle.load(open('encoders.pkl', 'rb'))

def encode(col, val):
    """Encode a categorical string value using the saved LabelEncoder."""
    return int(encoders[col].transform([val])[0])

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        try:
            features = [
                int(request.form['age']),
                encode('gender',               request.form['gender']),
                int(request.form['glucose_mg_dl']),
                int(request.form['cholesterol_mg_dl']),
                int(request.form['systolic_bp']),
                int(request.form['diastolic_bp']),
                float(request.form['bmi']),
                int(request.form['heart_rate']),
                encode('smoking',              request.form['smoking']),
                encode('alcohol_consumption',  request.form['alcohol_consumption']),
                encode('physical_activity',    request.form['physical_activity']),
                encode('family_history',       request.form['family_history']),
            ]

            final_features = [np.array(features)]
            prediction = model.predict(final_features)

            # Classifier returns 0 (No Disease) or 1 (Disease)
            output = "High Risk" if prediction[0] == 1 else "Low Risk"

            return render_template('index.html', prediction_text=f'Result: {output}')

        except Exception as e:
            return render_template('index.html', prediction_text=f'Error: {str(e)}')

if __name__ == "__main__":
    app.run(debug=True)
