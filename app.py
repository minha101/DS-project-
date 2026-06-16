from flask import Flask, request, jsonify, render_template_string, send_from_directory
from flask_cors import CORS
import pickle
import numpy as np
import os

app = Flask(__name__)
CORS(app)  # Allow HTML frontend to call this API

# ── Load Model ────────────────────────────────────────
model = pickle.load(open('model.pkl', 'rb'))
print("✅ Model loaded successfully!")

# ── Serve Frontend ────────────────────────────────────
@app.route('/')
def index():
    return send_from_directory('.', 'uber-fare-predictor-frontend.html')

# ── Predict API ───────────────────────────────────────
@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()

        distance_km     = float(data['distance_km'])
        passenger_count = int(data['passenger_count'])
        hour            = int(data['hour'])
        day_of_week     = int(data['day_of_week'])
        month           = int(data['month'])
        year            = int(data.get('year', 2015))
        is_weekend      = 1 if day_of_week >= 5 else 0

        features = np.array([[
            distance_km, passenger_count, hour,
            day_of_week, month, year, is_weekend
        ]])

        fare = model.predict(features)[0]

        return jsonify({
            'success': True,
            'fare': round(float(fare), 2),
            'is_weekend': bool(is_weekend)
        })

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400


# ── Run ───────────────────────────────────────────────
if __name__ == '__main__':
    print("🚗 Uber Fare Predictor running at http://127.0.0.1:5000")
    app.run(debug=True, port=5000)
