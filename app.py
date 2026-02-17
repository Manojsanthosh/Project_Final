from flask import Flask, render_template, jsonify
import pandas as pd
import joblib
import os

app = Flask(__name__)

# Load the pre-trained Brain
model = joblib.load('model.pkl')


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/data')
def get_data():
    # Read the 'Virtual Sensor' file
    if not os.path.exists('data/live_data.csv'):
        return jsonify({"error": "Data file not found"}), 404

    df = pd.read_csv('data/live_data.csv')
    df.columns = df.columns.str.strip()

    # AI Anomaly Detection
    # 1. Get binary predictions (-1 for anomaly, 1 for normal)
    predictions = model.predict(df[['flow']])
    # 2. Get raw decision scores (negative = anomaly, positive = normal)
    # The lower the score, the more abnormal the data point is.
    anomaly_scores = model.decision_function(df[['flow']])

    risk_levels = []
    gas_alerts = []

    for i in range(len(df)):
        flow_val = df['flow'].iloc[i]
        gas_val = df['gas'].iloc[i]
        score = anomaly_scores[i]

        # --- Dynamic Risk Calculation (0-100%) ---
        # Heuristic: 
        # Score ~ 0.0 -> Borderline (50% Risk)
        # Score < -0.2 -> Strong Anomaly (>90% Risk)
        # Score > 0.2 -> Safe (<10% Risk)
        # Adjusted for observed model sensitivity: score * 500 instead of 200
        risk_pct = max(0, min(100, 50 - (score * 500)))

        # --- Enhanced Risk Classification Logic ---
        
        # High Risk (Red): 
        # Requires AI confirmation (score < -0.01) AND significant flow drop.
        # Adjusted threshold from -0.10 to -0.01 based on model output (-0.0134).
        if score < -0.01 and flow_val < 30:
            current_risk = 2
            
        # Medium Risk (Yellow):
        # Triggered by moderate anomaly scores OR a gradual drop in flow.
        # This catches early warnings before they become critical.
        elif score < 0 or flow_val < 45:
            current_risk = 1
            
        # Low Risk (Green):
        # Normal behavior, stable flow, and positive anomaly scores.
        else:
            current_risk = 0

        risk_levels.append(current_risk)

        # 2. CONDITIONAL GAS LOGIC
        # Keep existing logic: Alert ONLY if risk is Medium (1) or High (2) AND Gas > 300
        if current_risk >= 1 and gas_val > 300:
            gas_alerts.append(True)
        else:
            gas_alerts.append(False)

    return jsonify({
        "labels": df['timestamp'].tolist(),
        "values": df['flow'].tolist(),
        "gas_values": df['gas'].tolist(),
        "risk_levels": risk_levels,
        "gas_alerts": gas_alerts
    })


if __name__ == '__main__':
    app.run(debug=True)