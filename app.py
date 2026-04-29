from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import pandas as pd
from sklearn.naive_bayes import GaussianNB

app = Flask(__name__)
# Enable CORS so the HTML frontend can talk to this Python server
CORS(app)

print("Initializing Elite Bayes Engine with Variance Smoothing...")

# --- THE DATA SCIENCE PIPELINE ---
print("Loading training data from bank_training_data.csv...")
try:
    # Load the 1,000 rows of generated data
    df = pd.read_csv("bank_training_data.csv")
    
    # X_train is everything except the 'Label' column
    X_train = df.drop('Label', axis=1).values
    # y_train is ONLY the 'Label' column
    y_train = df['Label'].values
    print(f"Successfully loaded {len(df)} transactions into the neural matrix.")
except FileNotFoundError:
    print("CRITICAL ERROR: bank_training_data.csv not found!")
    print("Please run generate_data.py first to build the dataset.")
    exit()

# --- THE FIX: VARIANCE SMOOTHING ---
# We add a 1% smoothing factor so the probability curve never hits absolute 0.
# This fixes the "Zero-Frequency" bug where 1 weird input overrides everything else.
model = GaussianNB(var_smoothing=0.01)
model.fit(X_train, y_train)

# Extract the mathematical "Means" (averages) of a Fraudster for the UI Audit Log
fraud_means = model.theta_[1] 

# --- CREATE THE API ENDPOINT ---
@app.route('/api/analyze', methods=['POST'])
def analyze_transaction():
    try:
        data = request.json
        
        # Convert "14:30" string to a float 14.5 for the math engine
        time_str = data.get('Time', '12:00')
        hours, minutes = map(int, time_str.split(':'))
        hour_float = hours + (minutes / 60.0)

        # Extract live data exactly matching the CSV column order:
        # [Amount, Time, Distance, TimeOnPage, TxFreq, Payee]
        live_data = [
            float(data.get('Amount', 0)), 
            hour_float, 
            float(data.get('Distance', 0)),
            float(data.get('TimeOnPage', 30)), 
            float(data.get('TxFrequency', 1)), 
            float(data.get('Payee', 0))
        ]
        
        live_array = np.array([live_data])

        # Bayes Theorem Probability Calculation
        prediction = model.predict_proba(live_array)
        fraud_prob = prediction[0][1] * 100

        # Whitebox Audit Log: Compare live input to the Average Fraudster Profile
        audit_log = [
            f"Amount: ₹{live_data[0]} (Avg Fraud: ₹{fraud_means[0]:.0f})",
            f"Distance: {live_data[2]}km (Avg Fraud: {fraud_means[2]:.0f}km)",
            f"Typing Speed: {live_data[3]}s (Avg Fraud: {fraud_means[3]:.1f}s)",
            f"Tx Frequency: {live_data[4]} (Avg Fraud: {fraud_means[4]:.0f}/hr)"
        ]

        # Determine visual risk level
        risk_level = "Critical" if fraud_prob > 75 else "Moderate" if fraud_prob > 40 else "Low"

        # Send the package back to HTML
        return jsonify({
            "probability": round(fraud_prob, 2),
            "risk_level": risk_level,
            "audit_log": audit_log,
            "evidence_processed": data
        }), 200

    except Exception as e:
        return jsonify({"error": str(e)}), 500

# Run the server
if __name__ == '__main__':
    app.run(debug=True, port=5000)
