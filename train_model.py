import pandas as pd
from sklearn.ensemble import IsolationForest
import joblib

# Load healthy baseline data
df = pd.read_csv('data/flow_data.csv')
df.columns = df.columns.str.strip()

# Train the AI. Contamination 0.01 means we expect 99% of this data to be perfect.
model = IsolationForest(n_estimators=100, contamination=0.01, random_state=42)
model.fit(df[['flow']])

# Save the trained 'Brain'
joblib.dump(model, 'model.pkl')
print("AI 'Brain' created successfully in model.pkl!")