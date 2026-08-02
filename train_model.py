import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import joblib

# Load the dataset
data = pd.read_csv("dataset.csv")

# Input features
X = data[["Pressure", "FlowRate", "PipeAge", "PreviousFailures"]]

# Output (Leak or No Leak)
y = data["Leak"]

# Train the AI model
model = RandomForestClassifier(random_state=42)
model.fit(X, y)

# Save the trained model
joblib.dump(model, "model.pkl")

print("✅ AI model trained successfully!")
print("Model saved as model.pkl")