import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
import joblib

# Load dataset
df = pd.read_csv("housing.csv")

# Define features and target
features = [
    "area",
    "bedrooms",
    "bathrooms",
    "stories",
    "parking",
    "mainroad",
    "guestroom",
    "basement",
    "hotwaterheating",
    "airconditioning",
    "prefarea",
    "furnishingstatus"
]
target = "price"

# One-hot encode categorical columns
df_encoded = pd.get_dummies(df[features], drop_first=True)

# Features & target
X = df_encoded
y = df[target]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Random Forest
model = RandomForestRegressor(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# Save model and feature columns
joblib.dump(model, "house_price_model.pkl")
joblib.dump(X.columns.tolist(), "model_features.pkl")

print("✅ Model trained and saved successfully!")
