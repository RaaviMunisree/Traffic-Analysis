import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

# Load dataset
df = pd.read_csv("C:/Users/Sai Bhargavi/OneDrive/Desktop/TrafficAnalysis/TrafficDS .csv")
df = df.dropna()  # Removes rows with missing values
# OR
df = df.dropna()  # Removes rows with missing values
# OR
df.fillna(df.median(), inplace=True)  # Replaces NaNs with the median of each column


# Convert TIME to hours
df["TIME"] = pd.to_datetime(df["TIME"], format="%H:%M").dt.hour
# Convert TIME to numeric (extract hour part)
df["TIME"] = pd.to_datetime(df["TIME"], errors="coerce").dt.hour

# Convert DAY to numeric labels
df["DAY"] = df["DAY"].astype("category").cat.codes

# Convert categorical values to numeric (mapping manually)
df["STORES"] = df["STORES"].map({"OPEN": 1, "CLOSED": 0, "OPENING": 2})
df["LARGER_THAN_200M"] = df["LARGER_THAN_200M"].map({"YES": 1, "NO": 0})

# Drop any remaining non-numeric columns
df = df.select_dtypes(include=[np.number])

# Handle missing values again after conversion
df.fillna(df.median(), inplace=True)

# Encode categorical variables
df["DAY"] = df["DAY"].astype("category").cat.codes
df["STORES"] = df["STORES"].map({"OPEN": 1, "CLOSED": 0})
df["LARGER_THAN_200M"] = df["LARGER_THAN_200M"].map({"YES": 1, "NO": 0})

# Define features (X) and target variable (y)
X = df[["TIME", "DAY", "STORES", "LARGER_THAN_200M", "KMH"]]
y = df["CONGESTION"]

# Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Random Forest Model
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate Model Performance
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
print(f"Mean Absolute Error: {mae}")

# Function to Predict Traffic Congestion
def predict_traffic(time, day, stores, road_length, speed):
    day_encoded = pd.Series([day]).astype("category").cat.codes[0]
    store_status = 1 if stores.lower() == "open" else 0
    road_status = 1 if road_length > 200 else 0
    input_data = np.array([[time, day_encoded, store_status, road_status, speed]])
    prediction = model.predict(input_data)[0]
    return round(prediction, 2)

# Example Usage
user_prediction = predict_traffic(time=18, day="Monday", stores="Open", road_length=250, speed=30)
print(f"Predicted Congestion Level: {user_prediction}")
