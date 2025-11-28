import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from flask import Flask, request, render_template
import os

# Step 1: Load dataset (Replace this with actual traffic data)
data = {
    'road_area': ['Area A', 'Area B', 'Area C', 'Area D', 'Area E'],
    'traffic': ['High', 'Low', 'Medium', 'High', 'Low']
}
df = pd.DataFrame(data)

# Encode road areas
label_encoder = LabelEncoder()
df['road_area_encoded'] = label_encoder.fit_transform(df['road_area'])

# Encode traffic labels
df['traffic_encoded'] = label_encoder.fit_transform(df['traffic'])

# Train-test split
X = df[['road_area_encoded']]
y = df['traffic_encoded']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Save model
with open('traffic_model.pkl', 'wb') as file:
    pickle.dump((model, label_encoder), file)

# Flask Web App
app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    road_area = request.form['road_area']
    
    # Load model
    with open('traffic_model.pkl', 'rb') as file:
        model, label_encoder = pickle.load(file)
    
    # Predict
    try:
        road_area_encoded = label_encoder.transform([road_area])
        prediction = model.predict([[road_area_encoded[0]]])
        traffic_label = label_encoder.inverse_transform(prediction)[0]
        return render_template('index.html', prediction_text=f'Traffic Level: {traffic_label}')
    except ValueError:
        return render_template('index.html', prediction_text='Error: Invalid Road Area!')

if __name__ == '__main__':
    if not os.path.exists('templates'):
        os.makedirs('templates')
    with open('templates/index.html', 'w') as f:
        f.write("""
        <!DOCTYPE html>
        <html>
        <head>
            <title>Traffic Prediction</title>
        </head>
        <body>
            <h2>Enter Road Area for Traffic Prediction</h2>
            <form action="/predict" method="post">
                <input type="text" name="road_area" placeholder="Enter Road Area" required>
                <button type="submit">Predict</button>
            </form>
            <h3>{{ prediction_text }}</h3>
        </body>
        </html>
        """)
    app.run(debug=True)
