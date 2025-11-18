import pandas as pd
import pickle
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor

# Load dataset
data = pd.read_csv('chickpea_crop_maharashtra_final.csv')

# Encode categorical columns
categorical_cols = ['crop stage', 'crop disease', 'Cause', 'Organic Cure', 'Inorganic Cure']
label_encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    data[col] = le.fit_transform(data[col])
    label_encoders[col] = le

# Features and target
X = data[['crop stage']]
y = data[['crop disease', 'soil ph', 'Cause', 'Organic Cure', 'Inorganic Cure']]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train multi-output model
rf = RandomForestRegressor(n_estimators=100, random_state=42)
model = MultiOutputRegressor(rf)
model.fit(X_train, y_train)

# Save model and label encoders
with open('model.pkl', 'wb') as f:
    pickle.dump({'model': model, 'label_encoders': label_encoders}, f)

print("Model and encoders saved successfully!")
