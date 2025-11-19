from flask import Flask, render_template, request
import pickle
import numpy as np
import pandas as pd

app = Flask(__name__)

# Load trained model and encoders
with open('model.pkl', 'rb') as f:
    data = pickle.load(f)
    model = data['model']
    label_encoders = data['label_encoders']

# Function to inverse transform predictions
def inverse_transform_predictions(pred):
    df_pred = pd.DataFrame(pred, columns=['crop disease', 'soil ph', 'Cause', 'Organic Cure', 'Inorganic Cure'])
    for col in ['crop disease', 'Cause', 'Organic Cure', 'Inorganic Cure']:
        df_pred[col] = np.round(df_pred[col]).astype(int)
        df_pred[col] = label_encoders[col].inverse_transform(df_pred[col])
    return df_pred.iloc[0].to_dict()

@app.route('/', methods=['GET', 'POST'])
def index():
    result = None
    if request.method == 'POST':
        crop_stage = request.form['crop_stage']
        try:
            crop_stage_encoded = label_encoders['crop stage'].transform([crop_stage])[0]
            prediction = model.predict([[crop_stage_encoded]])
            result = inverse_transform_predictions(prediction)
        except Exception as e:
            result = {'error': 'Invalid crop stage or prediction error!'}
    crop_stages = label_encoders['crop stage'].classes_
    return render_template('index.html', result=result, crop_stages=crop_stages)

if __name__ == '__main__':
    import os
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)
