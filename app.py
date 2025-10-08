from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import joblib
import os
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Create uploads folder if it doesn't exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Global variables for model
model_data = None
scaler = None
best_model = None

def preprocess_patient_data(patient_data):
    """Preprocess patient data for prediction"""
    df = pd.DataFrame([patient_data])
    
    # Encode categorical variables
    df['gender'] = df['gender'].map({'Male': 1, 'Female': 0})
    df['ever_married'] = df['ever_married'].map({'Yes': 1, 'No': 0})
    df['work_type'] = df['work_type'].map({
        'Private': 0, 'Self-employed': 1, 'Govt_job': 2, 
        'children': 3, 'Never_worked': 4
    })
    
    # Handle residence_type - standardize the column name
    if 'residence_type' in df.columns:
        df['Residence_type'] = df['residence_type'].map({'Urban': 1, 'Rural': 0})
        df.drop('residence_type', axis=1, inplace=True)
    elif 'Residence_type' not in df.columns:
        # This should not happen, but handle it gracefully
        raise ValueError("residence_type column is missing")
    else:
        df['Residence_type'] = df['Residence_type'].map({'Urban': 1, 'Rural': 0})
    
    df['smoking_status'] = df['smoking_status'].map({
        'never smoked': 0, 'formerly smoked': 1, 'smokes': 2, 'Unknown': 3
    })
    
    # Feature engineering - convert to int to avoid NaN
    df['age_group'] = pd.cut(df['age'], bins=[0, 30, 50, 70, 100], labels=[0, 1, 2, 3]).astype(int)
    df['bmi_category'] = pd.cut(df['bmi'], bins=[0, 18.5, 25, 30, 100], labels=[0, 1, 2, 3]).astype(int)
    df['glucose_category'] = pd.cut(df['avg_glucose_level'], bins=[0, 100, 125, 300], labels=[0, 1, 2]).astype(int)
    df['risk_score'] = (
        df['hypertension'] + 
        df['heart_disease'] + 
        (df['age'] > 60).astype(int) +
        (df['bmi'] > 30).astype(int) +
        (df['avg_glucose_level'] > 125).astype(int)
    )
    
    # Fill any remaining NaN values
    df.fillna(0, inplace=True)
    
    # Select features
    feature_columns = ['gender', 'age', 'hypertension', 'heart_disease', 
                      'ever_married', 'work_type', 'avg_glucose_level', 'bmi', 
                      'smoking_status', 'age_group', 'bmi_category', 
                      'glucose_category', 'risk_score']
    
    if 'Residence_type' in df.columns:
        feature_columns.append('Residence_type')
    elif 'residence_type' in df.columns:
        feature_columns.append('residence_type')
    
    X = df[feature_columns]
    
    return X

@app.route('/')
def index():
    """Home page"""
    return render_template('index.html')

# @app.route('/train', methods=['GET'])
# def train_page():
#     """Training page"""
#     return render_template('train.html')

# @app.route('/predict', methods=['GET'])
# def predict_page():
#     """Prediction page"""
#     return render_template('predict.html')

@app.route('/api/train', methods=['POST'])
def train_model():
    """API endpoint to train the model"""
    try:
        # Check if file is present
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400
        
        file = request.files['file']
        
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if not file.filename.endswith('.csv'):
            return jsonify({'error': 'Only CSV files are allowed'}), 400
        
        # Save the file
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Import the training module
        from stroke_prediction import StrokePredictionModel
        
        # Train the model
        model = StrokePredictionModel(filepath)
        model.load_data()
        model.preprocess_data()
        model.prepare_features()
        results = model.train_models()
        model.save_model('stroke_prediction_model.pkl')
        
        # Prepare response
        best_model_name = model.best_model_name
        best_result = results[best_model_name]
        
        response = {
            'success': True,
            'message': 'Model trained successfully!',
            'dataset_size': len(model.df),
            'stroke_cases': int(model.df['stroke'].sum()),
            'normal_cases': int(len(model.df) - model.df['stroke'].sum()),
            'best_model': best_model_name,
            'metrics': {
                'accuracy': float(best_result['accuracy']),
                'precision': float(best_result['precision']),
                'recall': float(best_result['recall']),
                'f1_score': float(best_result['f1_score']),
                'roc_auc': float(best_result['roc_auc'])
            },
            'all_models': {
                name: {
                    'accuracy': float(result['accuracy']),
                    'precision': float(result['precision']),
                    'recall': float(result['recall']),
                    'f1_score': float(result['f1_score']),
                    'roc_auc': float(result['roc_auc'])
                }
                for name, result in results.items()
            }
        }
        
        # Load model into memory
        global model_data, scaler, best_model
        saved_data = joblib.load('stroke_prediction_model.pkl')
        best_model = saved_data['model']
        scaler = saved_data['scaler']
        model_data = saved_data
        
        return jsonify(response)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/predict', methods=['POST'])
def predict():
    """API endpoint to make predictions"""
    try:
        # Load model if not already loaded
        global model_data, scaler, best_model
        if best_model is None:
            if os.path.exists('stroke_prediction_model.pkl'):
                saved_data = joblib.load('stroke_prediction_model.pkl')
                best_model = saved_data['model']
                scaler = saved_data['scaler']
                model_data = saved_data
            else:
                return jsonify({'error': 'No trained model found. Please train the model first.'}), 400
        
        # Get patient data from request
        data = request.json
        
        # Validate required fields
        required_fields = ['gender', 'age', 'hypertension', 'heart_disease', 
                          'ever_married', 'work_type', 'residence_type', 
                          'avg_glucose_level', 'bmi', 'smoking_status']
        
        for field in required_fields:
            if field not in data:
                return jsonify({'error': f'Missing required field: {field}'}), 400
        
        # Preprocess data
        X_patient = preprocess_patient_data(data)
        
        # Scale features
        X_patient_scaled = scaler.transform(X_patient)
        
        # Make prediction
        prediction = best_model.predict(X_patient_scaled)[0]
        probability = best_model.predict_proba(X_patient_scaled)[0]
        
        # Determine risk level and recommendation
        risk_prob = float(probability[1])
        
        if risk_prob < 0.3:
            risk_category = "LOW"
            risk_color = "green"
            advice = "Continue healthy lifestyle habits and regular check-ups."
        elif risk_prob < 0.6:
            risk_category = "MODERATE"
            risk_color = "orange"
            advice = "Consider lifestyle modifications and consult with a healthcare provider."
        else:
            risk_category = "HIGH"
            risk_color = "red"
            advice = "Immediate medical consultation recommended. Address risk factors urgently."
        
        # Identify risk factors
        risk_factors = []
        if data['hypertension'] == 1:
            risk_factors.append("Hypertension")
        if data['heart_disease'] == 1:
            risk_factors.append("Heart Disease")
        if data['age'] > 60:
            risk_factors.append("Age > 60")
        if data['bmi'] > 30:
            risk_factors.append("Obesity (BMI > 30)")
        if data['avg_glucose_level'] > 125:
            risk_factors.append("High Glucose Level")
        if data['smoking_status'] in ['smokes', 'formerly smoked']:
            risk_factors.append("Smoking History")
        
        response = {
            'success': True,
            'prediction': int(prediction),
            'risk_level': 'High Risk' if prediction == 1 else 'Low Risk',
            'probability': {
                'no_stroke': float(probability[0]),
                'stroke': float(probability[1])
            },
            'risk_category': risk_category,
            'risk_color': risk_color,
            'risk_percentage': f"{risk_prob * 100:.1f}%",
            'advice': advice,
            'risk_factors': risk_factors,
            'model_used': model_data['model_name']
        }
        
        return jsonify(response)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/model-info', methods=['GET'])
def model_info():
    """Get information about the loaded model"""
    try:
        if os.path.exists('stroke_prediction_model.pkl'):
            saved_data = joblib.load('stroke_prediction_model.pkl')
            return jsonify({
                'model_available': True,
                'model_name': saved_data['model_name']
            })
        else:
            return jsonify({
                'model_available': False,
                'message': 'No trained model found'
            })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print("\n" + "="*70)
    print(" " * 15 + "STROKE PREDICTION WEB APP")
    print("="*70)
    print("\n🌐 Starting Flask server...")
    print("📍 Access the application at: http://127.0.0.1:5000")
    print("\n" + "="*70 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)