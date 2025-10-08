import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report, roc_auc_score, roc_curve
from imblearn.over_sampling import SMOTE
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import warnings
warnings.filterwarnings('ignore')

class StrokePredictionModel:
    def __init__(self, csv_path):
        """Initialize the Stroke Prediction Model"""
        self.csv_path = csv_path
        self.df = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.scaler = StandardScaler()
        self.models = {}
        self.best_model = None
        self.best_model_name = None
        
    def load_data(self):
        """Load and display dataset information"""
        print("=" * 70)
        print("LOADING DATASET")
        print("=" * 70)
        
        self.df = pd.read_csv(self.csv_path)
        print(f"\n✓ Dataset loaded successfully!")
        print(f"  - Total records: {len(self.df)}")
        print(f"  - Features: {len(self.df.columns)}")
        
        print(f"\n📊 Dataset Info:")
        print(self.df.info())
        
        print(f"\n📈 Target Distribution:")
        print(self.df['stroke'].value_counts())
        print(f"\n  - Stroke cases: {self.df['stroke'].sum()} ({self.df['stroke'].sum()/len(self.df)*100:.2f}%)")
        print(f"  - Normal cases: {len(self.df) - self.df['stroke'].sum()} ({(len(self.df) - self.df['stroke'].sum())/len(self.df)*100:.2f}%)")
        
        return self.df
    
    def preprocess_data(self):
        """Preprocess and encode the data"""
        print("\n" + "=" * 70)
        print("PREPROCESSING DATA")
        print("=" * 70)
        
        # Handle missing values
        print("\n🔍 Checking for missing values...")
        missing = self.df.isnull().sum()
        if missing.sum() > 0:
            print(f"  Missing values found:")
            print(missing[missing > 0])
            # Fill BMI with median
            if 'bmi' in self.df.columns and self.df['bmi'].isnull().sum() > 0:
                self.df['bmi'].fillna(self.df['bmi'].median(), inplace=True)
                print(f"  ✓ Filled BMI missing values with median")
        else:
            print("  ✓ No missing values found")
        
        # Encode categorical variables
        print("\n🔄 Encoding categorical variables...")
        
        # Gender: Male = 1, Female = 0
        self.df['gender'] = self.df['gender'].map({'Male': 1, 'Female': 0})
        
        # Ever married: Yes = 1, No = 0
        if self.df['ever_married'].dtype == 'object':
            self.df['ever_married'] = self.df['ever_married'].map({'Yes': 1, 'No': 0})
        
        # Work type
        work_type_mapping = {
            'Private': 0,
            'Self-employed': 1,
            'Govt_job': 2,
            'children': 3,
            'Never_worked': 4
        }
        self.df['work_type'] = self.df['work_type'].map(work_type_mapping)
        
        # Residence type
        if 'Residence_type' in self.df.columns:
            self.df['Residence_type'] = self.df['Residence_type'].map({'Urban': 1, 'Rural': 0})
        elif 'residence_type' in self.df.columns:
            self.df['residence_type'] = self.df['residence_type'].map({'Urban': 1, 'Rural': 0})
        
        # Smoking status
        smoking_mapping = {
            'never smoked': 0,
            'formerly smoked': 1,
            'smokes': 2,
            'Unknown': 3
        }
        self.df['smoking_status'] = self.df['smoking_status'].map(smoking_mapping)
        
        print("  ✓ All categorical variables encoded")
        
        # Feature engineering
        print("\n🔧 Feature Engineering...")
        
        # Age groups - convert to int to avoid NaN
        self.df['age_group'] = pd.cut(self.df['age'], bins=[0, 30, 50, 70, 100], labels=[0, 1, 2, 3]).astype(int)
        
        # BMI categories - convert to int to avoid NaN
        self.df['bmi_category'] = pd.cut(self.df['bmi'], bins=[0, 18.5, 25, 30, 100], labels=[0, 1, 2, 3]).astype(int)
        
        # Glucose categories - convert to int to avoid NaN
        self.df['glucose_category'] = pd.cut(self.df['avg_glucose_level'], bins=[0, 100, 125, 300], labels=[0, 1, 2]).astype(int)
        
        # Risk score (combination of risk factors)
        self.df['risk_score'] = (
            self.df['hypertension'] + 
            self.df['heart_disease'] + 
            (self.df['age'] > 60).astype(int) +
            (self.df['bmi'] > 30).astype(int) +
            (self.df['avg_glucose_level'] > 125).astype(int)
        )
        
        print("  ✓ Created age_group, bmi_category, glucose_category, risk_score")
        
        # Verify no NaN values after feature engineering
        nan_check = self.df.isnull().sum()
        if nan_check.sum() > 0:
            print(f"\n⚠️  Warning: NaN values detected after feature engineering:")
            print(nan_check[nan_check > 0])
            print("  Filling NaN values with 0...")
            self.df.fillna(0, inplace=True)
            print("  ✓ NaN values handled")
        
        return self.df
    
    def prepare_features(self):
        """Prepare features and target variables"""
        print("\n" + "=" * 70)
        print("PREPARING FEATURES")
        print("=" * 70)
        
        # Select features
        feature_columns = ['gender', 'age', 'hypertension', 'heart_disease', 
                          'ever_married', 'work_type', 'avg_glucose_level', 'bmi', 
                          'smoking_status', 'age_group', 'bmi_category', 
                          'glucose_category', 'risk_score']
        
        # Handle residence type column name
        if 'Residence_type' in self.df.columns:
            feature_columns.append('Residence_type')
        elif 'residence_type' in self.df.columns:
            feature_columns.append('residence_type')
        
        X = self.df[feature_columns]
        y = self.df['stroke']
        
        print(f"\n✓ Feature matrix shape: {X.shape}")
        print(f"✓ Target vector shape: {y.shape}")
        
        # Split data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"\n📊 Data Split:")
        print(f"  - Training set: {len(self.X_train)} samples")
        print(f"  - Test set: {len(self.X_test)} samples")
        
        # Handle class imbalance with SMOTE
        print(f"\n⚖️  Handling Class Imbalance with SMOTE...")
        print(f"  Before SMOTE - Stroke cases in training: {self.y_train.sum()}")
        
        smote = SMOTE(random_state=42)
        self.X_train, self.y_train = smote.fit_resample(self.X_train, self.y_train)
        
        print(f"  After SMOTE - Stroke cases in training: {self.y_train.sum()}")
        print(f"  ✓ Training set balanced: {len(self.X_train)} samples")
        
        # Scale features
        print(f"\n📏 Scaling features...")
        self.X_train = self.scaler.fit_transform(self.X_train)
        self.X_test = self.scaler.transform(self.X_test)
        print("  ✓ Features scaled using StandardScaler")
        
        return self.X_train, self.X_test, self.y_train, self.y_test
    
    def train_models(self):
        print("\n" + "=" * 70)
        print("TRAINING MODELS")
        print("=" * 70)
        
        # Define models with optimized parameters
        models = {
            'Logistic Regression': LogisticRegression(
                random_state=42, 
                max_iter=2000,
                class_weight='balanced',
                solver='liblinear',
                C=0.1
            ),
            'Random Forest': RandomForestClassifier(
                n_estimators=200,
                max_depth=10,
                min_samples_split=10,
                min_samples_leaf=5,
                class_weight='balanced_subsample',
                random_state=42,
                n_jobs=-1  # Use all CPU cores
            ),
            'Gradient Boosting': GradientBoostingClassifier(
                n_estimators=200,
                learning_rate=0.1,
                max_depth=5,
                min_samples_split=10,
                min_samples_leaf=5,
                subsample=0.8,
                random_state=42
            )
        }
        
        results = {}
        
        for name, model in models.items():
            print(f"\n🤖 Training {name}...")
            
            # Train model
            model.fit(self.X_train, self.y_train)
            
            # Predictions
            y_pred = model.predict(self.X_test)
            y_pred_proba = model.predict_proba(self.X_test)[:, 1]
            
            # Metrics
            accuracy = accuracy_score(self.y_test, y_pred)
            precision = precision_score(self.y_test, y_pred, zero_division=0)
            recall = recall_score(self.y_test, y_pred)
            f1 = f1_score(self.y_test, y_pred)
            roc_auc = roc_auc_score(self.y_test, y_pred_proba)
            
            results[name] = {
                'model': model,
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'roc_auc': roc_auc,
                'y_pred': y_pred,
                'y_pred_proba': y_pred_proba
            }
            
            print(f"  ✓ {name} trained successfully!")
            print(f"    - Accuracy:  {accuracy:.4f}")
            print(f"    - Precision: {precision:.4f}")
            print(f"    - Recall:    {recall:.4f}")
            print(f"    - F1-Score:  {f1:.4f}")
            print(f"    - ROC-AUC:   {roc_auc:.4f}")
        
        self.models = results
        
        print("\n" + "=" * 70)
        print("SELECTING BEST MODEL (Based on Recall - catching actual strokes)")
        print("=" * 70)
        
        for name, result in results.items():
            print(f"{name}: Recall={result['recall']:.4f}, F1={result['f1_score']:.4f}")

        self.best_model_name = max(results, key=lambda x: results[x]['recall'])
        self.best_model = results[self.best_model_name]['model']
        
        print(f"\n🏆 Best Model: {self.best_model_name}")
        print(f"   Recall (Sensitivity): {results[self.best_model_name]['recall']:.4f}")
        print(f"   F1-Score: {results[self.best_model_name]['f1_score']:.4f}")
        
        return results
    
    def evaluate_models(self):
        """Detailed evaluation of all models"""
        print("\n" + "=" * 70)
        print("MODEL EVALUATION")
        print("=" * 70)
        
        for name, result in self.models.items():
            print(f"\n{'='*70}")
            print(f"{name.upper()}")
            print(f"{'='*70}")
            
            print(f"\n📊 Performance Metrics:")
            print(f"  - Accuracy:  {result['accuracy']:.4f} ({result['accuracy']*100:.2f}%)")
            print(f"  - Precision: {result['precision']:.4f} ({result['precision']*100:.2f}%)")
            print(f"  - Recall:    {result['recall']:.4f} ({result['recall']*100:.2f}%)")
            print(f"  - F1-Score:  {result['f1_score']:.4f} ({result['f1_score']*100:.2f}%)")
            print(f"  - ROC-AUC:   {result['roc_auc']:.4f}")
            
            print(f"\n📈 Confusion Matrix:")
            cm = confusion_matrix(self.y_test, result['y_pred'])
            print(f"  True Negatives:  {cm[0][0]}")
            print(f"  False Positives: {cm[0][1]}")
            print(f"  False Negatives: {cm[1][0]}")
            print(f"  True Positives:  {cm[1][1]}")
            
            print(f"\n📋 Classification Report:")
            print(classification_report(self.y_test, result['y_pred'], 
                                       target_names=['No Stroke', 'Stroke']))
    
    def predict_single(self, patient_data):
        """Make prediction for a single patient"""
        print("\n" + "=" * 70)
        print("MAKING PREDICTION")
        print("=" * 70)
        
        df_patient = pd.DataFrame([patient_data])
        
        print(f"\n👤 Patient Information:")
        for key, value in patient_data.items():
            print(f"  - {key}: {value}")

        df_patient['gender'] = df_patient['gender'].map({'Male': 1, 'Female': 0})
        df_patient['ever_married'] = df_patient['ever_married'].map({'Yes': 1, 'No': 0})
        df_patient['work_type'] = df_patient['work_type'].map({
            'Private': 0, 'Self-employed': 1, 'Govt_job': 2, 'children': 3, 'Never_worked': 4
        })

        if 'Residence_type' in df_patient.columns:
            df_patient['Residence_type'] = df_patient['Residence_type'].map({'Urban': 1, 'Rural': 0})
        elif 'residence_type' in df_patient.columns:
            df_patient['residence_type'] = df_patient['residence_type'].map({'Urban': 1, 'Rural': 0})
        
        df_patient['smoking_status'] = df_patient['smoking_status'].map({
            'never smoked': 0, 'formerly smoked': 1, 'smokes': 2, 'Unknown': 3
        })
        
        # Feature engineering
        df_patient['age_group'] = pd.cut(df_patient['age'], bins=[0, 30, 50, 70, 100], labels=[0, 1, 2, 3])
        df_patient['bmi_category'] = pd.cut(df_patient['bmi'], bins=[0, 18.5, 25, 30, 100], labels=[0, 1, 2, 3])
        df_patient['glucose_category'] = pd.cut(df_patient['avg_glucose_level'], bins=[0, 100, 125, 300], labels=[0, 1, 2])
        df_patient['risk_score'] = (
            df_patient['hypertension'] + 
            df_patient['heart_disease'] + 
            (df_patient['age'] > 60).astype(int) +
            (df_patient['bmi'] > 30).astype(int) +
            (df_patient['avg_glucose_level'] > 125).astype(int)
        )
        
        # Select features
        feature_columns = ['gender', 'age', 'hypertension', 'heart_disease', 
                          'ever_married', 'work_type', 'avg_glucose_level', 'bmi', 
                          'smoking_status', 'age_group', 'bmi_category', 
                          'glucose_category', 'risk_score']
        
        if 'Residence_type' in df_patient.columns:
            feature_columns.append('Residence_type')
        elif 'residence_type' in df_patient.columns:
            feature_columns.append('residence_type')
        
        X_patient = df_patient[feature_columns]
        
        # Scale features
        X_patient_scaled = self.scaler.transform(X_patient)
        
        # Make prediction
        prediction = self.best_model.predict(X_patient_scaled)[0]
        probability = self.best_model.predict_proba(X_patient_scaled)[0]
        
        print(f"\n🔮 Prediction Results (using {self.best_model_name}):")
        print(f"  - Stroke Risk: {'HIGH RISK ⚠️' if prediction == 1 else 'LOW RISK ✓'}")
        print(f"  - Probability of NO stroke: {probability[0]*100:.2f}%")
        print(f"  - Probability of STROKE: {probability[1]*100:.2f}%")
        
        # Risk assessment
        risk_level = probability[1]
        if risk_level < 0.3:
            risk_category = "LOW"
            advice = "Continue healthy lifestyle habits and regular check-ups."
        elif risk_level < 0.6:
            risk_category = "MODERATE"
            advice = "Consider lifestyle modifications and consult with a healthcare provider."
        else:
            risk_category = "HIGH"
            advice = "Immediate medical consultation recommended. Address risk factors urgently."
        
        print(f"\n⚕️  Risk Assessment:")
        print(f"  - Risk Category: {risk_category}")
        print(f"  - Recommendation: {advice}")
        
        return prediction, probability
    
    def save_model(self, filename='stroke_model.pkl'):
        """Save the trained model"""
        joblib.dump({
            'model': self.best_model,
            'scaler': self.scaler,
            'model_name': self.best_model_name
        }, filename)
        print(f"\n💾 Model saved to '{filename}'")
    
    def load_model(self, filename='stroke_model.pkl'):
        """Load a saved model"""
        data = joblib.load(filename)
        self.best_model = data['model']
        self.scaler = data['scaler']
        self.best_model_name = data['model_name']
        print(f"\n📂 Model loaded from '{filename}'")



if __name__ == "__main__":
    
    print("\n" + "="*70)
    print(" " * 15 + "STROKE PREDICTION ML MODEL")
    print("="*70)
    
    # Initialize model
    model = StrokePredictionModel('stroke_data.csv')
    
    # Load and preprocess data
    model.load_data()
    model.preprocess_data()
    model.prepare_features()
    
    # Train models
    model.train_models()
    
    # Evaluate models
    model.evaluate_models()
    
    # Save the best model
    model.save_model('stroke_prediction_model.pkl')
    
    # Example prediction
    print("\n" + "="*70)
    print("EXAMPLE PREDICTION")
    print("="*70)
    
    sample_patient = {
        'gender': 'Male',
        'age': 65,
        'hypertension': 1,
        'heart_disease': 1,
        'ever_married': 'Yes',
        'work_type': 'Private',
        'Residence_type': 'Urban',
        'avg_glucose_level': 220.0,
        'bmi': 35.0,
        'smoking_status': 'formerly smoked'
    }
    
    model.predict_single(sample_patient)
    
    print("\n" + "="*70)
    print("MODEL TRAINING COMPLETE!")
    print("="*70)
    print("\n✓ You can now use this model to predict stroke risk for new patients")
    print("✓ Model saved as 'stroke_prediction_model.pkl'")
    print("\n" + "="*70)