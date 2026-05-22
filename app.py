"""
Flask Web Application for Dementia Classification
Main entry point for the web interface
"""

import os
import sys

# Reduce TensorFlow C++ INFO spam when optional TF paths load (harmless if unused).
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
# Try primary advanced models before fallback wrappers.
os.environ.setdefault("ADVANCED_PRIMARY_FIRST", "1")

# Project expects Python 3.10.11 (see README / run_app.bat).
if sys.version_info[:3] != (3, 10, 11):
    print(
        "ERROR: Run this app with Python 3.10.11 inside the project venv.\n"
        f"  Current interpreter: {sys.version}\n"
        "  Fix (Windows): py -3.10.11 -m venv venv\n"
        "  Then: venv\\Scripts\\activate && pip install -r requirements.txt"
    )
    sys.exit(1)
import joblib
import pandas as pd
from flask import Flask, render_template, request, jsonify, send_from_directory

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from preprocessing.text_preprocessor import TextPreprocessor
from advanced_inference import AdvancedModelManager

app = Flask(__name__)

# Global variables for model and vectorizer
model = None
vectorizer = None
preprocessor = None
evaluation_results = None
advanced_model_manager = AdvancedModelManager()
advanced_status = {}
clinical_social_model = None
clinical_word_vectorizer = None
clinical_char_vectorizer = None
clinical_social_preprocessor = None

# CSVs written by train_models.py, train_clinical_social_models.py, train_advanced_models.py
EVALUATION_COMPARISON_FILES = [
    "evaluation/model_comparison.csv",
    "evaluation/model_comparison_clinical_social.csv",
    "evaluation/advanced_model_comparison.csv",
    "evaluation/clinical_profile_metrics.csv",
]


def load_merged_evaluation_results():
    """
    Merge all available model-comparison tables into one dataframe for the UI.
    Order: baseline → clinical-social dementia → advanced slots → optional clinical/mental CSV metrics.
    """
    cols = ["Model", "Accuracy", "Precision", "Recall", "F1-Score"]
    frames = []
    for path in EVALUATION_COMPARISON_FILES:
        if not os.path.exists(path):
            continue
        try:
            df = pd.read_csv(path)
            if not all(c in df.columns for c in cols):
                continue
            frames.append(df[cols].copy())
        except Exception as e:
            print(f"Warning: could not read {path}: {e}")
            continue
    if not frames:
        return None
    merged = pd.concat(frames, ignore_index=True)
    merged = merged.drop_duplicates(subset=["Model"], keep="first")
    return merged


def load_model():
    """Load the trained model, vectorizer, and preprocessor"""
    global model, vectorizer, preprocessor, evaluation_results, advanced_status
    global clinical_social_model, clinical_word_vectorizer, clinical_char_vectorizer, clinical_social_preprocessor
    
    try:
        model = joblib.load('models/best_model.joblib')
        vectorizer = joblib.load('models/tfidf_vectorizer.joblib')
        preprocessor = joblib.load('models/preprocessor.joblib')
        
        # Load evaluation results if available (merged: baseline + clinical/social + advanced + optional)
        evaluation_results = load_merged_evaluation_results()
        if evaluation_results is None and os.path.exists('evaluation/model_comparison.csv'):
            evaluation_results = pd.read_csv('evaluation/model_comparison.csv')

        # Load optional advanced models if present
        advanced_status = advanced_model_manager.load_models()

        # Optional improved clinical-social dementia text model
        clinical_model_exists = all([
            os.path.exists('models/best_model_clinical_social.joblib'),
            os.path.exists('models/tfidf_word_vectorizer_clinical_social.joblib'),
            os.path.exists('models/tfidf_char_vectorizer_clinical_social.joblib'),
            os.path.exists('models/preprocessor_clinical_social.joblib')
        ])
        if clinical_model_exists:
            clinical_social_model = joblib.load('models/best_model_clinical_social.joblib')
            clinical_word_vectorizer = joblib.load('models/tfidf_word_vectorizer_clinical_social.joblib')
            clinical_char_vectorizer = joblib.load('models/tfidf_char_vectorizer_clinical_social.joblib')
            clinical_social_preprocessor = joblib.load('models/preprocessor_clinical_social.joblib')
        
        print("Model loaded successfully!")
        return True
    except Exception as e:
        print(f"Error loading model: {e}")
        return False


@app.route('/')
def index():
    """Main page"""
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    """Predict endpoint for text classification"""
    if model is None or vectorizer is None or preprocessor is None:
        return jsonify({
            'error': 'Model not loaded. Please train the model first.'
        }), 500
    
    try:
        data = request.get_json()
        text = data.get('text', '')
        model_type = data.get('model_type', 'baseline')
        
        if not text:
            return jsonify({'error': 'No text provided'}), 400
        
        if model_type == 'clinical_social' and clinical_social_model is not None:
            from scipy.sparse import hstack

            processed_text = clinical_social_preprocessor.preprocess(text)
            xw = clinical_word_vectorizer.transform([processed_text])
            xc = clinical_char_vectorizer.transform([processed_text])
            x = hstack([xw, xc])

            prediction = clinical_social_model.predict(x)[0]
            if hasattr(clinical_social_model, 'predict_proba'):
                probabilities = clinical_social_model.predict_proba(x)[0]
            else:
                # Fallback approximation when probability is unavailable
                dec = float(clinical_social_model.decision_function(x)[0])
                p1 = 1 / (1 + pow(2.718281828, -dec))
                probabilities = [1 - p1, p1]
            confidence = float(probabilities[prediction])

            result = {
                'prediction': 'Dementia' if prediction == 1 else 'Non-Dementia',
                'confidence': round(confidence * 100, 2),
                'probabilities': {
                    'Non-Dementia': round(float(probabilities[0]) * 100, 2),
                    'Dementia': round(float(probabilities[1]) * 100, 2)
                },
                'model_used': 'clinical_social'
            }
        elif model_type == 'baseline':
            # Preprocess text
            processed_text = preprocessor.preprocess(text)

            # Vectorize
            text_vector = vectorizer.transform([processed_text])

            # Predict
            prediction = model.predict(text_vector)[0]
            probabilities = model.predict_proba(text_vector)[0]

            # Get confidence score
            confidence = float(probabilities[prediction])

            result = {
                'prediction': 'Dementia' if prediction == 1 else 'Non-Dementia',
                'confidence': round(confidence * 100, 2),
                'probabilities': {
                    'Non-Dementia': round(probabilities[0] * 100, 2),
                    'Dementia': round(probabilities[1] * 100, 2)
                },
                'model_used': 'baseline'
            }
        else:
            advanced_pred = advanced_model_manager.predict(text, model_type=model_type)
            if advanced_pred is None:
                return jsonify({
                    'error': f'Advanced model "{model_type}" is not available. Train advanced models first.'
                }), 400
            advanced_pred['model_used'] = model_type
            result = advanced_pred
        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/evaluation', methods=['GET'])
def get_evaluation():
    """Get model evaluation results"""
    global evaluation_results
    merged = load_merged_evaluation_results()
    if merged is not None and not merged.empty:
        evaluation_results = merged
    elif evaluation_results is None or evaluation_results.empty:
        if os.path.exists('evaluation/model_comparison.csv'):
            try:
                evaluation_results = pd.read_csv('evaluation/model_comparison.csv')
            except Exception as e:
                print(f"Error loading evaluation results: {e}")
                return jsonify({'error': 'Evaluation results not available'}), 404
        else:
            return jsonify({'error': 'Evaluation results not available'}), 404

    results = evaluation_results.to_dict('records')
    
    # Check if confusion matrix exists
    cm_exists = os.path.exists('evaluation/confusion_matrix.png')
    advanced_cm_exists = os.path.exists('evaluation/confusion_matrix_advanced.png')

    # Graph inventory for frontend rendering
    graphs = {
        'confusion_matrix': cm_exists,
        'model_metrics_bar': os.path.exists('evaluation/model_metrics_bar.png'),
        'class_distribution': os.path.exists('evaluation/class_distribution.png'),
        'roc_curve': os.path.exists('evaluation/roc_curve.png'),
        'precision_recall_curve': os.path.exists('evaluation/precision_recall_curve.png'),
        'calibration_curve': os.path.exists('evaluation/calibration_curve.png'),
        'threshold_tradeoff': os.path.exists('evaluation/threshold_tradeoff.png'),
        'per_class_metrics': os.path.exists('evaluation/per_class_metrics.png'),
        'confusion_matrix_normalized': os.path.exists('evaluation/confusion_matrix_normalized.png'),
        'error_category_chart': os.path.exists('evaluation/error_category_chart.png'),
        'learning_curve': os.path.exists('evaluation/learning_curve.png'),
        'confusion_matrix_advanced': advanced_cm_exists,
        'advanced_model_metrics_bar': os.path.exists('evaluation/advanced_model_metrics_bar.png'),
        'roc_curve_advanced': os.path.exists('evaluation/roc_curve_advanced.png'),
        'precision_recall_curve_advanced': os.path.exists('evaluation/precision_recall_curve_advanced.png')
    }
    
    return jsonify({
        'models': results,
        'confusion_matrix': cm_exists,
        'advanced_models': advanced_status,
        'clinical_social_model': clinical_social_model is not None,
        'graphs': graphs
    })


@app.route('/evaluation/confusion_matrix.png')
def confusion_matrix():
    """Serve confusion matrix image"""
    return send_from_directory('evaluation', 'confusion_matrix.png')


@app.route('/evaluation/<path:filename>')
def evaluation_asset(filename):
    """Serve evaluation images."""
    return send_from_directory('evaluation', filename)


if __name__ == '__main__':
    print("Loading model...")
    if load_model():
        print("Starting Flask application...")
        app.run(debug=True, host='0.0.0.0', port=5000)
    else:
        print("ERROR: Could not load model. Please run train_models.py first.")
        sys.exit(1)
