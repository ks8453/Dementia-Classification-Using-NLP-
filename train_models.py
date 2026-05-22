"""
Model Training and Comparison Script
Trains multiple ML models and compares their performance
"""

import os
import sys
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.naive_bayes import MultinomialNB

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data.data_loader import load_training_data, load_validation_data, prepare_data
from preprocessing.text_preprocessor import TextPreprocessor
from evaluation.model_evaluator import ModelEvaluator


def train_and_compare_models():
    """
    Main function to train and compare ML models
    """
    print("=" * 60)
    print("Dementia Classification Using NLP - Model Training")
    print("=" * 60)
    
    # Step 1: Load data
    print("\n[1/6] Loading data...")
    train_df = load_training_data('SMM4H-HeaRD-2025-Task3-Training.tsv')
    val_df = load_validation_data('SMM4H-HeaRD-2025-Task3-Validation.tsv')
    
    print(f"Training samples: {len(train_df)}")
    print(f"Validation samples: {len(val_df)}")
    
    # Step 2: Prepare data
    print("\n[2/6] Preparing data...")
    X_train, y_train, X_val, y_val = prepare_data(train_df, val_df)
    
    # Step 3: Preprocess text
    print("\n[3/6] Preprocessing text...")
    preprocessor = TextPreprocessor()
    print("Preprocessing training data...")
    X_train_processed = preprocessor.preprocess_batch(X_train)
    print("Preprocessing validation data...")
    X_val_processed = preprocessor.preprocess_batch(X_val)
    
    # Step 4: Feature extraction using TF-IDF
    print("\n[4/6] Extracting features using TF-IDF...")
    # TF-IDF is chosen because:
    # - It captures word importance relative to document frequency
    # - Better than simple bag-of-words as it downweights common words
    # - Works well with traditional ML models
    # - Computationally efficient for this task size
    max_features = 5000  # Limit vocabulary size for efficiency
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),  # Unigrams and bigrams
        min_df=2,  # Ignore terms that appear in less than 2 documents
        max_df=0.95  # Ignore terms that appear in more than 95% of documents
    )
    
    X_train_tfidf = vectorizer.fit_transform(X_train_processed)
    X_val_tfidf = vectorizer.transform(X_val_processed)
    
    print(f"Feature matrix shape: {X_train_tfidf.shape}")
    
    # Step 5: Train and compare models
    print("\n[5/6] Training and evaluating models...")
    evaluator = ModelEvaluator()
    
    models = {
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
        'SVM': SVC(kernel='linear', random_state=42, probability=True),
        'Multinomial Naive Bayes': MultinomialNB()
    }
    
    trained_models = {}
    
    for model_name, model in models.items():
        print(f"\nTraining {model_name}...")
        model.fit(X_train_tfidf, y_train)
        y_pred = model.predict(X_val_tfidf)
        
        # Evaluate model
        metrics = evaluator.evaluate_model(model_name, y_val, y_pred)
        print(f"  Accuracy: {metrics['Accuracy']:.4f}")
        print(f"  F1-Score: {metrics['F1-Score']:.4f}")
        
        trained_models[model_name] = model
    
    # Step 6: Display comparison table
    print("\n[6/6] Model Comparison Results:")
    print("=" * 60)
    comparison_df = evaluator.get_comparison_table()
    print(comparison_df.to_string(index=False))
    print("=" * 60)
    
    # Step 7: Select best model
    best_model_name = evaluator.get_best_model()
    print(f"\nBest Model (by F1-Score): {best_model_name}")
    best_model = trained_models[best_model_name]
    
    # Step 8: Error analysis for best model
    print("\nGenerating error analysis for best model...")
    y_pred_best = best_model.predict(X_val_tfidf)
    y_proba_best = best_model.predict_proba(X_val_tfidf)[:, 1]
    
    # Confusion matrix
    os.makedirs('evaluation', exist_ok=True)
    cm_path = 'evaluation/confusion_matrix.png'
    evaluator.generate_confusion_matrix(y_val, y_pred_best, best_model_name, cm_path)
    print(f"Confusion matrix saved to: {cm_path}")

    # Additional evaluation visualizations
    metric_chart_path = 'evaluation/model_metrics_bar.png'
    class_dist_path = 'evaluation/class_distribution.png'
    roc_path = 'evaluation/roc_curve.png'
    pr_path = 'evaluation/precision_recall_curve.png'
    calibration_path = 'evaluation/calibration_curve.png'
    threshold_tradeoff_path = 'evaluation/threshold_tradeoff.png'
    per_class_metrics_path = 'evaluation/per_class_metrics.png'
    normalized_cm_path = 'evaluation/confusion_matrix_normalized.png'
    error_category_path = 'evaluation/error_category_chart.png'
    learning_curve_path = 'evaluation/learning_curve.png'

    evaluator.generate_metric_bar_chart(comparison_df, metric_chart_path)
    evaluator.generate_class_distribution_chart(y_val, class_dist_path)
    roc_auc = evaluator.generate_roc_curve(y_val, y_proba_best, best_model_name, roc_path)
    avg_precision = evaluator.generate_precision_recall_curve(y_val, y_proba_best, best_model_name, pr_path)
    evaluator.generate_calibration_curve(y_val, y_proba_best, best_model_name, calibration_path)
    evaluator.generate_threshold_tradeoff_plot(y_val, y_proba_best, best_model_name, threshold_tradeoff_path)
    evaluator.generate_per_class_metrics_chart(y_val, y_pred_best, best_model_name, per_class_metrics_path)
    evaluator.generate_normalized_confusion_matrix(y_val, y_pred_best, best_model_name, normalized_cm_path)
    evaluator.generate_error_category_chart(X_val, y_val, y_pred_best, best_model_name, error_category_path)
    evaluator.generate_learning_curve(best_model, X_train_tfidf, y_train, best_model_name, learning_curve_path)
    print(f"Metrics bar chart saved to: {metric_chart_path}")
    print(f"Class distribution chart saved to: {class_dist_path}")
    print(f"ROC curve saved to: {roc_path} (AUC={roc_auc:.4f})")
    print(f"Precision-Recall curve saved to: {pr_path} (AP={avg_precision:.4f})")
    print(f"Calibration curve saved to: {calibration_path}")
    print(f"Threshold trade-off plot saved to: {threshold_tradeoff_path}")
    print(f"Per-class metrics chart saved to: {per_class_metrics_path}")
    print(f"Normalized confusion matrix saved to: {normalized_cm_path}")
    print(f"Error-category chart saved to: {error_category_path}")
    print(f"Learning curve saved to: {learning_curve_path}")
    
    # Misclassified samples
    misclassified = evaluator.find_misclassified_samples(
        X_val, y_val, y_pred_best, n_samples=5
    )
    
    print("\nTop 5 Misclassified Samples:")
    print("-" * 60)
    for i, sample in enumerate(misclassified, 1):
        print(f"\nSample {i}:")
        print(f"  Text: {sample['text']}")
        print(f"  True Label: {sample['true_label']}")
        print(f"  Predicted: {sample['predicted_label']}")
        print(f"  Reason: {sample['reason']}")
    
    # Generate comprehensive error analysis report
    print("\nGenerating comprehensive error analysis report...")
    error_report = evaluator.generate_error_analysis_report(
        X_val, y_val, y_pred_best,
        save_path='evaluation/error_analysis_report.csv'
    )
    print(f"Error analysis report saved to: evaluation/error_analysis_report.csv")
    print(f"Total misclassified samples: {len(error_report)}")
    
    # Step 9: Save best model and vectorizer
    print("\nSaving best model and vectorizer...")
    os.makedirs('models', exist_ok=True)
    model_path = 'models/best_model.joblib'
    vectorizer_path = 'models/tfidf_vectorizer.joblib'
    
    joblib.dump(best_model, model_path)
    joblib.dump(vectorizer, vectorizer_path)
    joblib.dump(preprocessor, 'models/preprocessor.joblib')
    
    print(f"Model saved to: {model_path}")
    print(f"Vectorizer saved to: {vectorizer_path}")
    
    # Save evaluation results
    comparison_df.to_csv('evaluation/model_comparison.csv', index=False)
    print(f"Comparison results saved to: evaluation/model_comparison.csv")
    
    print("\n" + "=" * 60)
    print("Training completed successfully!")
    print("=" * 60)
    
    return best_model, vectorizer, preprocessor, evaluator


if __name__ == "__main__":
    train_and_compare_models()
