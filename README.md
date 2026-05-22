# Dementia Classification Using NLP

A complete end-to-end NLP project for classifying text related to dementia using machine learning techniques.

## Project Overview

This project implements a text classification system that can identify whether a given text (tweet, post, etc.) is related to dementia or not. The system uses:

- **NLP Preprocessing**: Lowercasing, tokenization, stopword removal, lemmatization
- **Feature Extraction**: TF-IDF Vectorization
- **Machine Learning Models**: Logistic Regression, SVM, Multinomial Naive Bayes
- **Advanced Deep Models**: BERT, XLNet, and BERT+CNN+BiLSTM
- **Web Interface**: Modern Flask-based web application

## Project Structure

```
MINOR/
├── data/                    # Data loading modules
│   ├── __init__.py
│   └── data_loader.py
├── preprocessing/            # NLP preprocessing modules
│   ├── __init__.py
│   └── text_preprocessor.py
├── evaluation/              # Model evaluation modules
│   ├── __init__.py
│   └── model_evaluator.py
├── models/                  # Saved models (generated after training)
├── app/                     # Flask application
│   └── __init__.py
├── static/                  # CSS and JavaScript files
│   ├── style.css
│   └── script.js
├── templates/               # HTML templates
│   └── index.html
├── train_models.py          # Model training script
├── app.py                   # Flask web application entry point
├── requirements.txt         # Python dependencies
└── README.md               # This file
```

## Installation

**Python:** This project is pinned to **Python 3.10.11** (matches `app.py` startup check). Use a virtual environment:

```bash
# Windows (recommended)
py -3.10.11 -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

1. **Clone or download this project**

2. **Create/activate the venv** (see above), then **install Python dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Ensure data files are in the project root:**
   - `SMM4H-HeaRD-2025-Task3-Training.tsv`
   - `SMM4H-HeaRD-2025-Task3-Validation.tsv`
   - `SMM4H-HeaRD-2025-Task3-Test-Unlabeled.tsv`

## Usage

### Step 1: Train the Models

First, train and compare the ML models:

```bash
python train_models.py
```

To train advanced models (BERT, XLNet, BERT+CNN+BiLSTM):

```bash
python train_advanced_models.py
```

To train clinical + social mental-health extensions:

```bash
python train_clinical_social_models.py
```

This adds:
- Improved dementia text model from local TSV data (word+char TF-IDF with tuned classifiers)
- Clinical profile model from local CSV (`dx-mmse.csv`)
- Social mental-health distress model from an internet dataset (if available)

This will:
- Load and preprocess the training and validation data
- Extract features using TF-IDF
- Train three models (Logistic Regression, SVM, Naive Bayes)
- Compare their performance
- Select the best model based on F1-score
- Generate confusion matrix and error analysis
- Save the best model, vectorizer, and preprocessor

**Output:**
- Trained models saved in `models/` directory
- Evaluation results in `evaluation/` directory
- Confusion matrix visualization

### Step 2: Run the Web Application

With the venv activated, start the Flask web server:

```bash
python app.py
```

On Windows you can double‑click **`run_app.bat`** (uses `venv\Scripts\python.exe` and checks for Python **3.10.11**).

The application will be available at: **http://localhost:5000** (or **http://127.0.0.1:5000**)

### Step 3: Use the Web Interface

1. Open your browser and navigate to `http://localhost:5000`
2. Enter text in the input box
3. Click "Classify Text" to get predictions
4. View model comparison results and confusion matrix

## Features

### 1. NLP Preprocessing
- Lowercasing
- URL removal
- User mention and hashtag cleaning
- Punctuation removal
- Number removal
- Tokenization
- Stopword removal
- Lemmatization

### 2. Feature Extraction
- **TF-IDF Vectorization**: Chosen because it captures word importance relative to document frequency, works well with traditional ML models, and is computationally efficient.

### 3. Model Comparison
The system trains and compares:
- **Logistic Regression**: Fast and interpretable
- **Support Vector Machine (SVM)**: Good for text classification
- **Multinomial Naive Bayes**: Efficient for text data

### 4. Evaluation Metrics
- Accuracy
- Precision
- Recall
- F1-Score

### 5. Error Analysis (Enhanced)
- Confusion matrix visualization
- Misclassified sample identification with pattern detection
- Context-aware error analysis detecting:
  - Uncertainty/speculation markers
  - Past tense references
  - Questioning/denial patterns
  - Negation near dementia terms
  - Secondary topic mentions
  - Educational/informational content
- Comprehensive error analysis report (CSV)

### 6. Web Application
- Modern, responsive UI
- Real-time text classification
- Confidence scores
- Model comparison table
- Confusion matrix visualization

## Technical Details

### Why TF-IDF?
TF-IDF (Term Frequency-Inverse Document Frequency) is chosen because:
- It captures word importance relative to document frequency
- Better than simple bag-of-words as it downweights common words
- Works well with traditional ML models
- Computationally efficient for this task size
- Uses unigrams and bigrams to capture some contextual patterns

### Enhanced Error Analysis
The error analysis system uses a **Context Analyzer** that detects:
- **Uncertainty markers**: "probably", "maybe", "undiagnosed", "don't know"
- **Past tense indicators**: "had", "was diagnosed", "died from", "late"
- **Questioning patterns**: "are you positive", "does he have", "is she"
- **Negation detection**: Identifies negation words near dementia terms
- **Secondary mentions**: Detects when dementia is mentioned as a side topic
- **Informational content**: Identifies educational/informational posts

This provides specific, actionable reasons for each misclassification rather than generic explanations.

### Model Selection
The best model is automatically selected based on F1-score, which balances precision and recall.

## File Descriptions

- **train_models.py**: Main training script that trains and compares models
- **train_advanced_models.py**: Advanced model training script (BERT/XLNet/BERT+CNN+BiLSTM)
- **train_clinical_social_models.py**: Clinical and social mental-health model training
- **app.py**: Flask web application with prediction and evaluation endpoints
- **advanced_inference.py**: Advanced model inference manager for optional transformer/hybrid models
- **data/data_loader.py**: Functions to load TSV files
- **preprocessing/text_preprocessor.py**: NLP text preprocessing functions
- **preprocessing/context_analyzer.py**: Context pattern detection for error analysis
- **evaluation/model_evaluator.py**: Model evaluation and comparison utilities with enhanced error analysis

## Notes

- The project uses traditional ML models (no deep learning) for simplicity and interpretability
- The project now supports both traditional ML baseline and optional advanced deep models
- All preprocessing is done using NLTK
- The web interface uses a modern dark theme with good contrast for readability
- Models are saved using joblib for easy loading

## Troubleshooting

1. **NLTK data not found**: The script will automatically download required NLTK data on first run
2. **Model not found**: Make sure to run `train_models.py` before starting the web app
3. **Port already in use**: Change the port in `app.py` if port 5000 is occupied

## License

This is an academic project for educational purposes.

## Author

Created as part of a minor academic project demonstrating NLP and ML techniques.
