# Quick Start Guide

## Prerequisites
- Python 3.8 or higher
- pip (Python package manager)

## Step-by-Step Instructions

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the Models
Run the training script to train and compare ML models:
```bash
python train_models.py
```

**What happens:**
- Loads training and validation data
- Preprocesses text (lowercasing, tokenization, stopword removal, lemmatization)
- Extracts features using TF-IDF
- Trains 3 models: Logistic Regression, SVM, Multinomial Naive Bayes
- Compares performance and selects best model
- Generates confusion matrix and error analysis
- Saves models to `models/` directory

**Expected time:** 2-5 minutes depending on your system

### 3. Start the Web Application
```bash
python app.py
```

### 4. Open in Browser
Navigate to: **http://localhost:5000**

### 5. Use the Application
- Enter text in the input box
- Click "Classify Text" button
- View prediction, confidence score, and probabilities
- See model comparison table and confusion matrix

## Windows Users
You can also use the batch files:
- `run_training.bat` - Run training
- `run_app.bat` - Start web app

## Troubleshooting

### "Model not found" error
- Make sure you ran `train_models.py` first
- Check that `models/` directory contains the saved models

### NLTK data download
- The script will automatically download required NLTK data on first run
- This may take a minute or two

### Port 5000 already in use
- Change the port in `app.py` (line 117)
- Or close the application using port 5000

## Project Structure
```
MINOR/
├── data/              # Data loading modules
├── preprocessing/      # NLP preprocessing
├── evaluation/        # Model evaluation
├── models/            # Saved models (after training)
├── static/            # CSS and JavaScript
├── templates/         # HTML templates
├── train_models.py    # Training script
└── app.py             # Web application
```

## Next Steps
- Experiment with different text inputs
- Review the model comparison results
- Check the confusion matrix to understand model performance
- Read the README.md for detailed documentation
