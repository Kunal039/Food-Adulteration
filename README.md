## Food Adulteration – ML Model & Web App

This project trains a multiclass classifier to predict the **adulterant** in food products using `food_adulteration_data.csv` and exposes it via a Flask web app.

The training script uses:
- Categorical and numeric preprocessing (imputation, scaling, one-hot encoding)
- XGBoost classifier
- Hyperparameter tuning optimized for **macro precision**
- Evaluation with accuracy, macro precision, classification report, and confusion matrix

The web app provides:
- A **Train Model** page to run the training pipeline
- A **Predict** page to enter product details and get the predicted adulterant (with class probabilities)

### Project structure

- `food_adulteration_data.csv` – dataset
- `train_model.py` – model training and evaluation
- `app.py` – Flask web app (training trigger + prediction UI)
- `templates/` – HTML templates
- `static/css/styles.css` – basic styling
- `requirements.txt` – Python dependencies
- `.gitignore` – ignores virtualenv, models, and IDE files

## Setup

1. Create and activate a virtual environment (recommended).
2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Train and Evaluate the Model (CLI)

From the project folder (where the CSV lives):

```bash
python train_model.py
```

This will:
- Load `food_adulteration_data.csv`
- Split into train/test with stratification
- Tune XGBoost hyperparameters (RandomizedSearchCV, 5-fold CV) using macro precision
- Print evaluation metrics on the test set
- Save the best model to `models/best_adulterant_model.joblib`

## Run the Web App

Make sure dependencies are installed, then run:

```bash
python app.py
```

Open `http://localhost:5000` in your browser to:
- Go to **Train Model** to (re)train and save the model
- Go to **Predict** to fill in product details and see the predicted adulterant

## Initialize Git and Push to GitHub

From the project folder:

```bash
git init
git add .
git commit -m "Initial commit: food adulteration model and web app"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo>.git
git push -u origin main
```
