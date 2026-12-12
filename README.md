# Titanic Survival Predictor (Streamlit)

A small interactive web app that predicts the chance a Titanic passenger survived, using a decision tree (max depth 4) trained with scikit-learn.

- **Inputs:** ticket class, sex, age, fare
- **Output:** estimated chance of survival (live prediction with `predict_proba`)
- **Model accuracy:** about 80% on unseen test data (baseline: 59%)
- **Files:** `app.py` (the app), `train.py` (trains and saves the model), `model.joblib` (saved model), `requirements.txt`

Run locally:

```
pip install -r requirements.txt
streamlit run app.py
```

This is a learning exercise on a historical dataset. It collects no personal data and is not advice.
