# SupportIQ

SupportIQ is a machine learning based customer support intent classification application.

It takes a customer's support query as input and predicts the appropriate intent using Natural Language Processing and Machine Learning.

## Features

- Customer support query classification
- TF-IDF based text vectorization
- SVM-based machine learning model
- Interactive Streamlit interface
- Pre-trained model for prediction

## Tech Stack

- Python
- Scikit-learn
- TF-IDF
- Support Vector Machine (SVM)
- Streamlit
- Joblib

## Project Structure

```text
SupportIQ/
│
├── app.py
│
├── models/
│   ├── svm_model.pkl
│   ├── tfidf_vectorizer.pkl
│   └── intent_mapping.pkl
│
├── notebooks/
│   └── SupportIQ_Model.ipynb
│
├── assets/
│   └── screenshot.png
│
├── requirements.txt
├── README.md
└── .gitignore