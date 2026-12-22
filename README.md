# Phishing Email Detection Using Machine Learning

## Project Description
This project uses machine learning to classify email messages as phishing or safe.

## Technologies Used
- Python
- Pandas
- Scikit-learn
- TF-IDF Vectorization
- Logistic Regression
- Naive Bayes

## Machine Learning Models
Two machine learning algorithms were tested:

- Logistic Regression: 97.77% accuracy
- Naive Bayes: 97.06% accuracy

Logistic Regression achieved the higher accuracy on the test dataset.

## Project Files
- `train_model.py` – Trains and evaluates the machine learning models.
- `email_detector.py` – Predicts whether an email is phishing or safe.
- `dataset/` – Contains the email dataset.
- `model/` – Stores the trained model and TF-IDF vectorizer.

## How to Run

Install the required libraries:

```bash
pip install pandas scikit-learn matplotlib seaborn joblib
```

Train the models:

```bash
python train_model.py
```

Run the email detector:

```bash
python email_detector.py
```

## Results
The Logistic Regression model achieved 97.77% accuracy on the test dataset.

## Conclusion
This project demonstrates how machine learning and text processing can be used to identify potentially phishing emails.