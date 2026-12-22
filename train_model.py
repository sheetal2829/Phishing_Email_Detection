
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
data = pd.read_csv("dataset/Phishing_Email.csv")
data = data.dropna(subset=["Email Text"])
data["Email Text"] = data["Email Text"].str.strip()
data = data[data["Email Text"].str.lower() != "empty"]
data = data.drop_duplicates(subset=["Email Text"])
print("Remaining empty entries:", 
      data["Email Text"].str.strip().str.lower().eq("empty").sum())
data = data.drop(columns=["Unnamed: 0"])
print("Duplicate emails:", data["Email Text"].duplicated().sum())
duplicate_labels = data.groupby("Email Text")["Email Type"].nunique()

print("Emails with conflicting labels:", (duplicate_labels > 1).sum())
conflicting_emails = duplicate_labels[duplicate_labels > 1].index

for email_text in conflicting_emails:
    matching_rows = data[data["Email Text"] == email_text]

    print("\nConflicting email:", repr(email_text))
    print("Number of occurrences:", len(matching_rows))
    print("Label counts:")
    print(matching_rows["Email Type"].value_counts())
conflicting_emails = duplicate_labels[duplicate_labels > 1].index

for email_text in conflicting_emails:
    print("\nConflicting email:")
    print(email_text)

    print("Labels:")
    print(data[data["Email Text"] == email_text]["Email Type"].tolist())
print(data.head())

print("Dataset size:", data.shape)

print("\nEmail category counts:")
print(data["Email Type"].value_counts())

print("\nMissing values in each column:")
print(data.isnull().sum())

# Separate email text and labels
X = data["Email Text"]
y = data["Email Type"]

print("\nEmail text and labels separated successfully!")
print("Total emails:", len(X))
print("Total labels:", len(y))
# Split data into training and testing sets
X = data["Email Text"]
y = data["Email Type"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


overlap = set(X_train).intersection(set(X_test))

print("Emails shared between training and testing:", len(overlap))
print("\nTraining and testing data:")
print("Training emails:", len(X_train))
print("Testing emails:", len(X_test))
print("Testing emails:", len(X_test))

# Convert email text into numerical features
vectorizer = TfidfVectorizer(max_features=5000)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

print("\nTF-IDF conversion completed!")
print("Training data shape:", X_train_tfidf.shape)
print("Testing data shape:", X_test_tfidf.shape)
# Train the machine learning model
model = LogisticRegression(max_iter=1000)

model.fit(X_train_tfidf, y_train)
nb_model = MultinomialNB()
nb_model.fit(X_train_tfidf, y_train)

nb_predictions = nb_model.predict(X_test_tfidf)

nb_accuracy = accuracy_score(y_test, nb_predictions)

print("Naive Bayes Accuracy:", nb_accuracy * 100, "%")

print("\nMachine learning model trained successfully!")
# Test the model
y_pred = model.predict(X_test_tfidf)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy * 100, "%")

# Classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred, digits=4))

# Confusion matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
# Save the trained model and vectorizer
joblib.dump(model, "model/phishing_model.pkl")
joblib.dump(vectorizer, "model/tfidf_vectorizer.pkl")

print("\nModel and vectorizer saved successfully!")