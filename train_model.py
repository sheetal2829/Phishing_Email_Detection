
import pandas as pd
import joblib
from difflib import SequenceMatcher
import matplotlib.pyplot as plt
import seaborn as sns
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
# Remove normalized duplicate emails before splitting
clean_data = pd.DataFrame({
    "Email": X,
    "Label": y
})

clean_data["Normalized_Email"] = (
    clean_data["Email"].astype(str).str.lower().str.split().str.join(" ")
)

clean_data = clean_data.drop_duplicates(
    subset="Normalized_Email",
    keep="first"
)

X = clean_data["Email"]
y = clean_data["Label"]

print("Dataset size after removing normalized duplicates:", len(X))

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

overlap = set(X_train).intersection(set(X_test))
normalized_emails = [
    " ".join(email.lower().split()) for email in X
]

duplicate_data = pd.DataFrame({
    "Email": normalized_emails,
    "Label": y
})

duplicate_groups = duplicate_data.groupby("Email")["Label"].nunique()

conflicting_duplicates = duplicate_groups[duplicate_groups > 1]

print("Conflicting duplicate groups:", len(conflicting_duplicates))

print("Total emails:", len(X))
print("Unique normalized emails:", len(set(normalized_emails)))
print("Normalized duplicate emails:", 
      len(normalized_emails) - len(set(normalized_emails)))

print("Emails shared between training and testing:", len(overlap))

print("\nTraining and testing data:")
print("Training emails:", len(X_train))
print("Testing emails:", len(X_test))
print("Shared emails:", len(overlap))
normalized_train = {
    " ".join(email.lower().split()) for email in X_train
}

normalized_test = {
    " ".join(email.lower().split()) for email in X_test
}

normalized_overlap = normalized_train.intersection(normalized_test)

print("Normalized train-test overlap:", len(normalized_overlap))
print("\nChecking overlapping emails:")

for email in normalized_overlap:
    print("\nOverlapping email:")
    print(email[:300])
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
# Calculate Precision, Recall, and F1-score
from sklearn.metrics import precision_score, recall_score, f1_score

precision = precision_score(y_test, y_pred, pos_label="Phishing Email")
recall = recall_score(y_test, y_pred, pos_label="Phishing Email")
f1 = f1_score(y_test, y_pred, pos_label="Phishing Email")

print("Precision:", round(precision * 100, 2), "%")
print("Recall:", round(recall * 100, 2), "%")
print("F1-score:", round(f1 * 100, 2), "%")
# Calculate False Positive Rate
cm_fpr = confusion_matrix(
    y_test,
    y_pred,
    labels=["Phishing Email", "Safe Email"]
)

fp = cm_fpr[1, 0]
tn = cm_fpr[1, 1]

false_positive_rate = fp / (fp + tn) * 100

print("False Positives:", fp)
print("True Negatives:", tn)
print("False Positive Rate:", round(false_positive_rate, 2), "%")
# Save model evaluation results
results = pd.DataFrame({
    "Metric": [
        "Precision",
        "Recall",
        "F1-score",
        "False Positive Rate"
    ],
    "Value (%)": [
        round(precision * 100, 2),
        round(recall * 100, 2),
        round(f1 * 100, 2),
        round(false_positive_rate, 2)
    ]
})

results.to_csv("model_evaluation_results.csv", index=False)

print("Evaluation results saved successfully!")
print("\nLogistic Regression Accuracy:", accuracy * 100, "%")
import matplotlib.pyplot as plt

models = ["Naive Bayes", "Logistic Regression"]
accuracies = [nb_accuracy * 100, accuracy * 100]

plt.figure(figsize=(8, 5))
plt.bar(models, accuracies)

plt.title("Phishing Email Detection - Model Accuracy Comparison")
plt.ylabel("Accuracy (%)")
plt.ylim(90, 100)

plt.savefig("model_comparison.png")
plt.show()

print("\nModel Accuracy:", accuracy * 100, "%")

# Classification report
# Classification report
report = classification_report(y_test, y_pred, digits=4)

print("\nClassification Report:")
print(report)

# Save classification report
with open("project_test/classification_report.txt", "w") as file:
    file.write(report)

print("Classification report saved successfully!")

# Confusion matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Phishing Email", "Safe Email"],
    yticklabels=["Phishing Email", "Safe Email"]
)

plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.title("Confusion Matrix - Logistic Regression")

plt.tight_layout()
plt.show()
import seaborn as sns

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")

plt.title("Confusion Matrix - Logistic Regression")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

plt.savefig("confusion_matrix.png")
plt.show()
# Save the trained model and vectorizer
joblib.dump(model, "model/phishing_model.pkl")
joblib.dump(vectorizer, "model/tfidf_vectorizer.pkl")

print("\nModel and vectorizer saved successfully!")