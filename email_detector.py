
import joblib

print("================================")
print("     PHISHING EMAIL DETECTOR")
print("================================")

# Load the trained model
model = joblib.load("model/phishing_model.pkl")

# Load the TF-IDF vectorizer
vectorizer = joblib.load("model/tfidf_vectorizer.pkl")

print("Enter your email message (type END on a new line when finished):")
lines = []

while True:
    line = input()
    if line.strip().upper() == "END":
        break
    lines.append(line)

email = "\n".join(lines)

# Convert email text into numbers
email_features = vectorizer.transform([email])

# Predict email category
prediction = model.predict(email_features)
suspicious_words = [
    "won money",
    "claim your prize",
    "verify your bank account",
    "click this link",
    "urgent action"
]

found_words = []

for word in suspicious_words:
    if word in email.lower():
        found_words.append(word)
probabilities = model.predict_proba(email_features)[0]

confidence = max(probabilities) * 100

print("\nEmail Classification:", prediction[0])
print("Confidence:", round(confidence, 2), "%")

if found_words:
    print("Suspicious phrases found:")
    for word in found_words:
        print("-", word)
else:
    print("No suspicious phrases found.")