import pandas as pd
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score

# Load Dataset
df = pd.read_csv("dataset/fake_job_postings.csv")

# Select Features
columns = [
    "title",
    "location",
    "company_profile",
    "description",
    "requirements",
    "benefits"
]

X = df[columns].fillna("").astype(str).agg(" ".join, axis=1)
y = df["fraudulent"].astype(int)

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Create ML Pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        stop_words="english",
        max_features=100000,
        ngram_range=(1, 2)
    )),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ))
])

# Train Model
print("Training Started...")

model.fit(X_train, y_train)

# Prediction
predictions = model.predict(X_test)

# Evaluation
print("Accuracy:", accuracy_score(y_test, predictions))

print(classification_report(
    y_test,
    predictions,
    target_names=["Genuine", "Fake"]
))

# Save Model
Path("models").mkdir(exist_ok=True)

joblib.dump(model, "models/fake_job_model.pkl")

print("Model Saved Successfully!")