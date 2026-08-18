import pandas as pd
import joblib

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier

# Load dataset
df = pd.read_csv(
    "Data/SMSSpamCollection",
    sep="\t",
    header=None,
    names=["label", "message"]
)

X = df["message"]
y = df["label"]

# Adaptive pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer(stop_words="english")),
    ("clf", SGDClassifier(
        loss="log_loss",
        max_iter=1000
    ))
])

# Train model
model.fit(X, y)

# Save model
joblib.dump(model, "spam_model.pkl")

print("Adaptive model trained successfully")