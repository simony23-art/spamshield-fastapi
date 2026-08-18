import sqlite3
import pandas as pd
import joblib

# Load model
model = joblib.load("spam_model.pkl")

# Connect database
conn = sqlite3.connect("feedback.db")

# Read feedback
df = pd.read_sql_query(
    "SELECT * FROM feedback",
    conn
)

conn.close()

# Check feedback
if len(df) == 0:
    print("No feedback available.")
    exit()

# Messages
X_new = df["message"]

# Clean labels
y_new = (
    df["correct_label"]
    .str.strip()
    .str.lower()
)

# Access pipeline parts
tfidf = model.named_steps["tfidf"]
clf = model.named_steps["clf"]

# Transform text
X_vectorized = tfidf.transform(X_new)

# Debug labels
print(y_new.unique())

# Incremental learning
clf.partial_fit(
    X_vectorized,
    y_new,
    classes=["ham", "spam"]
)

# Save updated model
joblib.dump(model, "spam_model.pkl")

print("Model updated successfully using feedback!")