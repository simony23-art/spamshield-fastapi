from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

import joblib
import sqlite3
import os

app = FastAPI()

templates = Jinja2Templates(directory="templates")

app.mount("/static", StaticFiles(directory="static"), name="static")

# Load trained model
model = joblib.load("spam_model.pkl")


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse(
        request,             
        "index.html",        
        {}                   
    )

@app.post("/predict", response_class=HTMLResponse)
def predict(request: Request, message: str = Form(...)):
    
    # Force FastAPI to read the newly retrained model from disk
    current_model = joblib.load("spam_model.pkl")
    
    prediction = current_model.predict([message])[0]
    probability = current_model.predict_proba([message]).max()

    return templates.TemplateResponse(
        request, 
        "index.html", 
        {
            "request": request,
            "prediction": prediction,
            "confidence": round(float(probability) * 100, 2),
            "message": message
        }
    )

@app.post("/feedback")
def feedback(
    message: str = Form(...),
    correct_label: str = Form(...)
):

    conn = sqlite3.connect("feedback.db")
    cursor = conn.cursor()

    # Create table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            message TEXT,
            correct_label TEXT
        )
    """)

    # Save feedback
    cursor.execute("""
        INSERT INTO feedback (message, correct_label)
        VALUES (?, ?)
    """, (message, correct_label))

    conn.commit()

    # Count feedback rows
    cursor.execute("SELECT COUNT(*) FROM feedback")

    feedback_count = cursor.fetchone()[0]

    conn.close()

    if feedback_count % 3 == 0:

        os.system("python retrain.py")

        return {
            "status": "Feedback saved and model retrained!"
        }

    return {
        "status": "Feedback saved"
    }