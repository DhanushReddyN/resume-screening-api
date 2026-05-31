from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel
from utils.preprocess import clean_resume
from utils.pdf_reader import extract_text_from_pdf
import pickle
app = FastAPI()

# Load saved objects
model = pickle.load(open("models/model.pkl", "rb"))
tfidf = pickle.load(open("models/tfidf.pkl", "rb"))
encoder = pickle.load(open("models/encoder.pkl", "rb"))


@app.get("/")
def home():
    return {"message": "Resume Screening API Running"}

# Define a Pydantic model for the request body

class ResumeRequest(BaseModel):
    resume: str


# Example usage:

@app.post("/predict")
def predict(data: ResumeRequest):

    cleaned = clean_resume(data.resume)

    vector = tfidf.transform([cleaned])

    prediction = model.predict(vector)

    category = encoder.inverse_transform(prediction)

    probabilities = model.predict_proba(vector)
    confidence = max(probabilities[0])

    return {
        "predicted_category": category[0],
        "confidence": confidence
    }


# Endpoint to handle PDF file uploads

@app.post("/predict-pdf")
async def predict_pdf(file: UploadFile = File(...)):

    text = extract_text_from_pdf(file.file)
    print(text[:1000])

    cleaned = clean_resume(text)

    vector = tfidf.transform([cleaned])

    probabilities = model.predict_proba(vector)[0]

    top_indices = probabilities.argsort()[-3:][::-1]

    predictions = []

    for idx in top_indices:
        category = encoder.inverse_transform([idx])[0]

        predictions.append({
         "category": category,
         "confidence": round(float(probabilities[idx]) * 100, 2)
    })
    return {
        "predictions": predictions
}