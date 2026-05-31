# Resume Screening API using Machine Learning and FastAPI

## Overview

Resume Screening API is an NLP-based machine learning project that automatically classifies resumes into job categories such as Data Science, Java Developer, Python Developer, DevOps Engineer, Testing, Business Analyst, and more.

The project uses TF-IDF vectorization and Logistic Regression for resume classification and provides REST APIs using FastAPI. It also supports PDF resume uploads for automatic text extraction and prediction.

---

## Features

* Resume classification using Machine Learning
* NLP text preprocessing
* TF-IDF vectorization
* Logistic Regression model
* FastAPI REST API
* PDF resume upload support
* Confidence score prediction
* Interactive Swagger UI documentation

---

## Tech Stack

* Python
* FastAPI
* Scikit-learn
* Pandas
* NumPy
* PyPDF2
* Uvicorn

---

## Project Structure

```text
resume-screening-api/
│
├── app.py
├── train.py
├── requirements.txt
├── README.md
│
├── dataset/
│   └── Resume Screening.csv
│
├── models/
│   ├── model.pkl
│   ├── tfidf.pkl
│   └── encoder.pkl
│
└── utils/
    ├── preprocess.py
    └── pdf_reader.py
```

---

## Machine Learning Pipeline

Resume Text / PDF
↓
Text Extraction
↓
Text Preprocessing
↓
TF-IDF Vectorization
↓
Logistic Regression
↓
Category Prediction

---

## Installation

Clone the repository:

```bash
git clone <repository-url>
cd resume-screening-api
```

Create virtual environment:

```bash
python -m venv venv
```

Activate virtual environment:

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Run the Application

```bash
uvicorn app:app --reload
```

API will be available at:

```text
http://127.0.0.1:8000
```

Swagger Documentation:

```text
http://127.0.0.1:8000/docs
```

---

## API Endpoints

### Home

```http
GET /
```

Response:

```json
{
  "message": "Resume Screening API Running"
}
```

### Predict from Text

```http
POST /predict
```

Request:

```json
{
  "resume": "Python Pandas NumPy Machine Learning TensorFlow"
}
```

Response:

```json
{
  "predicted_category": "Data Science",
  "confidence": 98.7
}
```

### Predict from PDF

```http
POST /predict-pdf
```

Upload a PDF resume and receive the predicted category.

---

## Model Performance

* Dataset Size: 962 resumes
* Categories: 25
* Algorithm: Logistic Regression
* Vectorization: TF-IDF
* Accuracy: 99.48%

---

## Future Improvements

* Top-3 category predictions
* Resume and Job Description matching
* Skill gap analysis
* Deployment on Render/AWS
* Docker containerization

---

## Author

Dhanush Reddy N

Machine Learning | FastAPI | NLP | AI Engineering

