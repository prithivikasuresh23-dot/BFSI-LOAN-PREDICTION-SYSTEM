
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI(title="Loan Interest Rate Prediction")

model = joblib.load("loan_interest_model.pkl")

class LoanDetails(BaseModel):
    Age: float
    Income: float
    Credit_Score: float
    Loan_Amount: float
    Loan_Term: float
    Existing_Loan: float
    Debt_to_Income: float
    Employment_Status_Self_Employed: float

@app.get("/")
def home():
    return FileResponse("index1.html")

@app.post("/predict")
def predict(data: LoanDetails):
    input_data = pd.DataFrame([data.model_dump()])

    prediction = model.predict(input_data)

    return {
        "Predicted_Interest_Rate": round(float(prediction[0]), 2)
    }
