from fastapi import FastAPI,HTTPException
from pydantic import BaseModel
import uvicorn
import joblib
import pandas as pd
import numpy as np
import tensorflow as tf

app=FastAPI(title="Loan Approval Prediction API",)
MODEL_PATH=r"D:\mlproject6\MODELS\loan_model.h5"
PREPROCESSOR_PATH=r"D:\mlproject6\MODELS\preprocessor.joblib"

model=tf.keras.models.load_model(MODEL_PATH)
preprocessor=joblib.load(PREPROCESSOR_PATH)

class LoanApplication(BaseModel):
    credit_policy: int
    purpose: str
    int_rate: float
    installment: float
    log_annual_inc: float
    dti: float
    fico: int
    days_with_cr_line: float
    revol_bal: int
    revol_util: float
    inq_last_6mths: int
    delinq_2yrs: int
    pub_rec: int

@app.get("/")
def home():
    return {"message": "Welcome to the Loan Approval Prediction API!"}

@app.post("/predict")
def predict(loan_application:LoanApplication):
    try:
        data=pd.DataFrame([loan_application.dict()])
        column_mapping = {
            "credit_policy": "credit.policy",
            "int_rate": "int.rate",
            "log_annual_inc": "log.annual.inc",
            "days_with_cr_line": "days.with.cr.line",
            "revol_bal": "revol.bal",
            "revol_util": "revol.util",
            "inq_last_6mths": "inq.last.6mths",
            "delinq_2yrs": "delinq.2yrs",
            "pub_rec": "pub.rec"
        }
        data = data.rename(columns=column_mapping)
        preprocessed_data=preprocessor.transform(data)
        prediction=model.predict(preprocessed_data)[0][0]
        high_risk=bool(prediction>=0.5)

        return {"risk_score":float(prediction),
                "status":"high_risk" if high_risk else "Approved",
                "decision threshold":0.5}
    except Exception as e:
        return HTTPException(status_code=500,detail=str(e))

if __name__=="__main__":
    uvicorn.run(app,host="127.0.0.1",port=8000)
