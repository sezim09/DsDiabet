from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import uvicorn

diabetes_app = FastAPI()

scaler = joblib.load('scaler (13).pkl')
model = joblib.load('diabets_model.pkl')


class PatientData(BaseModel):
    Pregnancies: float
    Glucose: float
    BloodPressure: float
    SkinThickness: float
    Insulin: float
    BMI: float
    DiabetesPedigreeFunction: float
    Age: float

@diabetes_app.post("/predict/")
async def predict(patient: PatientData):
    data = patient.dict()
    features = list(data.values())

    scaled = scaler.transform([features])
    prediction = model.predict(scaled)[0]
    probability = model.predict_proba(scaled)[0][1]

    return {
        "has_diabetes": bool(prediction),
        "probability": round(probability, 2)
    }




if __name__ == '__main__':
    uvicorn.run(diabetes_app, host='127.0.0.1', port=8050)