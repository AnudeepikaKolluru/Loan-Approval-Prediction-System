from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np
import uvicorn

# Define expected input shape
class InputData(BaseModel):
    x1: float
    x2: float
    x3: float
    x4: float
    x5: float

# Load pre-trained scaler and model
scaler = joblib.load("Scaler.pkl")
model = joblib.load("model.pkl")

app = FastAPI()

@app.post("/predict/")
def predict(input_data: InputData):   # ✅ Must use colon, not equals sign
    # Convert to numpy array
    x_values = np.array([[
        input_data.x1,
        input_data.x2,
        input_data.x3,
        input_data.x4,
        input_data.x5
    ]])

    # Scale + predict
    scaled_x_values = scaler.transform(x_values)
    prediction = model.predict(scaled_x_values)
    prediction = int(prediction[0])

    return {"prediction": prediction}

if __name__ == "__main__":
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
