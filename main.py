from pathlib import Path

import joblib
from fastapi import FastAPI
from pydantic import BaseModel, Field

from batch_predict import add_messages, get_results


app = FastAPI(title="SMS Spam Detection API")
model = joblib.load(Path(__file__).with_name("model.joblib"))


class Message(BaseModel):
    model_config = {"str_strip_whitespace": True}
    message: str = Field(min_length=1)


@app.get("/")
def root():
    return {"message": "ML API is running"}


@app.post("/predict")
def predict(body: Message):
    prediction = model.predict([body.message])[0]
    add_messages([body.message])
    return {"prediction": prediction}


@app.post("/batch", status_code=202)
def queue_message(body: Message):
    message_id = add_messages([body.message])[0]
    return {"id": message_id, "status": "pending"}


@app.get("/batch")
def batch_results():
    return get_results()
