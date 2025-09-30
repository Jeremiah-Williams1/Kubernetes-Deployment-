from fastapi import FastAPI
from pydantic import BaseModel
from typing import Union, List
from transformers import pipeline

sentiment_pipeline = pipeline("sentiment-analysis")

app = FastAPI()

class TextInput(BaseModel):
    text: Union[str, List[str]]

@app.get("/")
def read_root():
    return {"message": "Welcome to the Sentiment Analysis API!"}

@app.post("/analyze/")
def analyze_sentiment(input: TextInput):
    result = sentiment_pipeline(input.text)
    return {"result": result}
