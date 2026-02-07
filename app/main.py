import uvicorn
from fastapi import FastAPI
from app.schemas import MessageRequest, PredictedResponse
from app.predict import predict_spam
app = FastAPI()

@app.post("/predict",response_model=PredictedResponse)
def predict(request : MessageRequest):
    label = predict_spam(request.message)
    return PredictedResponse(
        label = label
    )

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
