from pydantic import BaseModel

class MessageRequest(BaseModel):
    message : str

class PredictedResponse(BaseModel):
    label : str