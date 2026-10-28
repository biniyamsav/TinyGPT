import os
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from generate import load_trained_model, generate

CHECKPOINT_PATH = os.environ.get("CHECKPOINT", "tinygpt_checkpoint.pt")

app = FastAPI()
model = load_trained_model(CHECKPOINT_PATH)   # loaded once, when the server starts


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=500)
    max_new_tokens: int = Field(default=100, ge=1, le=300)
    greedy: bool = False


@app.post("/generate")
def generate_text(req: GenerateRequest):
    text = generate(model, req.prompt, req.max_new_tokens, greedy=req.greedy)
    return {"text": text}


@app.get("/")
def home():
    return FileResponse("index.html")