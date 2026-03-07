from fastapi import FastAPI
from app.routes import upload, topic, chat
import logging

logging.basicConfig(level=logging.INFO)

app = FastAPI()
app.include_router(upload.router, prefix="/upload")
app.include_router(topic.router, prefix="/topic")
app.include_router(chat.router, prefix="/chat")


@app.get("/")
def root_loader():
    return {"message": "ResearchBook server has started on port: 8000"}
