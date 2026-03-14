from fastapi import APIRouter, UploadFile, HTTPException, BackgroundTasks
from app.schemas.message import MessageResponse
import shutil
import logging

from app.core.config import storage_path
from app.services.ingestion import ingest_pdf, delete_vectors

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post("/{topic}", response_model=MessageResponse)
async def upload(topic: str, file: UploadFile, background_tasks: BackgroundTasks):
    topic_path = storage_path / topic
    if not topic_path.exists():
        raise HTTPException(
            status_code=400, detail=f"Could not upload file to {topic} as it does not exist")
    if file.content_type != "application/pdf":
        raise HTTPException(
            status_code=415, detail="Only PDF files are supported")
    data_path = topic_path / "data"
    data_path.mkdir(exist_ok=True)
    file_path = topic_path / "data" / f"{file.filename}"
    try:
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        background_tasks.add_task(
            ingest_pdf, topic, file.filename)
        return {"message": f"File uploaded to {topic}"}

    except Exception as e:
        logger.exception(e)
        raise HTTPException(status_code=500, detail="Internal server error")
    finally:
        file.file.close()


@router.delete("/{topic}/{file_name}", response_model=MessageResponse)
async def delete(topic: str, file_name: str, background_tasks: BackgroundTasks):
    topic_path = storage_path / topic
    file_path = topic_path / "data" / file_name
    if not file_path.exists():
        raise HTTPException(
            status_code=400, detail=f"No file of filename: {file_name} found in the topic: {topic}")
    file_path.unlink()
    background_tasks.add_task(
        delete_vectors, topic, file_name)
    return {"message": f"file: {file_name} deleted successfully"}
