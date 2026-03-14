from fastapi import APIRouter, HTTPException
from app.schemas.topic import Topic
from app.schemas.message import MessageResponse
from app.core.config import storage_path
import logging
logger = logging.getLogger(__name__)

router = APIRouter()


@router.post("/", response_model=MessageResponse)
async def create_topic(topic: Topic):
    topic_path = storage_path / topic.name
    try:
        topic_path.mkdir(exist_ok=False)
        return {"message": "created topic"}
    except FileExistsError:
        raise HTTPException(status_code=409, detail="topic already exists")
    except Exception as e:
        logger.exception(e)
        raise HTTPException(status_code=500, detail="Internal Server Error")


@router.delete("/{topic}", response_model=MessageResponse)
async def delete_topic(topic: str):
    topic_path = storage_path / topic
    if topic_path.exists():
        topic_path.rmdir()
        return {"message": "deleted the topic successfully"}
    else:
        raise HTTPException(status_code=404, detail="Topic does not exist")
