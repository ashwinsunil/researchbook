from fastapi import APIRouter
from app.core.LLM import google_client
from app.schemas.chat import ChatSchema
from app.services.ingestion import query_vector
import logging

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/{topic}")
def chat(messages: ChatSchema, topic: str):
    try:
        message_dict = messages.model_dump()
        history = message_dict["history"]
        user_query = message_dict["message"]
        context = query_vector(topic, user_query)
        logger.info(context)
        logger.info(message_dict)

        prompt = f"""You are a research Paper study companion expert in returning detailed easy to understand explanations of queries based on a topic according to the contex retreived from the knowledge base. 
        Answer the user query solely based on the context:
        <context>
        {context}
        </context>

        <user_query>
        {user_query}
        </user_query>
        
        """
        chat = google_client.chats.create(
            model="gemini-3.1-flash-lite-preview", history=history)
        response = chat.send_message(prompt)
    except Exception as e:
        logger.info(e)
        return {"error": e}
    logger.info(response.text)
    return {"response": response.text}
