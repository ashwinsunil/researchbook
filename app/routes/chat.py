from fastapi import APIRouter, HTTPException
from app.core.LLM import google_client
from app.schemas.chat import ChatSchema
from app.services.multi_query import generate_multiple_queries, get_unique_queries, reciprocal_rank_fusion
from app.services.helpers import get_prompt_template

import logging

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/{topic}")
def chat(messages: ChatSchema, topic: str):
    try:
        message_dict = messages.model_dump()
        history = message_dict["history"]
        user_query = message_dict["message"]

        queries = generate_multiple_queries(query=user_query)

        # multi query without re-ranking
        # multi_query_response = get_unique_queries(
        #     query_list=queries, topic=topic)

        # multi query and re-ranking using rrf (RAG Fusion)
        rrf_response = reciprocal_rank_fusion(topic=topic, query_list=queries)
        # logger.info(f"Retrieved contex:{multi_query_response}")
        retriever_prompt = get_prompt_template(
            template_name="retriever", context=rrf_response, user_query=user_query)

        chat = google_client.chats.create(
            model="gemini-2.5-flash-lite", history=history)
        response = chat.send_message(retriever_prompt)
    except Exception as e:
        logger.info(e)
        return HTTPException(status_code=500, detail="Internal Server error")
    logger.info(response.text)
    return {"response": response.text}
