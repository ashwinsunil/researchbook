from fastapi import APIRouter, HTTPException
from app.core.LLM import google_client
from app.schemas.chat import ChatSchema
from app.services.multi_query import generate_multiple_queries, get_unique_queries, reciprocal_rank_fusion
from app.services.helpers import get_prompt_template
from app.services.router import query_translation_router
from app.services.decomposition import query_decomposition
from app.services.step_back import generate_step_back_context
import logging

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/{topic}")
async def chat(messages: ChatSchema, topic: str):
    try:
        history = messages.history
        user_query = messages.message

        final_answer = None
        context_response = None

        router_response = query_translation_router(
            topic=topic, query=user_query)
        route = router_response["route"]
        logger.info(f"Query translation route selected:{route}")
        route = route.lower()

        match(route):
            case "ragfusion":
                queries = generate_multiple_queries(query=user_query)
                context_response = reciprocal_rank_fusion(
                    topic=topic, query_list=queries)
            case "multi-query":
                queries = generate_multiple_queries(query=user_query)
                context_response = get_unique_queries(
                    query_list=queries, topic=topic)
            case "decomposition":
                final_answer = query_decomposition(
                    topic=topic, query=user_query)
            case "step-back":
                context_response = generate_step_back_context(
                    topic=topic, user_query=user_query)
            case _:
                final_answer = "Could not find relevant context for the query"

        if final_answer is not None:
            return {"response": final_answer}
        generator_prompt = get_prompt_template(
            template_name="generator", context=context_response, user_query=user_query, route=route)

        chat = google_client.chats.create(
            model="gemini-3.1-flash-lite-preview", history=history)
        response = chat.send_message(generator_prompt)
    except Exception as e:
        logger.exception(e)
        raise HTTPException(status_code=500, detail="Internal Server error")
    logger.info(response.text)
    return {"response": response.text}
