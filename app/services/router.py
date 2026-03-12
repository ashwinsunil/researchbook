from app.schemas.router_response import RouterResponse
from app.core.LLM import google_client
from app.services.helpers import get_prompt_template
import logging

logger = logging.getLogger(__name__)


def query_translation_router(topic: str, query: str) -> RouterResponse:
    """This function is responsible for routing to the appropriate query translation approach based on the user query. The response will be which type of the query translation it should use."""
    try:
        prompt = get_prompt_template(
            template_name="router", topic=topic, user_query=query)
        response = google_client.models.generate_content(
            model="gemini-3.1-flash-lite-preview",
            config={
                "response_json_schema": RouterResponse.model_json_schema(),
                "response_mime_type": "application/json"
            },
            contents=prompt)
        route = RouterResponse.model_validate_json(response.text)
        return RouterResponse.model_dump(route)
    except Exception as e:
        logger.exception(e)
        return e
