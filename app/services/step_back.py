from app.services.ingestion import query_vector
from app.core.LLM import google_client
from app.services.helpers import get_prompt_template
import logging

logger = logging.getLogger(__name__)


def generate_step_back_context(topic: str, user_query: str) -> list[str]:
    try:
        step_back_prompt = get_prompt_template(
            template_name="step_back", user_query=user_query)
        step_back_response = google_client.models.generate_content(
            model="gemini-3.1-flash-lite-preview", contents=step_back_prompt)
        step_back_query = step_back_response.text
        context = query_vector(topic=topic, query=step_back_query)
        return context
    except Exception as e:
        logger.exception(e)
        return e
