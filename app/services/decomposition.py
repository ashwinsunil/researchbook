from app.core.LLM import google_client
from app.services.ingestion import query_vector
from app.services.helpers import get_prompt_template
import logging

logger = logging.getLogger(__name__)


def query_decomposition(topic: str, query: str):
    try:
        decomposition_query_generation_prompt = get_prompt_template(
            template_name="decomposition_query_generation", user_query=query)
        decomposed_query_response = google_client.models.generate_content(
            model="gemini-3.1-flash-lite-preview", contents=decomposition_query_generation_prompt)
        decomposed_queries = decomposed_query_response.text.split("\n")
        response = execute_decomposition(
            decomposed_queries=decomposed_queries, topic=topic)

        return response
    except Exception as e:
        logger.exception(e)
        return e


def execute_decomposition(decomposed_queries: list[str], topic: str):
    try:
        previous_qa_pairs = None
        for query in decomposed_queries:
            context = query_vector(topic=topic, query=query)
            decomposition_execution_prompt = get_prompt_template(
                template_name="decomposition_execution", previous_qa_pairs=previous_qa_pairs, current_query=query, context=context)
            response = google_client.models.generate_content(
                model="gemini-3.1-flash-lite-preview", contents=decomposition_execution_prompt)
            answer = response.text
            if not previous_qa_pairs:
                previous_qa_pairs = list()
            previous_qa_pairs.append(format_qa(question=query, answer=answer))
        return answer
    except Exception as e:
        logger.exception(e)
        return e


def format_qa(question: str, answer: str):
    return f"""---- Question:---- 
{question}
--------
---- Answer: ----
{answer}
"""
