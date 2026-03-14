from app.core.LLM import google_client
from app.services.ingestion import query_vector
from app.services.helpers import get_prompt_template
import logging

logger = logging.getLogger(__name__)


def generate_multiple_queries(query: str) -> list[str]:
    try:
        multi_query_prompt = get_prompt_template(
            template_name="multi_query", user_query=query)
        queries = google_client.models.generate_content(
            model="gemini-3.1-flash-lite-preview", contents=multi_query_prompt)
        query_list = queries.text.split("\n")
        return query_list
    except Exception as e:
        logger.exception(e)
        raise


def get_unique_queries(query_list: list[list[str]], topic: str) -> list[str]:
    try:
        context_list = [query_vector(topic=topic, query=query)
                        for query in query_list]
        context_list = [
            item for sublist in context_list for item in sublist]
        unique_context = list(dict.fromkeys(context_list))
        return unique_context
    except Exception as e:
        logger.exception(e)
        raise


def reciprocal_rank_fusion(topic: str, query_list: list[str], k=60) -> list[str]:
    try:
        context_list = [query_vector(topic=topic, query=query)
                        for query in query_list]
        fused_score = {}
        for docs in context_list:
            for rank, doc in enumerate(docs):
                if doc not in fused_score:
                    fused_score[doc] = 0
                fused_score[doc] += 1/(rank + k)
        reranked_list = [(doc, score)
                         for doc, score in sorted(fused_score.items(), key=lambda x: x[1], reverse=True)]
        return reranked_list
    except Exception as e:
        logger.exception(e)
        raise
