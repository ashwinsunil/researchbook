
from langchain_community.document_loaders import PyMuPDFLoader
from qdrant_client.http.models import VectorParams, Distance, PointStruct, Filter, FieldCondition, MatchValue
from langchain_text_splitters import RecursiveCharacterTextSplitter
import uuid
import logging

from app.core.vectorstore import q_client, embeddings
from app.core.config import storage_path

logger = logging.getLogger(__name__)


def ingest_pdf(topic: str, file_name: str):
    try:
        if not q_client.collection_exists(topic):
            q_client.create_collection(
                collection_name=topic, vectors_config=VectorParams(size=384, distance=Distance.COSINE))
        document_loader = PyMuPDFLoader(
            f"{storage_path}/{topic}/data/{file_name}")
        documents = document_loader.load()
        text_splitter = RecursiveCharacterTextSplitter(
            ["\n\n", "\n", " ", ""], chunk_size=1000, chunk_overlap=200)
        chunks = text_splitter.split_documents(documents)
        texts = [chunk.page_content for chunk in chunks]
        vectors = embeddings.embed_documents(texts)
        points = []
        for i, vector in enumerate(vectors):
            payload = chunks[i].metadata.copy()
            payload["text"] = chunks[i].page_content
            payload["topic"] = topic
            payload["source"] = file_name
            points.append(PointStruct(id=str(uuid.uuid4()),
                          vector=vector, payload=payload))

        q_client.upsert(collection_name=topic,
                        points=points)
        logger.info(q_client.count(topic))
    except Exception as e:
        logger.error(e)


def delete_vectors(topic: str, file_name: str):
    try:
        q_client.delete(
            collection_name=topic,
            points_selector=Filter(
                must=[
                    FieldCondition(
                        key="source", match=MatchValue(value=file_name))
                ]
            ))
        logger.info(q_client.count(topic))
    except Exception as e:
        logger.error(e)


def query_vector(topic: str, query: str) -> list[str]:
    try:
        embedded_query = embeddings.embed_query(query)
        query_response = q_client.query_points(
            collection_name=topic, query=embedded_query)
        query_response_texts = [point.payload["text"]
                                for point in query_response.points]
        return query_response_texts
    except Exception as e:
        logger.error(e)
