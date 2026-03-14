
from langchain_community.document_loaders import PyMuPDFLoader
from qdrant_client.http.models import Distance, PointStruct, Filter, FieldCondition, MatchValue, models
from langchain_text_splitters import RecursiveCharacterTextSplitter
import uuid
import logging

from app.core.vectorstore import q_client, embeddings, sparse_embedding
from app.core.config import storage_path

logger = logging.getLogger(__name__)


def ingest_pdf(topic: str, file_name: str):
    try:
        # Create Collection
        if not q_client.collection_exists(topic):
            q_client.create_collection(
                collection_name=topic,
                vectors_config={"dense": models.VectorParams(
                    size=384, distance=Distance.COSINE)},
                sparse_vectors_config={"sparse": models.SparseVectorParams(
                    index=models.SparseIndexParams(on_disk=False))}
            )

        # Load and chunk documents
        document_loader = PyMuPDFLoader(
            f"{storage_path}/{topic}/data/{file_name}")
        documents = document_loader.load()
        text_splitter = RecursiveCharacterTextSplitter(
            ["\n\n", "\n", " ", ""], chunk_size=1000, chunk_overlap=200)
        chunks = text_splitter.split_documents(documents)

        # Generate sparse and dense Embeddings for the chunks
        texts = [chunk.page_content for chunk in chunks]
        dense_vectors = embeddings.embed_documents(texts)
        sparse_vectors = list(sparse_embedding.embed(texts))

        # Add the vectors to the collection
        points = []
        for i in range(len(texts)):
            payload = chunks[i].metadata.copy()
            payload["text"] = chunks[i].page_content
            payload["topic"] = topic
            payload["source"] = file_name
            payload["page"] = chunks[i].metadata.get("page")
            points.append(
                PointStruct(
                    id=str(uuid.uuid4()),
                    vector={
                        "dense": dense_vectors[i],
                        "sparse": models.SparseVector(
                            indices=sparse_vectors[i].indices,
                            values=sparse_vectors[i].values)
                    },
                    payload=payload
                )
            )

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
        raise


def query_vector(topic: str, query: str) -> list[str]:
    try:
        # Embedding the query into sparse and dense embeddings
        embedded_dense_query = embeddings.embed_query(query)
        sparse_embed = list(sparse_embedding.embed(query))[0]
        embedded_sparse_query = sparse_embed
        # Query the collection with the embeddings
        query_response = q_client.query_points(
            collection_name=topic,
            prefetch=[
                models.Prefetch(
                    query=embedded_dense_query,
                    limit=20,
                    using="dense"
                ),
                models.Prefetch(
                    query=models.SparseVector(
                        indices=embedded_sparse_query.indices, values=embedded_sparse_query.values),
                    limit=20,
                    using="sparse"
                )
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=10
        )
        query_response_texts = [point.payload["text"]
                                for point in query_response.points]
        return query_response_texts
    except Exception as e:
        logger.exception(e)
        raise
