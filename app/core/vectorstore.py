from qdrant_client import QdrantClient
from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from app.core.config import storage_path
from dotenv import load_dotenv
from fastembed import SparseTextEmbedding

load_dotenv()

q_client = QdrantClient(path=storage_path)
embeddings = HuggingFaceBgeEmbeddings(model_name="BAAI/bge-small-en-v1.5")
sparse_embedding = SparseTextEmbedding(model_name="Qdrant/bm25")
