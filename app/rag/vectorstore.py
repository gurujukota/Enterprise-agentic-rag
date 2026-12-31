import time
from pinecone import Pinecone,ServerlessSpec
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from app.core.config import get_settings
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

settings=get_settings()

_embeddings=None
_vectorstore=None
EMBEDDING_DIMENSIONS = {
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
    "text-embedding-ada-002": 1536,
    "all-minilm-l6-v2": 384,
    "gemini-embedding-001":3072,
}

def get_embedding_dimension(model_name:str |None =None) ->int:

    name=(model_name or settings.GEMINI_EMBEDDING_MODEL or "").strip().lower()

    if not name:
        raise ValueError("Embedding model is not configured")
    if name in EMBEDDING_DIMENSIONS:
        return EMBEDDING_DIMENSIONS[name]

    raise ValueError(f"unsupported embedding model {name}")


def get_embedding():
    global _embeddings
    if _embeddings is None:
        if not settings.GEMINI_API_KEY.get_secret_value():
            raise RuntimeError("open Ai key is missing")

    _embeddings = GoogleGenerativeAIEmbeddings(
        model=settings.GEMINI_EMBEDDING_MODEL, api_key=settings.GEMINI_API_KEY
    )
    return _embeddings

def ensure_index():
    if not settings.PINECONE_API_KEY:
        raise RuntimeError("Open Pinecone api key is missing")

    desired_dimension=get_embedding_dimension()

    pc=Pinecone(api_key=settings.PINECONE_API_KEY)
    names=[x["name"] for x in pc.list_indexes()]

    if settings.pinecone_index_name in names:
        index_info=pc.describe_index(settings.pinecone_index_name)
        current_dimension=getattr(index_info,"dimension",None)
        if current_dimension is None and isinstance(index_info,dict):
            current_dimension=index_info.get("dimension")

        if current_dimension is not None and current_dimension!=desired_dimension:
            pc.delete_index(name=settings.pinecone_index_name)
            while settings.pinecone_index_name in [x["name"] for x in pc.list_indexes()]:
                time.sleep(1)


    if settings.pinecone_index_name not in names:
        pc.create_index(name=settings.pinecone_index_name,
                        dimension=desired_dimension,
                        metric="cosine",
                        spec=ServerlessSpec(cloud="aws",region="us-east-1"))

        while True:
            index_info=pc.describe_index(name=settings.pinecone_index_name)
            status=index_info.status
            if status is not None and status.ready:
                break
            time.sleep(1)

    return pc.Index(settings.pinecone_index_name)

def get_vectorstore():
    global _vectorstore
    if _vectorstore is None:
        index=ensure_index()
        _vectorstore=PineconeVectorStore(
        index=index,
        embedding=get_embedding(),
        namespace=settings.pinecone_namespace,
        pinecone_api_key=settings.PINECONE_API_KEY)

    return _vectorstore

def get_retriever():
    return get_vectorstore().as_retriever(
        search_kwargs={"k":settings.top_k}
    )

def add_documents(chunks):
    store=get_vectorstore()
    return store.add_documents(chunks)
