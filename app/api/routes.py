import logging
import secrets
from uuid import uuid4

from pathlib import Path
from fastapi import APIRouter,UploadFile,File,HTTPException,Header
from pydantic import BaseModel,Field
from app.core.config import get_settings
from app.rag.workflow import ask
from app.rag.vectorstore import add_documents
from app.services.ingestion import load_file,chunk_documents,SUPPORTED
from app.services.audit import write_audit

router=APIRouter(prefix="/api")
settings=get_settings()
logger=logging.getLogger(__name__)

MAX_UPLOAD_SIZE=10*1024*1024 #10mb

class Chatrequest(BaseModel):
    question:str=Field(max_length=3000,min_length=2)

@router.get("/health")
def health():
    return{
        "status":"ok",
        "service":settings.app_name
    }

@router.post("/chat")
def chat(payload:Chatrequest):
    try:
        result=ask(question=payload.question)

        return{
            "answer":result["answer"],
            "source_used":result["source_used"],
            "trace":result.get("trace",[]),
            "citations":result.get("citations",[]),
            "rewritten_query":result.get("current_query",payload.question)

        }
    except Exception as ex:
        logger.exception("failed to get answer")

        raise HTTPException(
            status_code=500,
            detail="an internal server occured during processing your requst"
        ) from ex

@router.post("/ingest")
async def ingest(
    file:UploadFile=File(...),
    x_admin_key:str=Header(default="")
):
    # validate api key
    expected_key=settings.admin_api_key

    if not secrets.compare_digest(x_admin_key,expected_key):
        raise HTTPException(
            status_code=401,
            detail="Invalid admin key"
        )

    original_name = (file.filename or "").replace("\\", "/")
    original_name = Path(original_name).name

    suffix=Path(original_name).suffix.lower()

    if suffix not in SUPPORTED:
        raise HTTPException(
            status_code=400,
            detail=f"supported file types{','.join(sorted(SUPPORTED))}"
        )
    upload_dir=Path(settings.upload_dir)
    upload_dir.mkdir(parents=True,exist_ok=True)
    dest=upload_dir/original_name
    dest.write_bytes(await file.read())
    docs=load_file(dest)
    chunks=chunk_documents(docs)
    ids=add_documents(chunks)
    return {"message":"Document indexed","file":dest.name,"chunks":len(chunks),"ids created":len(ids)}
