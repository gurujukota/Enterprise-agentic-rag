from pathlib import Path
from app.core.config import get_settings
from app.services.ingestion import load_file,chunk_documents
from app.rag.vectorstore import add_documents
settings=get_settings()

folder=Path(settings.sample_kb_dir)
if not folder.exists():
    raise FileNotFoundError(f"knowledge base not found:{folder}")
files=[file for file in folder.iterdir() if file.is_file()]

if not files:
    raise ValueError(f"no files inside {folder}")

all_docs=[]
for path in files:
    all_docs.extend(load_file(path))

chunks=chunk_documents(all_docs)
ids=add_documents(chunks)
