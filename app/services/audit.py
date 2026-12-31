import logging
import uuid
from datetime import datetime, timezone
from google.cloud import bigquery

from app.core.config import get_settings

settings = get_settings()
logger = logging.getLogger(__name__)
_client = None


def get_big_query_client():

    global _client
    if _client is None:
        _client = bigquery.Client(project=settings.GCP_PROJECT_ID)
    return _client


def get_audit_table_id():

    project = settings.GCP_PROJECT_ID.strip().strip(".")
    dataset = settings.BIGQUERY_DATASET.strip().strip(".")
    table = settings.BIGQUERY_TABLE.strip().strip(".")

    return f"{project}.{dataset}.{table}"


def init_db():

    client = get_big_query_client()
    table_id = get_audit_table_id()

    client.get_table(table_id)

    logger.info("BigQuery audit table verified successfully")


def write_audit(question:str,
                source_used:str,
                trace:list[str],
                latency_ms:float)->None:
    client=get_big_query_client()

    table_id=get_audit_table_id()

    row={
        "id":str(uuid.uuid4()),
        "created_at":datetime.now(timezone.utc).isoformat(),
        "question":question,
        "source_used":source_used,
        "trace":trace,
        "latency_ms":latency_ms
    }

    errors=client.insert_rows_json(
        table_id,[row]
    )

    if errors:
        logger.error("Big query audit insertion failed",errors)
        raise RuntimeError("failed to insert audit ")
    logger.info("Audit records inserted successfully")
