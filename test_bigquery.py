from google.cloud import bigquery

client = bigquery.Client(project="enterprise-agentic-rag-2027")

dataset_id = "enterprise-agentic-rag-2027.agentic_rag"

dataset = client.get_dataset(dataset_id)

print("BigQuery connection successful!")
print("Dataset:", dataset.dataset_id)
print("Location:", dataset.location)
