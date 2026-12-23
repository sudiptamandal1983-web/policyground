"""Azure AI Search adapter: index schema, upload and hybrid query with version/access filters.

Not exercised in CI (needs a live service). Run `python -m policyground.index.azure_search`
after setting AZURE_SEARCH_ENDPOINT and Azure OpenAI variables to create and fill the index.
"""

from __future__ import annotations

from datetime import date

from policyground.config import Settings
from policyground.models import Chunk


def _client(settings: Settings, index: bool = True):
    from azure.identity import DefaultAzureCredential
    from azure.search.documents import SearchClient
    from azure.search.documents.indexes import SearchIndexClient

    cred = DefaultAzureCredential()
    if index:
        return SearchClient(settings.azure_search_endpoint, settings.azure_search_index, cred)
    return SearchIndexClient(settings.azure_search_endpoint, cred)


def create_index(settings: Settings, dim: int = 1536) -> None:
    from azure.search.documents.indexes.models import (
        HnswAlgorithmConfiguration,
        SearchableField,
        SearchField,
        SearchFieldDataType,
        SearchIndex,
        SemanticConfiguration,
        SemanticField,
        SemanticPrioritizedFields,
        SemanticSearch,
        SimpleField,
        VectorSearch,
        VectorSearchProfile,
    )

    fields = [
        SimpleField(name="id", type=SearchFieldDataType.String, key=True),
        SimpleField(name="chunk_id", type=SearchFieldDataType.String, filterable=True),
        SearchableField(name="text", type=SearchFieldDataType.String),
        SearchableField(name="section", type=SearchFieldDataType.String),
        SimpleField(name="doc_id", type=SearchFieldDataType.String, filterable=True),
        SimpleField(name="family_id", type=SearchFieldDataType.String, filterable=True),
        SimpleField(name="version", type=SearchFieldDataType.String, filterable=True),
        SimpleField(name="effective_from", type=SearchFieldDataType.DateTimeOffset, filterable=True),
        SimpleField(name="effective_to", type=SearchFieldDataType.DateTimeOffset, filterable=True),
        SimpleField(name="authority", type=SearchFieldDataType.Int32, filterable=True),
        SimpleField(name="access_level", type=SearchFieldDataType.String, filterable=True),
        SimpleField(name="language", type=SearchFieldDataType.String, filterable=True),
        SearchField(name="vector", type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
                    searchable=True, vector_search_dimensions=dim,
                    vector_search_profile_name="hnsw"),
    ]
    index = SearchIndex(
        name=settings.azure_search_index, fields=fields,
        vector_search=VectorSearch(algorithms=[HnswAlgorithmConfiguration(name="hnsw-algo")],
                                   profiles=[VectorSearchProfile(name="hnsw",
                                                                 algorithm_configuration_name="hnsw-algo")]),
        semantic_search=SemanticSearch(configurations=[SemanticConfiguration(
            name="default", prioritized_fields=SemanticPrioritizedFields(
                title_field=SemanticField(field_name="section"),
                content_fields=[SemanticField(field_name="text")]))]),
    )
    _client(settings, index=False).create_or_update_index(index)


def upload(settings: Settings, chunks: list[Chunk], vectors) -> None:
    def iso(d: date | None):
        return f"{d.isoformat()}T00:00:00Z" if d else None

    docs = [{
        "id": c.chunk_id.replace("#", "__").replace("@", "_at_").replace("~", "_"),
        "chunk_id": c.chunk_id, "text": c.text, "section": c.section,
        "doc_id": c.meta.doc_id, "family_id": c.meta.family_id, "version": c.meta.version,
        "effective_from": iso(c.meta.effective_from), "effective_to": iso(c.meta.effective_to),
        "authority": int(c.meta.authority), "access_level": c.meta.access_level,
        "language": c.meta.language, "vector": v.tolist(),
    } for c, v in zip(chunks, vectors, strict=True)]
    client = _client(settings)
    for i in range(0, len(docs), 500):
        client.upload_documents(docs[i : i + 500])


def odata_filter(as_of: date, allowed_access: list[str]) -> str:
    """Version and access filter applied before ranking."""
    d = f"{as_of.isoformat()}T00:00:00Z"
    access = " or ".join(f"access_level eq '{a}'" for a in allowed_access)
    return (f"effective_from le {d} and (effective_to eq null or effective_to ge {d}) "
            f"and ({access})")


def hybrid_search(settings: Settings, query: str, query_vector, as_of: date,
                  allowed_access: list[str], k: int = 8) -> list[dict]:
    from azure.search.documents.models import VectorizedQuery

    results = _client(settings).search(
        search_text=query,
        vector_queries=[VectorizedQuery(vector=list(query_vector), k_nearest_neighbors=50,
                                        fields="vector")],
        filter=odata_filter(as_of, allowed_access),
        query_type="semantic", semantic_configuration_name="default",
        top=k,
    )
    return [dict(r) for r in results]


if __name__ == "__main__":
    from policyground.embeddings import AzureEmbedder
    from policyground.ingest.chunking import chunk_corpus
    from policyground.ingest.parse import load_corpus

    s = Settings.from_env()
    chunks = chunk_corpus(load_corpus(s.corpus_dir))
    create_index(s)
    upload(s, chunks, AzureEmbedder(s).embed([c.text for c in chunks]))
    print(f"indexed {len(chunks)} chunks into {s.azure_search_index}")
