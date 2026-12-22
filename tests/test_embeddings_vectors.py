from types import SimpleNamespace

import pytest

from temporal_memory.config import Settings
from temporal_memory.db import connect, init_db
from temporal_memory.embeddings import CloudEmbeddingClient
from temporal_memory.search.vectors import VectorIndex, store_embeddings


class FakeEmbeddings:
    async def create(self, **kwargs):
        return SimpleNamespace(
            data=[SimpleNamespace(embedding=[0.1] * 1024) for _ in kwargs["input"]]
        )


class FakeOpenAI:
    def __init__(self):
        self.embeddings = FakeEmbeddings()


async def test_unconfigured_embedding_client_fails_fast():
    client = CloudEmbeddingClient(
        base_url="", api_key="", model="Qwen/Qwen3-Embedding-8B", dim=1024
    )
    with pytest.raises(RuntimeError, match="not configured"):
        await client.embed(["hello"])


async def test_cloud_embedding_batch():
    client = CloudEmbeddingClient(
        base_url="http://local", api_key="k", model="Qwen/Qwen3-Embedding-8B",
        dim=1024, client=FakeOpenAI(),
    )
    vectors = await client.embed(["a", "b"])
    assert len(vectors) == 2
    assert len(vectors[0]) == 1024


def test_vector_index_orders_by_cosine(tmp_path):
    conn = connect(Settings(_env_file=None, db_path=tmp_path / "m.db"))
    init_db(conn)
    conn.execute("INSERT INTO documents (id, file_name, source_type, sha256, raw_path, imported_at, metadata_json) VALUES ('d1','f.txt','whatsapp','x','f.txt','now','{}')")
    conn.execute("INSERT INTO messages VALUES ('m1','d1','c','A',NULL,'one','',0,0,'{}')")
    conn.execute("INSERT INTO messages VALUES ('m2','d1','c','A',NULL,'two','',1,0,'{}')")
    conn.execute("INSERT INTO messages VALUES ('m3','d1','c','A',NULL,'three','',2,0,'{}')")
    conn.execute("INSERT INTO chunks VALUES ('c1','d1','c','m1','m3',NULL,NULL,'one',1,'now')")
    conn.execute("INSERT INTO chunks VALUES ('c2','d1','c','m2','m2',NULL,NULL,'two',1,'now')")
    store_embeddings(conn, ["c1", "c2"], [[1.0, 0.0], [0.0, 1.0]], "test")
    index = VectorIndex(conn)
    index.refresh()
    hits = index.search([0.9, 0.1], limit=1)
    assert hits[0].message_ids == ("m1", "m2", "m3")


def test_vector_index_only_searches_the_active_model(tmp_path):
    conn = connect(Settings(_env_file=None, db_path=tmp_path / "m.db"))
    init_db(conn)
    conn.execute("INSERT INTO documents (id, file_name, source_type, sha256, raw_path, imported_at, metadata_json) VALUES ('d1','f.txt','whatsapp','x','f.txt','now','{}')")
    conn.execute("INSERT INTO messages VALUES ('m1','d1','c','A',NULL,'one','',0,0,'{}')")
    conn.execute("INSERT INTO messages VALUES ('m2','d1','c','A',NULL,'two','',1,0,'{}')")
    conn.execute("INSERT INTO chunks VALUES ('c1','d1','c','m1','m1',NULL,NULL,'one',1,'now')")
    conn.execute("INSERT INTO chunks VALUES ('c2','d1','c','m2','m2',NULL,NULL,'two',1,'now')")
    store_embeddings(conn, ["c1"], [[1.0, 0.0]], "old-model")
    store_embeddings(conn, ["c2"], [[1.0, 0.0]], "voyage-4-large")

    index = VectorIndex(conn, model="voyage-4-large")
    index.refresh()
    hits = index.search([1.0, 0.0], limit=10)

    assert [hit.id for hit in hits] == ["vec:c2"]


def test_store_rejects_wrong_dimension(tmp_path):
    conn = connect(Settings(_env_file=None, db_path=tmp_path / "m.db"))
    init_db(conn)
    conn.execute("INSERT INTO documents (id, file_name, source_type, sha256, raw_path, imported_at, metadata_json) VALUES ('d1','f.txt','whatsapp','x','f.txt','now','{}')")
    conn.execute("INSERT INTO messages VALUES ('m1','d1','c','A',NULL,'one','',0,0,'{}')")
    conn.execute("INSERT INTO chunks VALUES ('c1','d1','c','m1','m1',NULL,NULL,'one',1,'now')")
    with pytest.raises(ValueError, match="dimension"):
        store_embeddings(conn, ["c1"], [[1.0, 2.0]], "test", dim=3)
