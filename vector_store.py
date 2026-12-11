"""Crash-proof vector store for Sumago AI (SQLite + numpy, no ChromaDB).
Every file is embedded only once (chunks are tagged with the file's hash), and each
chat just searches the hashes of its own files."""
import json
import os
import sqlite3
import threading

import numpy as np
from langchain_core.documents import Document

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vectors.db")
_LOCK = threading.RLock()
_CACHE = {}          # file_hash -> (texts, metas, normalized matrix)


class Store:
    def __init__(self, embeddings):
        self.emb = embeddings


def _conn():
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.execute("""CREATE TABLE IF NOT EXISTS chunks (
        id TEXT PRIMARY KEY, file_hash TEXT NOT NULL, idx INTEGER NOT NULL,
        text TEXT NOT NULL, meta TEXT NOT NULL, vec BLOB NOT NULL)""")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_file ON chunks(file_hash, idx)")
    return conn


def get_store(embeddings):
    return Store(embeddings)


def has_file(store, file_hash):
    with _LOCK:
        conn = _conn()
        try:
            row = conn.execute("SELECT 1 FROM chunks WHERE file_hash = ? LIMIT 1",
                               (file_hash,)).fetchone()
        finally:
            conn.close()
    return row is not None


def _normalize(m):
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return m / norms


def add_file(store, file_hash, chunks, metadatas, batch=32):
    vectors = []                                   # slow part: done BEFORE touching the DB
    for start in range(0, len(chunks), batch):
        vectors.extend(store.emb.embed_documents(chunks[start:start + batch]))
    mat = _normalize(np.asarray(vectors, dtype=np.float32))
    rows = [(f"{file_hash}_{i:05d}", file_hash, i, chunks[i],
             json.dumps(metadatas[i]), mat[i].tobytes()) for i in range(len(chunks))]
    with _LOCK:
        conn = _conn()
        try:
            with conn:                             # all rows or none
                conn.execute("DELETE FROM chunks WHERE file_hash = ?", (file_hash,))
                conn.executemany(
                    "INSERT INTO chunks (id, file_hash, idx, text, meta, vec) "
                    "VALUES (?, ?, ?, ?, ?, ?)", rows)
        finally:
            conn.close()
        _CACHE.pop(file_hash, None)


def delete_file(store, file_hash):
    with _LOCK:
        conn = _conn()
        try:
            with conn:
                conn.execute("DELETE FROM chunks WHERE file_hash = ?", (file_hash,))
        finally:
            conn.close()
        _CACHE.pop(file_hash, None)


def _load(file_hash):
    with _LOCK:
        hit = _CACHE.get(file_hash)
        if hit is not None:
            return hit
        conn = _conn()
        try:
            rows = conn.execute(
                "SELECT text, meta, vec FROM chunks WHERE file_hash = ? ORDER BY idx",
                (file_hash,)).fetchall()
        finally:
            conn.close()
        texts = [r[0] for r in rows]
        metas = [json.loads(r[1]) for r in rows]
        mat = (np.vstack([np.frombuffer(r[2], dtype=np.float32) for r in rows])
               if rows else np.zeros((0, 0), dtype=np.float32))
        _CACHE[file_hash] = (texts, metas, mat)
        return _CACHE[file_hash]


def search_by_vector(store, vector, hashes, k=6):
    hashes = list(hashes or [])
    q = np.asarray(vector, dtype=np.float32)
    norm = np.linalg.norm(q)
    if not hashes or norm == 0:
        return []
    q = q / norm
    scored = []
    for h in hashes:
        texts, metas, mat = _load(h)
        if not texts:
            continue
        sims = mat @ q
        for i in np.argsort(-sims)[:k]:
            scored.append((float(sims[i]), texts[i], metas[i]))
    scored.sort(key=lambda x: -x[0])
    return [Document(page_content=t, metadata=m) for _, t, m in scored[:k]]


def search(store, query, hashes, k=6):
    if not hashes:
        return []
    return search_by_vector(store, store.emb.embed_query(query), hashes, k)


def get_file_chunks(store, file_hash):
    """All chunks of one file in reading order: [(text, metadata), ...]."""
    texts, metas, _ = _load(file_hash)
    return list(zip(texts, metas))