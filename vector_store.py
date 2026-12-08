"""ONE shared ChromaDB collection for all chats.
Every file is embedded only once (chunks are tagged with the file's hash), and each
chat just filters by the hashes of its own files. This is what keeps chroma_db small."""
from langchain_chroma import Chroma

COLLECTION = "sumago_docs_nomic_v1"   # new name: different embedding model


def get_store(embeddings):
    return Chroma(
        collection_name=COLLECTION,
        embedding_function=embeddings,
        persist_directory="chroma_db",
    )


def has_file(store, file_hash):
    res = store._collection.get(where={"file_hash": file_hash}, limit=1)
    return bool(res["ids"])


def add_file(store, file_hash, chunks, metadatas, batch=64):
    ids = [f"{file_hash}_{i:05d}" for i in range(len(chunks))]
    for start in range(0, len(chunks), batch):
        store.add_texts(
            texts=chunks[start:start + batch],
            metadatas=metadatas[start:start + batch],
            ids=ids[start:start + batch],
        )


def delete_file(store, file_hash):
    store._collection.delete(where={"file_hash": file_hash})


def _filter(hashes):
    hashes = list(hashes)
    if len(hashes) == 1:
        return {"file_hash": hashes[0]}
    return {"file_hash": {"$in": hashes}}


def search(store, query, hashes, k=6):
    if not hashes:
        return []
    return store.similarity_search(query, k=k, filter=_filter(hashes))


def get_file_chunks(store, file_hash):
    """All chunks of one file in reading order: [(text, metadata), ...]."""
    res = store._collection.get(where={"file_hash": file_hash},
                                include=["documents", "metadatas"])
    items = sorted(zip(res["ids"], res["documents"], res["metadatas"]), key=lambda x: x[0])
    return [(doc, meta) for _id, doc, meta in items]
