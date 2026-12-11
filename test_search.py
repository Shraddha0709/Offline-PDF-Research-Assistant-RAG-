from embeddings import get_embeddings
import vector_store as vs

e = get_embeddings()
s = vs.get_store(e)
print("chunks in db:", s._collection.count())
h = s._collection.get(limit=1, include=["metadatas"])["metadatas"][0]["file_hash"]
v = e.embed_query("what is this about")
print("embedded ok")
print("new search:", len(vs.search_by_vector(s, v, [h], 4)))
print("old search:", len(vs.search(s, "what is this about", [h], 4)))