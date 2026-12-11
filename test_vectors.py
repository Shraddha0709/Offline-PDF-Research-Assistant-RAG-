from embeddings import get_embeddings
import vector_store as vs

s = vs.get_store(get_embeddings())
vs.add_file(s, "testhash", ["cloud computing is on-demand compute", "bananas are yellow fruit"],
            [{"page": 1}, {"page": 2}])
print(vs.has_file(s, "testhash"))
print(vs.search(s, "what is cloud", ["testhash"], 1)[0].page_content)
vs.delete_file(s, "testhash")
print(vs.has_file(s, "testhash"))