"""Find out which uploaded file(s) a question is about.

"Summarize resume.pdf"            -> only resume.pdf
"compare notes1 and notes2"       -> both files
"what is DAA?"                    -> no file named -> search all files of the chat
"""
import os
import re


def _norm(text):
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def detect_files(question, documents):
    """documents: {hash: {"name": ...}}. Returns a list of matching hashes
    (empty list = the question names no file)."""
    q = _norm(question)
    if not q:
        return []
    q_padded = f" {q} "
    q_words = set(q.split())
    matched = []

    for file_hash, doc in documents.items():
        stem = _norm(os.path.splitext(doc["name"])[0])
        if not stem:
            continue
        # 1) the whole file name appears in the question
        if f" {stem} " in q_padded:
            matched.append(file_hash)
            continue
        # 2) every meaningful word of a multi-word file name appears
        words = [w for w in stem.split() if len(w) >= 3]
        if len(words) >= 2 and all(w in q_words for w in words):
            matched.append(file_hash)
            continue
        # 3) the file name is one long word, and the question has it
        if len(words) == 1 and len(words[0]) >= 5 and words[0] in q_words:
            matched.append(file_hash)

    # "first file" / "last file" / "latest document"
    if not matched and documents:
        hashes = list(documents.keys())
        if re.search(r"\b(last|latest|recent|newest)\s+(file|document|pdf|doc|ppt|sheet)", q):
            matched = [hashes[-1]]
        elif re.search(r"\b(first)\s+(file|document|pdf|doc|ppt|sheet)", q):
            matched = [hashes[0]]
    return matched
