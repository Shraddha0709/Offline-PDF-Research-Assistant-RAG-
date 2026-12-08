_SPLITTER = None


def split_text(text):
    """Cut text into overlapping chunks (about 1000 characters)."""
    global _SPLITTER
    if _SPLITTER is None:
        from langchain_text_splitters import RecursiveCharacterTextSplitter
        _SPLITTER = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    return _SPLITTER.split_text(text)
