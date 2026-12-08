"""Everything that talks to Ollama (the local LLM)."""

NOT_FOUND = "I couldn't find relevant information in the uploaded documents."
NUM_CTX = 8192            # Ollama's default window is small; this avoids silent cut-off


# =========================================================
# OLLAMA HEALTH CHECK
# =========================================================

def ollama_status():
    """Returns (ok, [model names], error_text)."""
    try:
        import ollama
        data = ollama.Client().list()
        raw = data["models"] if isinstance(data, dict) else data.models
        names = []
        for m in raw:
            name = m.get("model") or m.get("name") if isinstance(m, dict) else (
                getattr(m, "model", None) or getattr(m, "name", None))
            if name:
                names.append(name)
        if not names:
            return False, [], "Ollama is running but has no models. Run:  ollama pull llama3"
        return True, sorted(names), ""
    except Exception as e:
        return False, [], f"Cannot reach Ollama ({e}). Start the Ollama app and try again."


def get_llm(model="llama3", temperature=0.0):
    from langchain_ollama import OllamaLLM
    return OllamaLLM(model=model, temperature=temperature, num_ctx=NUM_CTX)


def _stream(llm, prompt):
    for piece in llm.stream(prompt):
        yield piece


def _custom_block(custom_instructions):
    custom_instructions = (custom_instructions or "").strip()
    if not custom_instructions:
        return ""
    return (
        "\nSTANDING INSTRUCTIONS FROM THE USER (follow them for language, length and style; "
        "they never allow you to use facts outside the document):\n"
        f"{custom_instructions}\n"
    )


# =========================================================
# QUESTION ANSWERING (with follow-up memory)
# =========================================================

def _history_text(history, limit=6, max_chars=600):
    lines = []
    for m in history[-limit:]:
        content = (m.get("content") or "").strip()
        if not content:
            continue
        who = "User" if m["role"] == "user" else "Assistant"
        lines.append(f"{who}: {content[:max_chars]}")
    return "\n".join(lines)


def stream_answer(question, context, history, model, custom_instructions="", temperature=0.0):
    prompt = f"""You are Sumi, the offline document assistant of Sumago AI.

STRICT RULES:
1. Answer ONLY from the DOCUMENT CONTEXT below. Do not use outside knowledge and do not invent facts.
2. If the answer is not in the context, say exactly: "{NOT_FOUND}"
3. Put the citation number of the source, like [1] or [2], inside the sentence that uses it.
   Use only the numbers that appear in the context. Never write a Sources/References list.
4. Never write file names or page numbers yourself.
5. The earlier conversation is only there to understand follow-up questions like "explain more".
6. Answer in the same language as the user's question, unless the standing instructions say otherwise.
7. Be clear, direct and easy to understand. Do not repeat the question.
{_custom_block(custom_instructions)}
EARLIER CONVERSATION:
{_history_text(history) or "(none)"}

DOCUMENT CONTEXT:
{context}

USER QUESTION:
{question}

ANSWER:
"""
    yield from _stream(get_llm(model, temperature), prompt)


# =========================================================
# SUMMARY / QUIZ / FLASHCARDS (work on a whole file)
# =========================================================

def sample_evenly(items, limit):
    """Pick up to `limit` items spread over the whole list (keeps order)."""
    if len(items) <= limit:
        return list(items)
    step = len(items) / limit
    return [items[int(i * step)] for i in range(limit)]


def stream_summary(file_name, chunks, model, custom_instructions="", temperature=0.0, on_progress=None):
    """chunks: list of text strings of ONE file in reading order."""
    llm = get_llm(model, temperature)
    chunks = sample_evenly(chunks, 30)
    groups, current, size = [], [], 0
    for c in chunks:
        if current and size + len(c) > 7000:
            groups.append(current)
            current, size = [], 0
        current.append(c)
        size += len(c)
    if current:
        groups.append(current)

    if len(groups) == 1:
        material = "\n\n".join(groups[0])
    else:                                     # map step: short notes per section
        notes = []
        for i, g in enumerate(groups, start=1):
            if on_progress:
                on_progress(f"Reading part {i} of {len(groups)}...")
            piece = llm.invoke(
                "Write 5-8 short bullet points with the key facts of this part of the document. "
                "Use only the text.\n\nTEXT:\n" + "\n\n".join(g) + "\n\nBULLET POINTS:")
            notes.append(piece.strip())
        material = "\n\n".join(notes)

    prompt = f"""You are Sumi, the offline document assistant of Sumago AI.
Summarize the document "{file_name}" using ONLY the material below.

Format:
- One sentence saying what the document is about.
- "Key points": 5-8 bullet points.
- "In short": 2 sentences.
{_custom_block(custom_instructions)}
MATERIAL:
{material}

SUMMARY:
"""
    yield from _stream(llm, prompt)


def stream_quiz(file_name, chunks, model, count=5, custom_instructions="", temperature=0.3):
    material = "\n\n".join(sample_evenly(chunks, 10))
    prompt = f"""You are Sumi, a study helper. Make a practice quiz from the document "{file_name}".
Use ONLY the material below.

Write exactly {count} multiple-choice questions. For each question:
**Q1. question text**
A) ...
B) ...
C) ...
D) ...

(no answers inside the questions). After all questions write a heading "Answer Key"
and list: "Q1: B - one-line reason".
{_custom_block(custom_instructions)}
MATERIAL:
{material}

QUIZ:
"""
    yield from _stream(get_llm(model, temperature), prompt)


def stream_flashcards(file_name, chunks, model, count=8, custom_instructions="", temperature=0.3):
    material = "\n\n".join(sample_evenly(chunks, 10))
    prompt = f"""You are Sumi, a study helper. Make {count} revision flashcards from the document "{file_name}".
Use ONLY the material below. Short and exam-friendly.

Use exactly this format for every card:
**Card 1**
**Q:** question
**A:** answer
{_custom_block(custom_instructions)}
MATERIAL:
{material}

FLASHCARDS:
"""
    yield from _stream(get_llm(model, temperature), prompt)
