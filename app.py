import hashlib
import json
import math
import os
import re
import traceback
import uuid


import streamlit as st
import streamlit.components.v1 as components

import vector_store as vs
from avatar import ensure_avatar
from database import (
    check_login, cleanup_orphan_files, delete_chat, get_file, get_output, get_setting,
    init_database, load_chats, register_user, save_chat, save_file, set_output, set_setting,
)
from embeddings import EMBED_MODEL, get_embeddings
from file_router import detect_files
from pdf_processor import (
    SUPPORTED_TYPES, ExtractionError, extract_pages, pdf_page_count, render_pdf_page,
)
from rag_pipeline import (
    NOT_FOUND, ollama_status, stream_answer, stream_flashcards, stream_quiz, stream_summary,
)
from text_splitter import split_text

# =========================================================
# PAGE CONFIG
# =========================================================

AVATAR = ensure_avatar()

st.set_page_config(page_title="Sumago AI", page_icon=AVATAR, layout="wide")


@st.cache_resource
def _init_db():
    init_database()          # also migrates old chats the first time
    return True


_init_db()

ss = st.session_state

# Streamlit renamed use_container_width -> width="stretch"; support both
import inspect as _inspect
STRETCH = ({"width": "stretch"} if "width" in _inspect.signature(st.button).parameters
           else {"use_container_width": True})
IMG_STRETCH = ({"width": "stretch"} if "width" in _inspect.signature(st.image).parameters
               and "use_container_width" not in _inspect.signature(st.image).parameters
               else {"use_container_width": True})

# =========================================================
# STYLE
# =========================================================

st.markdown(
    """
<style>
.stApp { background-color: #171A2F; color: #FFFFFF; }
.block-container { padding-top: 2rem; padding-bottom: 7rem; max-width: 900px; }
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
header { background: transparent; }

[data-testid="stChatMessage"] { padding-top: 1rem; padding-bottom: 1rem; background: transparent; }

/* ---------- composer ---------- */
[data-testid="stChatInput"] {
    background-color: #222641 !important;
    border: 1px solid #454966 !important;
    border-radius: 24px !important;
    padding: 8px 12px !important;
    box-shadow: 0 4px 18px rgba(0,0,0,0.20);
    transition: all 0.2s ease;
}
[data-testid="stChatInput"]:focus-within { border-color: #BDA7F5 !important; box-shadow: 0 0 0 1px #BDA7F5; }
[data-testid="stChatInput"] textarea { color: #FFFFFF !important; background-color: transparent !important; font-size: 15px !important; }
[data-testid="stChatInput"] textarea::placeholder { color: #A5A8C0 !important; }
[data-testid="stChatInput"] button { border-radius: 50% !important; transition: all 0.2s ease; }
[data-testid="stChatInput"] button:hover { background-color: #BDA7F5 !important; color: #171A2F !important; }
[data-testid="stChatInput"] [data-testid="stFileUploaderFile"] { background-color: #353A5B !important; border-radius: 10px !important; color: #FFFFFF !important; }

/* ---------- sidebar ---------- */
[data-testid="stSidebar"] { background-color: #121529; border-right: 1px solid #292D48; }
[data-testid="stSidebar"] h2 { color: #FFFFFF; font-weight: 700; margin: 0; }
[data-testid="stSidebar"] button { border-radius: 9px; transition: background-color 0.2s ease; }
[data-testid="stSidebar"] input { background-color: #222641; color: #FFFFFF; border: 1px solid #353A5B; border-radius: 9px; }

/* chat / file rows: the "..." menu appears on hover */
div[class*="st-key-chat_row_"], div[class*="st-key-file_row_"] { border-radius: 10px; transition: background-color 0.2s ease; }
div[class*="st-key-chat_row_"]:hover, div[class*="st-key-file_row_"]:hover { background-color: #292D48; }
div[class*="st-key-chat_action_"], div[class*="st-key-file_action_"] { opacity: 0; transition: opacity 0.2s ease; }
div[class*="st-key-chat_row_"]:hover div[class*="st-key-chat_action_"],
div[class*="st-key-file_row_"]:hover div[class*="st-key-file_action_"] { opacity: 1; }
@media (hover: none) {
    div[class*="st-key-chat_action_"], div[class*="st-key-file_action_"] { opacity: 1; }
}

/* ---------- welcome screen ---------- */
.welcome-title { font-size: 38px; font-weight: 700; color: #FFFFFF; text-align: center; margin: 8px 0 6px 0; }
.welcome-subtitle { font-size: 19px; color: #BDA7F5; text-align: center; margin-bottom: 12px; }
.welcome-description { font-size: 15px; color: #B8BAD0; line-height: 1.7; text-align: center; margin-bottom: 30px; }
.welcome-heading { font-size: 17px; font-weight: 600; color: #FFFFFF; margin-bottom: 18px; text-align: center; }
.suggestion-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 14px; text-align: left; }
.suggestion-card { background-color: #222641; border: 1px solid #353A5B; border-radius: 14px; padding: 18px 20px; transition: all 0.2s ease; }
.suggestion-card:hover { background-color: #2D3252; border-color: #BDA7F5; transform: translateY(-3px); }
.suggestion-icon { font-size: 24px; margin-bottom: 8px; }
.suggestion-title { font-size: 15px; font-weight: 600; color: #FFFFFF; margin-bottom: 6px; }
.suggestion-description { font-size: 13px; color: #B8BAD0; line-height: 1.5; }
@media (max-width: 600px) {
    .welcome-title { font-size: 28px !important; }
    .suggestion-grid { grid-template-columns: 1fr; }
}
</style>
""",
    unsafe_allow_html=True,
)

# =========================================================
# LOGIN
# =========================================================

if "user" not in ss:
    ss.user = None


def logout():
    for k in ("user", "chats", "current_id", "pending", "generating",
              "partial", "partial_sources", "indexed"):
        ss.pop(k, None)


def show_login():
    _, mid, _ = st.columns([1, 2, 1])
    with mid:
        st.image(AVATAR, width=90)
        st.markdown("## Welcome to Sumago AI")
        tab_in, tab_up = st.tabs(["Sign in", "Create account"])
        with tab_in:
            u = st.text_input("Username", key="li_user")
            p = st.text_input("Password", type="password", key="li_pass")
            if st.button("Sign in", key="li_btn", **STRETCH):
                if check_login(u, p):
                    ss.user = u.strip().lower()
                    st.rerun()
                else:
                    st.error("Wrong username or password.")
        with tab_up:
            u2 = st.text_input("Choose a username", key="su_user")
            p2 = st.text_input("Choose a password", type="password", key="su_pass")
            if st.button("Create account", key="su_btn", **STRETCH):
                ok, err = register_user(u2, p2)
                if ok:
                    ss.user = u2.strip().lower()
                    st.rerun()
                else:
                    st.error(err)


if not ss.user:
    show_login()
    st.stop()

# =========================================================
# SESSION STATE
# =========================================================

if "chats" not in ss:
    ss.chats = load_chats(ss.user)        # newest first               # newest first
    ss.current_id = None
    ss.pending = None                     # a job waiting to run (question / summary / quiz ...)
    ss.generating = False                 # True while an answer is streaming
    ss.partial = ""                       # text streamed so far (kept if you press Stop)
    ss.partial_sources = []
    ss.indexed = set()                    # file hashes known to be in ChromaDB
    ss.model = get_setting("model", "llama3")
    ss.top_k = int(get_setting("top_k", "6"))
    ss.custom = get_setting("custom_instructions", "")


def current_chat(create=False):
    for c in ss.chats:
        if c["id"] == ss.current_id:
            return c
    if create:
        c = {"id": str(uuid.uuid4()), "title": "New Chat", "messages": [], "documents": {}}
        ss.chats.insert(0, c)
        ss.current_id = c["id"]
        return c
    return None


def persist(chat):
    """Save a chat to SQLite and move it to the top of the list."""
    save_chat(chat["id"], chat["title"], chat["messages"], chat["documents"])
    if chat in ss.chats:
        ss.chats.remove(chat)
    ss.chats.insert(0, chat)


# =========================================================
# INTERRUPTED ANSWER (the Stop button, or any click while typing)
# =========================================================

if ss.generating:
    ss.generating = False
    ss.pending = None
    _chat = current_chat()
    if _chat is not None and ss.partial.strip():
        _chat["messages"].append({
            "role": "assistant", "content": ss.partial.strip(),
            "stopped": True, "sources": ss.partial_sources,
        })
        persist(_chat)
    ss.partial = ""

# =========================================================
# EMBEDDINGS / VECTOR STORE / INDEXING
# =========================================================


@st.cache_resource(show_spinner="Starting the embedding model...")
def load_embeddings():
    return get_embeddings()


@st.cache_resource
def get_vector_store():
    return vs.get_store(load_embeddings())


def drop_vectors(hashes):
    """Remove vectors of deleted files (no embedding model needed for that)."""
    if not hashes:
        return
    store = vs.get_store(None)
    for h in hashes:
        try:
            vs.delete_file(store, h)
        except Exception:
            pass
        ss.indexed.discard(h)


def index_file(file_hash, name):
    """Embed one file into the shared collection (skipped if already there)."""
    if file_hash in ss.indexed:
        return
    store = get_vector_store()
    if vs.has_file(store, file_hash):
        ss.indexed.add(file_hash)
        return
    pages = extract_pages(name, get_file(file_hash))
    chunks, metas = [], []
    for p in pages:
        lines = [ln.strip() for ln in p["text"].splitlines() if ln.strip()]
        heading = lines[0][:120] if lines else p["title"]
        for chunk in split_text(p["text"]):
            chunks.append(chunk)
            metas.append({
                "file_hash": file_hash, "source": name, "page": int(p["page"]),
                "unit": p["unit"], "title": p["title"], "heading": heading,
            })
    if not chunks:
        raise ExtractionError("No readable text was found in this file.")
    try:
        vs.add_file(store, file_hash, chunks, metas)
    except Exception as e:
        raise ExtractionError(
            f"Could not create embeddings ({e}). Make sure Ollama is running and run:  "
            f"ollama pull {EMBED_MODEL}")
    ss.indexed.add(file_hash)


def ensure_indexed(chat):
    """Make sure every file of the chat is searchable. Returns [(name, error)]."""
    failed = []
    for h, doc in chat["documents"].items():
        if h in ss.indexed:
            continue
        try:
            index_file(h, doc["name"])
        except ExtractionError as e:
            failed.append((doc["name"], str(e)))
    return failed


@st.cache_data(show_spinner=False, max_entries=16)
def cached_pages(file_hash, name):
    try:
        return extract_pages(name, get_file(file_hash))
    except ExtractionError:
        return []


# =========================================================
# SMALL HELPERS
# =========================================================


def page_label(unit, page, title=""):
    if unit == "page":
        return f"p. {page}"
    if unit == "slide":
        return f"slide {page}"
    if unit == "part":
        return f"part {page}"
    return title or f"{unit} {page}"          # sheet / rows


def chat_to_markdown(chat):
    lines = [f"# {chat['title']}", ""]
    if chat["documents"]:
        lines += ["Files: " + ", ".join(d["name"] for d in chat["documents"].values()), ""]
    for m in chat["messages"]:
        who = "**You**" if m["role"] == "user" else "**Sumi**"
        lines += [f"{who}: {m.get('content', '')}", ""]
        if m.get("sources"):
            lines += ["_Sources: " + " | ".join(
                f"[{s['n']}] {s['name']}, {page_label(s['unit'], s['page'], s.get('title', ''))}"
                for s in m["sources"]) + "_", ""]
    return "\n".join(lines)


def copy_button(text):
    payload = json.dumps(text).replace("</", "<\\/")
    components.html(
        f"""
<button id="b" style="background:#222641;color:#fff;border:1px solid #454966;border-radius:8px;
 padding:5px 12px;font-size:13px;cursor:pointer;font-family:sans-serif">📋 Copy</button>
<script>
const t = {payload};
const b = document.getElementById('b');
b.onclick = function() {{
  const ta = document.createElement('textarea'); ta.value = t;
  document.body.appendChild(ta); ta.select();
  let ok = false; try {{ ok = document.execCommand('copy'); }} catch (e) {{}}
  document.body.removeChild(ta);
  if (!ok && navigator.clipboard) navigator.clipboard.writeText(t);
  b.innerText = '✅ Copied'; setTimeout(() => b.innerText = '📋 Copy', 1500);
}};
</script>""",
        height=40,
    )


# =========================================================
# DOCUMENT VIEWER (click a source -> opens the page)
# =========================================================


def _viewer_nav(delta, total):
    ss.viewer_page = max(1, min(total, ss.viewer_page + delta))


@st.dialog("📄 Document viewer", width="large")
def show_viewer(file_hash, name, start):
    data = get_file(file_hash)
    if data is None:
        st.error("This file is no longer stored.")
        return
    is_pdf = name.lower().endswith(".pdf")
    pages = [] if is_pdf else cached_pages(file_hash, name)
    total = (pdf_page_count(data) if is_pdf else len(pages)) or 1
    ss.viewer_page = max(1, min(total, ss.viewer_page))

    st.markdown(f"**{name}**")
    left, mid, right = st.columns([1, 2, 1])
    left.button("◀ Previous", on_click=_viewer_nav, args=(-1, total), **STRETCH)
    mid.number_input("Page", min_value=1, max_value=total, key="viewer_page", label_visibility="collapsed")
    right.button("Next ▶", on_click=_viewer_nav, args=(1, total), **STRETCH)
    st.caption(f"{ss.viewer_page} of {total}")

    if is_pdf:
        png = render_pdf_page(data, ss.viewer_page)
        if png:
            st.image(png, **IMG_STRETCH)
        else:
            st.info("Install PyMuPDF (pip install pymupdf) to see the real page picture. Showing the text instead.")
            text = next((p["text"] for p in cached_pages(file_hash, name) if p["page"] == ss.viewer_page), "")
            with st.container(height=520):
                st.text(text or "(no text on this page)")
    else:
        page = pages[ss.viewer_page - 1] if pages else None
        st.markdown(f"**{page['title']}**" if page else "")
        with st.container(height=520):
            st.text(page["text"][:12000] if page else "(nothing to show)")
    st.download_button("📥 Download file", data=data, file_name=name, key=f"dl_{file_hash}")


def open_viewer(file_hash, name, page):
    """page = real page/slide number from a citation (or 1)."""
    if name.lower().endswith(".pdf"):
        ss.viewer_page = max(1, int(page))
    else:
        pages = cached_pages(file_hash, name)
        ss.viewer_page = next((i for i, p in enumerate(pages, 1) if p["page"] == page), 1)
    show_viewer(file_hash, name, page)


# =========================================================
# CALLBACKS
# =========================================================


def new_chat():
    ss.current_id = None
    ss.pending = None


def open_chat(chat_id):
    ss.current_id = chat_id
    ss.pending = None


def rename_chat(chat_id, key):
    title = (ss.get(key) or "").strip()
    for c in ss.chats:
        if c["id"] == chat_id and title:
            c["title"] = title
            persist(c)
            break


def remove_chat(chat_id):
    delete_chat(chat_id)
    ss.chats = [c for c in ss.chats if c["id"] != chat_id]
    if ss.current_id == chat_id:
        ss.current_id = None
        ss.pending = None
    drop_vectors(cleanup_orphan_files())


def rename_file(file_hash, key):
    chat = current_chat()
    title = (ss.get(key) or "").strip()
    if chat and title and file_hash in chat["documents"]:
        chat["documents"][file_hash]["name"] = title
        persist(chat)


def remove_file(file_hash):
    chat = current_chat()
    if chat and file_hash in chat["documents"]:
        del chat["documents"][file_hash]
        persist(chat)
        drop_vectors(cleanup_orphan_files())


def start_tool(kind, file_hash):
    chat = current_chat()
    if not chat or file_hash not in chat["documents"]:
        return
    label = {"summary": "📝 Summarize", "quiz": "🧠 Quiz me on", "flash": "🃏 Flashcards for"}[kind]
    name = chat["documents"][file_hash]["name"]
    job = {"kind": kind, "hash": file_hash}
    chat["messages"].append({"role": "user", "content": f"{label} **{name}**", "job": job})
    ss.pending = dict(job)
    persist(chat)


def regenerate():
    chat = current_chat()
    if not chat:
        return
    msgs = chat["messages"]
    if msgs and msgs[-1]["role"] == "assistant":
        msgs.pop()
    if not msgs or msgs[-1]["role"] != "user":
        return
    last = msgs[-1]
    job = dict(last.get("job") or {"kind": "ask", "question": last.get("content", "")})
    job["temperature"] = 0.4                 # a little variety, otherwise the answer would be identical
    ss.pending = job
    persist(chat)


def request_view(file_hash, name, page=1):
    ss.view_req = (file_hash, name, page)


def save_model():
    set_setting("model", ss.model)


def save_top_k():
    set_setting("top_k", ss.top_k)


def save_custom():
    ss.custom = ss.custom_text
    set_setting("custom_instructions", ss.custom)


# =========================================================
# OLLAMA HEALTH CHECK
# =========================================================


@st.cache_data(ttl=20, show_spinner=False)
def _status():
    return ollama_status()


ollama_ok, ollama_models, ollama_error = _status()
embed_missing = ollama_ok and not any(m.startswith(EMBED_MODEL) for m in ollama_models)
ollama_models = [m for m in ollama_models if "embed" not in m] or ollama_models
if ollama_ok and ss.model not in ollama_models:
    ss.model = next((m for m in ollama_models if m.startswith("llama3")), ollama_models[0])

# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:
    c1, c2 = st.columns([1, 3])
    c1.image(AVATAR, width=52)
    c2.markdown("## Sumago AI")

    st.button("＋ New Chat", key="sidebar_new_chat", on_click=new_chat, **STRETCH)
    st.divider()

    s1, s2 = st.columns([8, 1])
    query = s1.text_input("Search", placeholder="🔍 Search chats or messages...",
                          key="chat_search", label_visibility="collapsed")
    s2.button("✕", key="clear_search", help="Clear search",
              on_click=lambda: ss.update(chat_search=""))
    q = query.strip().casefold()

    # ----- chat list -----
    for idx, chat in enumerate(ss.chats):
        if not chat["messages"] and not chat["documents"]:
            continue
        haystack = " ".join(
            [chat["title"]] + [d["name"] for d in chat["documents"].values()]
            + [m.get("content", "") for m in chat["messages"]]
        ).casefold()
        if q and q not in haystack:
            continue
        title = chat["title"] if len(chat["title"]) <= 30 else chat["title"][:28] + "…"
        with st.container(key=f"chat_row_{idx}"):
            col1, col2 = st.columns([5, 1], gap="small")
            col1.button(f"📄 {title}", key=f"history_{chat['id']}", **STRETCH,
                        type="primary" if chat["id"] == ss.current_id else "secondary",
                        on_click=open_chat, args=(chat["id"],))
            with col2:
                with st.container(key=f"chat_action_{idx}"):
                    with st.popover("⋯", **STRETCH):
                        rk = f"rename_chat_{chat['id']}"
                        st.text_input("Rename chat", value=chat["title"], key=rk)
                        st.button("✏️ Rename", key=f"rn_{chat['id']}", **STRETCH,
                                  on_click=rename_chat, args=(chat["id"], rk))
                        st.download_button("⬇️ Export (.md)", data=chat_to_markdown(chat),
                                           file_name=f"{chat['title'][:40] or 'chat'}.md",
                                           key=f"exp_{chat['id']}", **STRETCH)
                        st.button("🗑️ Delete", key=f"del_{chat['id']}", **STRETCH,
                                  on_click=remove_chat, args=(chat["id"],))

    # ----- files of this chat -----
    active = current_chat()
    if active and active["documents"]:
        st.divider()
        st.markdown("**📁 Files in this chat**")
        for fidx, (fh, doc) in enumerate(active["documents"].items()):
            with st.container(key=f"file_row_{fidx}"):
                f1, f2 = st.columns([5, 1], gap="small")
                f1.button(f"📄 {doc['name'][:26]}", key=f"sbfile_{fh}", **STRETCH,
                          on_click=request_view, args=(fh, doc["name"], 1))
                with f2:
                    with st.container(key=f"file_action_{fidx}"):
                        with st.popover("⋯", **STRETCH):
                            fk = f"rename_file_{fh}"
                            st.text_input("Rename file", value=doc["name"], key=fk)
                            st.button("✏️ Rename", key=f"rnf_{fh}", **STRETCH,
                                      on_click=rename_file, args=(fh, fk))
                            st.button("🗑️ Remove from chat", key=f"delf_{fh}", **STRETCH,
                                      on_click=remove_file, args=(fh,))

    # ----- settings -----
    st.divider()
    with st.expander("⚙️ Settings"):
        if ollama_ok:
            st.selectbox("Model (Ollama)", ollama_models, key="model", on_change=save_model)
        else:
            st.text_input("Model (Ollama)", key="model", on_change=save_model)
        st.slider("Sources to read per question", 3, 10, key="top_k", on_change=save_top_k)
        st.text_area(
            "Custom instructions",
            value=ss.custom, key="custom_text", on_change=save_custom, height=110,
            placeholder='e.g. "Always give short answers" or "Answer in Marathi"',
            help="Sumi follows these in every answer. Press Ctrl+Enter or click outside to save.",
        )

# =========================================================
# JOBS (answer / summary / quiz / flashcards)
# =========================================================


def _prepare_ask(chat, question, history):
    """Returns (generator_factory | None, sources, message_if_no_answer)."""
    if not chat["documents"]:
        return None, [], "Please upload a document first so I can answer your question."

    for name, err in ensure_indexed(chat):
        st.warning(f"{name}: {err}")

    targets = detect_files(question, chat["documents"]) or list(chat["documents"].keys())
    query = question
    if history and len(question.split()) < 8:            # short follow-up: add the previous question
        prev = next((m["content"] for m in reversed(history) if m["role"] == "user" and m.get("content")), "")
        query = f"{prev} {question}".strip()

    store = get_vector_store()
    k = ss.top_k
    if len(targets) > 1:
        per_file = max(2, math.ceil(k / len(targets)))
        results = [d for h in targets for d in vs.search(store, query, [h], per_file)]
    else:
        results = vs.search(store, query, targets, k)
    if not results:
        return None, [], NOT_FOUND

    numbering, sources, parts = {}, [], []
    for doc in results:
        meta = doc.metadata
        h = meta.get("file_hash")
        page = int(meta.get("page", 0))
        key = (h, page)
        if key not in numbering:
            numbering[key] = len(numbering) + 1
            sources.append({
                "n": numbering[key], "hash": h, "page": page,
                "name": chat["documents"].get(h, {}).get("name", meta.get("source", "file")),
                "unit": meta.get("unit", "page"), "title": meta.get("title", ""),
                "snippet": doc.page_content.strip().replace("\n", " ")[:220],
            })
        n = numbering[key]
        src = next(s for s in sources if s["n"] == n)
        parts.append(f"[{n}]\nDocument: {src['name']}\nLocation: {page_label(src['unit'], page, src['title'])}\n"
                     f"Content:\n{doc.page_content}")
    context = "\n\n".join(parts)
    return context, sources, ""

def cached_stream(key, make_stream):
    hit = get_output(key) if key else None
    if hit:
        yield hit
        return
    parts = []
    for piece in make_stream():
        parts.append(piece)
        yield piece
    if key:
        set_output(key, "".join(parts).strip())
        

def friendly_error(e):
    msg = str(e).lower()
    if "connect" in msg or "refused" in msg or "11434" in msg:
        return "I can't reach Ollama. Please start the Ollama app and try again."
    if "not found" in msg and "model" in msg:
        return f"This model is not installed. Run: ollama pull {ss.model}"
    if "memory" in msg:
        return "Not enough memory for this model. Choose a smaller model in Settings."
    return "Something went wrong while answering. Please try again."

def run_job(chat, job):
    ss.pending = None
    ss.generating = True
    ss.partial, ss.partial_sources = "", []
    history = chat["messages"][:-1]            # everything before the question being answered
    temperature = job.get("temperature", 0.0)
    kind = job["kind"]
    cache_key = None
    if kind != "ask" and "temperature" not in job:
        cache_key = f"{job.get('hash')}|{kind}|{ss.model}|{hashlib.md5((ss.custom or '').encode()).hexdigest()[:8]}"

    with st.chat_message("assistant", avatar=AVATAR):
        stop_slot = st.empty()
        stop_slot.button("⏹ Stop generating", key="stop_generating")
        out = st.empty()
        sources, text = [], ""
        try:
            with st.spinner("Thinking..."):
                if kind == "ask":
                    context, sources, fallback = _prepare_ask(chat, job["question"], history)
                    ss.partial_sources = sources
                    stream = None if context is None else stream_answer(
                        job["question"], context, history, ss.model, ss.custom, temperature)
                else:
                    fh = job["hash"]
                    if fh not in chat["documents"]:
                        context, fallback, stream = None, "That file is no longer in this chat.", None
                    else:
                        name = chat["documents"][fh]["name"]
                        for n, err in ensure_indexed(chat):
                            st.warning(f"{n}: {err}")
                        chunks = [t for t, _ in vs.get_file_chunks(get_vector_store(), fh)]
                        context, fallback = "ok", ""
                        if not chunks:
                            context, fallback, stream = None, "I could not find any text in that file.", None
                        elif kind == "summary":
                            stream = cached_stream(cache_key, lambda: stream_summary(
                                name, chunks, ss.model, ss.custom, temperature,
                                on_progress=lambda m: out.caption(m)))
                        elif kind == "quiz":
                            stream = cached_stream(cache_key, lambda: stream_quiz(
                                name, chunks, ss.model, 5, ss.custom, temperature or 0.3))
                        else:
                            stream = cached_stream(cache_key, lambda: stream_flashcards(
                                name, chunks, ss.model, 8, ss.custom, temperature or 0.3))

            if stream is None:
                text = fallback
                out.markdown(text)
            else:
                for piece in stream:
                    text += piece
                    ss.partial = text
                    out.markdown(text + "▌")
                text = text.strip()
                out.markdown(text)
        except Exception as e:
            traceback.print_exc()
            text = (text + "\n\n" if text else "") + f"⚠️ {friendly_error(e)}"
            out.markdown(text)

    # keep only the sources the answer actually cites
    if kind == "ask" and sources:
        cited = {int(n) for n in re.findall(r"\[(\d+)\]", text)}
        sources = [s for s in sources if s["n"] in cited] or sources
    else:
        sources = []

    chat["messages"].append({"role": "assistant", "content": text, "sources": sources})
    if chat["title"] == "New Chat" and kind == "ask":
        chat["title"] = job["question"][:40]
    ss.generating = False
    ss.partial = ""
    persist(chat)
    st.rerun()


# =========================================================
# HANDLE NEW INPUT (text + files)
# =========================================================

ACCEPTED = SUPPORTED_TYPES

submission = st.chat_input(
    "Ask anything about your documents...",
    accept_file="multiple",
    file_type=ACCEPTED,
    key="chat_composer",
)

if submission:
    text = (submission.text or "").strip()
    files = list(submission.files or [])
    chat = current_chat(create=True)

    ok_files, duplicates, failures = [], [], []
    for f in files:
        data = f.getvalue()
        fh = hashlib.md5(data).hexdigest()
        if fh in chat["documents"]:                    # duplicate block
            duplicates.append(f.name)
            continue
        save_file(fh, f.name, data)
        chat["documents"][fh] = {"name": f.name}
        with st.spinner(f"Reading {f.name}..."):
            try:
                index_file(fh, f.name)
                ok_files.append({"hash": fh, "name": f.name})
            except ExtractionError as e:
                del chat["documents"][fh]
                failures.append((f.name, str(e)))

    if duplicates:
        st.toast(f"⚠️ Duplicate file! Already in this chat: {', '.join(duplicates)}", icon="⚠️")

    if ok_files or text:
        user_msg = {"role": "user", "content": text}
        if ok_files:
            user_msg["files"] = ok_files
        chat["messages"].append(user_msg)
    for name, err in failures:
        chat["messages"].append({"role": "assistant", "content": f"⚠️ I couldn't read **{name}**. {err}"})

    if chat["title"] == "New Chat" and not text and ok_files:
        chat["title"] = ok_files[0]["name"]

    if text:
        ss.pending = {"kind": "ask", "question": text}
    elif ok_files:
        names = ", ".join(f["name"] for f in ok_files)
        chat["messages"].append({
            "role": "assistant",
            "content": f"✅ I have read **{names}**. Ask me anything about it, or use the "
                       "📝 Summarize / 🧠 Quiz / 🃏 Flashcards buttons above.",
        })

    if chat["messages"]:
        persist(chat)
    else:                                              # nothing usable (e.g. only duplicates)
        ss.chats.remove(chat)
        ss.current_id = None
    st.rerun()

# =========================================================
# MAIN SCREEN
# =========================================================

if not ollama_ok:
    st.error(f"🔌 {ollama_error}")
elif embed_missing:
    st.warning(f"One-time setup needed: open a terminal and run  ollama pull {EMBED_MODEL}")

chat = current_chat()

if chat is None or (not chat["messages"] and not chat["documents"]):
    _, mid, _ = st.columns([2, 1, 2])
    mid.image(AVATAR, **IMG_STRETCH)
    st.markdown("""
<h1 class="welcome-title">Hello, I'm Sumi from Sumago AI</h1>
<p class="welcome-subtitle">Your offline document assistant</p>
<p class="welcome-description">Upload your files, ask questions, and get answers with page-wise sources.
Everything stays on your computer.</p>
<div class="welcome-heading">What would you like to do today?</div>
<div class="suggestion-grid">
  <div class="suggestion-card"><div class="suggestion-icon">📄</div>
    <div class="suggestion-title">Ask your documents</div>
    <div class="suggestion-description">Upload a PDF, Word, PowerPoint, Excel or CSV file and ask anything about it.</div></div>
  <div class="suggestion-card"><div class="suggestion-icon">📝</div>
    <div class="suggestion-title">Summarize in one click</div>
    <div class="suggestion-description">Get the key points of a long file in seconds.</div></div>
  <div class="suggestion-card"><div class="suggestion-icon">🧠</div>
    <div class="suggestion-title">Quiz and flashcards</div>
    <div class="suggestion-description">Turn your notes into practice questions for exam preparation.</div></div>
  <div class="suggestion-card"><div class="suggestion-icon">🔎</div>
    <div class="suggestion-title">Sources you can open</div>
    <div class="suggestion-description">Click a source to see the exact page the answer came from.</div></div>
</div>
""", unsafe_allow_html=True)
else:
    # ----- file tools -----
    if chat["documents"]:
        with st.expander(f"📎 Files in this chat ({len(chat['documents'])})", expanded=len(chat["documents"]) <= 3):
            for fh, doc in chat["documents"].items():
                a, b, c, d = st.columns([4, 1.4, 1.1, 1.4])
                a.markdown(f"📄 **{doc['name']}**")
                b.button("📝 Summarize", key=f"sum_{fh}", on_click=start_tool, args=("summary", fh),
                         disabled=bool(ss.pending), **STRETCH)
                c.button("🧠 Quiz", key=f"quiz_{fh}", on_click=start_tool, args=("quiz", fh),
                         disabled=bool(ss.pending), **STRETCH)
                d.button("🃏 Flashcards", key=f"flash_{fh}", on_click=start_tool, args=("flash", fh),
                         disabled=bool(ss.pending), **STRETCH)

    # ----- messages -----
    msgs = chat["messages"]
    MAX_SHOWN = 50
    hidden = max(0, len(msgs) - MAX_SHOWN)
    if hidden:
        st.caption(f"Showing the last {MAX_SHOWN} messages. {hidden} older messages are hidden.")
    for i, m in enumerate(msgs):
        if i < hidden:
            continue
        role = m["role"]
        with st.chat_message(role, avatar=AVATAR if role == "assistant" else None):
            for f in m.get("files", []):
                if f["hash"] in chat["documents"]:
                    fname = chat["documents"][f["hash"]]["name"]
                    if st.button(f"📄 {fname}", key=f"openfile_{i}_{f['hash']}"):
                        open_viewer(f["hash"], fname, 1)
                else:
                    st.caption(f"📄 {f['name']} (removed)")
            if m.get("content"):
                st.markdown(m["content"])

            if role == "assistant":
                if m.get("stopped"):
                    st.caption("⏹ Stopped")
                sources = m.get("sources") or []
                if sources:
                    st.caption(" | ".join(
                        f"[{s['n']}] {os.path.splitext(s['name'])[0]}, {page_label(s['unit'], s['page'], s.get('title', ''))}"
                        for s in sources))
                    with st.expander(f"📚 Sources ({len(sources)}) — click to open the page"):
                        for s in sources:
                            label = page_label(s["unit"], s["page"], s.get("title", ""))
                            shown_name = chat["documents"].get(s["hash"], {}).get("name", s["name"])
                            st.markdown(f"**[{s['n']}] {shown_name}** · {label}")
                            st.caption(s["snippet"] + "…")
                            if s["hash"] in chat["documents"]:
                                if st.button(f"🔎 Open {label}", key=f"src_{i}_{s['n']}"):
                                    open_viewer(s["hash"], shown_name, s["page"])
                k1, k2, _ = st.columns([1.1, 1.4, 5])
                with k1:
                    copy_button(m["content"])
                if i == len(msgs) - 1:
                    k2.button("↻ Regenerate", key=f"regen_{i}", on_click=regenerate, disabled=bool(ss.pending))

    if msgs and msgs[-1]["role"] == "user" and not ss.pending:
        st.button("↻ Retry", key="retry_last", on_click=regenerate)       # answer was interrupted

    if ss.get("view_req"):
        open_viewer(*ss.pop("view_req"))

    if ss.pending:
        run_job(chat, ss.pending)
