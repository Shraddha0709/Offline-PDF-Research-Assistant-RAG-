"""SQLite storage for Sumago AI.

Tables
  chats     : one row per chat (title, messages JSON, list of attached files JSON)
  files     : every uploaded file is stored ONCE (by md5 hash), shared by all chats
  settings  : small key/value store (model, custom instructions, ...)

Old databases (where each chat carried its own base64 copy of every file) are
migrated automatically the first time the app starts.
"""
import base64
import json
import sqlite3

DB_NAME = "chat_history.db"


def _connect():
    conn = sqlite3.connect(DB_NAME)
    conn.row_factory = sqlite3.Row
    return conn


# =====================================================
# INIT + MIGRATION
# =====================================================

def init_database():
    conn = _connect()
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS chats (
            chat_id TEXT PRIMARY KEY,
            title TEXT,
            messages TEXT,
            documents TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS files (
            file_hash TEXT PRIMARY KEY,
            name TEXT,
            data BLOB,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS settings (
            key TEXT PRIMARY KEY,
            value TEXT
        )
    """)
    conn.commit()
    _migrate_old_documents(conn)
    conn.close()


def _migrate_old_documents(conn):
    """Old format: documents = {hash: {"name":..., "data": <base64>}}
    New format: documents = [{"hash":..., "name":...}] and bytes live in `files`."""
    cur = conn.cursor()
    rows = cur.execute("SELECT chat_id, documents FROM chats").fetchall()
    changed = False
    for row in rows:
        try:
            docs = json.loads(row["documents"] or "{}")
        except Exception:
            docs = {}
        if not isinstance(docs, dict):
            continue                      # already new format (list)
        new_docs = []
        for file_hash, doc in docs.items():
            data = doc.get("data", "")
            if isinstance(data, str) and data:
                try:
                    cur.execute(
                        "INSERT OR IGNORE INTO files (file_hash, name, data) VALUES (?, ?, ?)",
                        (file_hash, doc.get("name", "Unknown"), base64.b64decode(data)),
                    )
                except Exception:
                    continue
            new_docs.append({"hash": file_hash, "name": doc.get("name", "Unknown")})
        cur.execute("UPDATE chats SET documents = ? WHERE chat_id = ?",
                    (json.dumps(new_docs), row["chat_id"]))
        changed = True
    if changed:
        conn.commit()
        conn.execute("VACUUM")


# =====================================================
# FILES
# =====================================================

def save_file(file_hash, name, data):
    conn = _connect()
    conn.execute(
        "INSERT OR IGNORE INTO files (file_hash, name, data) VALUES (?, ?, ?)",
        (file_hash, name, data),
    )
    conn.commit()
    conn.close()


def get_file(file_hash):
    conn = _connect()
    row = conn.execute("SELECT data FROM files WHERE file_hash = ?", (file_hash,)).fetchone()
    conn.close()
    return bytes(row["data"]) if row else None


# =====================================================
# CHATS
# =====================================================

def save_chat(chat_id, title, messages, documents):
    """documents: {hash: {"name": ...}}"""
    docs_list = [{"hash": h, "name": d["name"]} for h, d in documents.items()]
    conn = _connect()
    conn.execute("""
        INSERT INTO chats (chat_id, title, messages, documents, updated_at)
        VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)
        ON CONFLICT(chat_id) DO UPDATE SET
            title = excluded.title,
            messages = excluded.messages,
            documents = excluded.documents,
            updated_at = CURRENT_TIMESTAMP
    """, (chat_id, title, json.dumps(messages), json.dumps(docs_list)))
    conn.commit()
    conn.close()


def load_chats():
    """Newest chat first."""
    conn = _connect()
    rows = conn.execute("""
        SELECT chat_id, title, messages, documents
        FROM chats ORDER BY updated_at DESC, rowid DESC
    """).fetchall()
    conn.close()

    chats = []
    for row in rows:
        try:
            messages = json.loads(row["messages"] or "[]")
        except Exception:
            messages = []
        try:
            docs_list = json.loads(row["documents"] or "[]")
        except Exception:
            docs_list = []
        if isinstance(docs_list, dict):   # safety: un-migrated row
            docs_list = [{"hash": h, "name": d.get("name", "Unknown")} for h, d in docs_list.items()]
        chats.append({
            "id": row["chat_id"],
            "title": row["title"] or "New Chat",
            "messages": messages,
            "documents": {d["hash"]: {"name": d["name"]} for d in docs_list},
        })
    return chats


def delete_chat(chat_id):
    conn = _connect()
    conn.execute("DELETE FROM chats WHERE chat_id = ?", (chat_id,))
    conn.commit()
    conn.close()


def cleanup_orphan_files():
    """Delete stored files no chat uses any more. Returns the removed hashes
    (the app uses this to also delete their vectors from ChromaDB)."""
    conn = _connect()
    used = set()
    for row in conn.execute("SELECT documents FROM chats").fetchall():
        try:
            for d in json.loads(row["documents"] or "[]"):
                used.add(d["hash"])
        except Exception:
            pass
    stored = {r["file_hash"] for r in conn.execute("SELECT file_hash FROM files").fetchall()}
    orphans = sorted(stored - used)
    for h in orphans:
        conn.execute("DELETE FROM files WHERE file_hash = ?", (h,))
    if orphans:
        conn.commit()
    conn.close()
    return orphans


# =====================================================
# SETTINGS
# =====================================================

def get_setting(key, default=None):
    conn = _connect()
    row = conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
    conn.close()
    return row["value"] if row else default


def set_setting(key, value):
    conn = _connect()
    conn.execute("INSERT OR REPLACE INTO settings (key, value) VALUES (?, ?)", (key, str(value)))
    conn.commit()
    conn.close()
