"""Streamlit front end for "ask the policy". NOT EXECUTED in the book's build environment (Streamlit is not
installed there); written against the Streamlit API documented for 1.67 (November 2026).

Run on a Mac (Lab 15.2):
    uv run streamlit run apps/ask_policy/streamlit_app.py
with .streamlit/config.toml from this folder (localhost only, usage statistics off).

Streamlit runs this whole file again on every interaction. Anything that must survive a rerun lives in
st.session_state (one per browser tab) or in a cached resource; anything at module level in an imported
module is shared by every tab on the server, so conversation history never goes there.
"""
import os, sys, uuid
import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from shlh.app.core import ChatSession
from shlh.app.store import Store, export_json, export_markdown
from persona import profile

BASE_URL = os.environ.get("ASK_POLICY_URL", "http://127.0.0.1:11434")   # Ollama's default address
API = os.environ.get("ASK_POLICY_API", "ollama")                        # or "openai" for llama-server, mlx_lm.server
DB = os.path.expanduser(os.environ.get("ASK_POLICY_DB", "~/Library/Application Support/ask-policy/chats.sqlite"))


@st.cache_resource            # one Store per server process; safe to share because it holds no per-user state
def store():
    os.makedirs(os.path.dirname(DB), exist_ok=True)
    s = Store(DB, shared=True)
    s.purge_older_than(__import__("time").time() - 30 * 86400)   # policy 4.3: transcripts kept 30 days
    return s


if "session" not in st.session_state:            # first run in this tab
    st.session_state.session = ChatSession(BASE_URL, profile(), store(), api=API,
                                           session_id=uuid.uuid4().hex[:12], title="Policy questions")
chat: ChatSession = st.session_state.session

st.title("Ask the policy")
st.caption("Answers are a first reading of the client data handling policy, not a ruling (7.1). "
           "Transcripts are deleted after 30 days (4.3).")

for m in chat.history:                            # redraw the conversation on every rerun
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

if question := st.chat_input("Ask about the policy"):
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        st.write_stream(chat.ask(question))       # chat.ask yields text pieces as they arrive
    r, rec = chat.last
    st.caption(f"{rec.prompt_tokens} prompt tokens ({rec.cached_tokens} reused) · {rec.completion_tokens} output · "
               f"first token {rec.ttft_s:.2f} s · profile {rec.profile_fingerprint} · {rec.history_policy}")

with st.sidebar:
    st.download_button("Export as Markdown", export_markdown(store(), chat.sid), file_name=f"{chat.sid}.md")
    st.download_button("Export as JSON", export_json(store(), chat.sid), file_name=f"{chat.sid}.json")
    if st.button("New conversation"):
        del st.session_state.session
        st.rerun()
