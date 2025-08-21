import os
import requests
import streamlit as st

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

st.set_page_config(page_title="Agentic AI Assistant", page_icon="🤖", layout="centered")
st.title("🤖 Agentic AI Personal Assistant")

if "session_id" not in st.session_state:
    import uuid

    st.session_state.session_id = str(uuid.uuid4())

with st.sidebar:
    st.header("Controls")
    backend = st.text_input("Backend URL", BACKEND_URL)
    if st.button("Health Check"):
        try:
            r = requests.get(f"{backend}/v1/health", timeout=10)
            st.success(r.json())
        except Exception as e:
            st.error(str(e))

st.write("Ask a question. The agent will retrieve from your knowledge base and use tools as needed.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

prompt = st.chat_input("Type your question...")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        placeholder = st.empty()
        placeholder.markdown("Thinking...")
        try:
            r = requests.post(
                f"{backend}/v1/chat",
                json={"session_id": st.session_state.session_id, "message": prompt},
                timeout=120,
            )
            if r.ok:
                reply = r.json().get("reply", "")
                placeholder.markdown(reply)
                st.session_state.messages.append({"role": "assistant", "content": reply})
            else:
                placeholder.markdown(f"Error: {r.text}")
        except Exception as e:
            placeholder.markdown(f"Error: {e}")