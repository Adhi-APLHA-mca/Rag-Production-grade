import os

import requests
import streamlit as st

API_BASE_URL = os.getenv("RAG_API_BASE_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="RAG Assistant", page_icon="🤖", layout="centered")

st.markdown(
    """
    <style>
        .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
        .stTextInput > div > div > input { border-radius: 10px; }
        .stButton > button { border-radius: 10px; background: #4f46e5; color: white; }
        .stAlert { border-radius: 10px; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🤖 RAG Assistant")
st.caption("Ask a question and get an answer from the backend API.")

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("Connection")
    st.caption(f"API base URL: {API_BASE_URL}")

    if st.button("Check backend health", use_container_width=True):
        try:
            response = requests.get(f"{API_BASE_URL}/health", timeout=5)
            if response.ok:
                st.success("Backend is healthy")
            else:
                st.error(f"Health check failed with status {response.status_code}")
        except requests.RequestException as exc:
            st.error(f"Could not reach backend: {exc}")

    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

prompt = st.chat_input("Ask something...")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)

    with st.spinner("Thinking..."):
        try:
            response = requests.post(
                f"{API_BASE_URL}/query",
                json={"user_query": prompt},
                timeout=60,
            )
            response.raise_for_status()
            payload = response.json()
            answer = payload.get("answer", "No answer returned.")
        except requests.RequestException as exc:
            answer = f"Sorry, I couldn't reach the backend. {exc}"

    st.session_state.messages.append({"role": "assistant", "content": answer})
    with st.chat_message("assistant"):
        st.write(answer)
