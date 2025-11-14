import streamlit as st
import requests

API_URL = "http://localhost:9091/chat"

st.set_page_config(page_title="Gemma-2 9B Chatbot", page_icon="🤖", layout="wide")

st.title("🤖 Gemma-2 9B Chatbot (Standalone)")
st.caption("Powered by Gemma-2 9B + FastAPI + Streamlit")

if "history" not in st.session_state:
    st.session_state.history = []

def send_message(prompt):
    r = requests.post(API_URL, json={"prompt": prompt})
    return r.json().get("response", "")

with st.chat_message("assistant"):
    st.write("Ask me anything!")

user_input = st.chat_input("Your message…")
if user_input:
    st.session_state.history.append(("user", user_input))

    with st.chat_message("assistant"):
        reply = send_message(user_input)
        st.session_state.history.append(("assistant", reply))
        st.write(reply)

for role, msg in st.session_state.history:
    st.chat_message(role).write(msg)
