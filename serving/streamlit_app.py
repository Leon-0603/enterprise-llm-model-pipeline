# streamlit_app.py

import streamlit as st
import requests

API_URL = "http://localhost:8000/query"

st.set_page_config(page_title="QA Demo")
st.title("Enterprise LLM for Internal Retrieval")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

user_input = st.text_input("請輸入你的問題")
mode = st.radio("選擇回答模式", ["auto", "rag", "sft"], index=0, horizontal=True)

if st.button("送出") and user_input.strip():
    with st.spinner("思考中..."):
        response = requests.post(
            API_URL,
            json={
                "question": user_input,
                "mode": mode,
            },
        )
        data = response.json()

        answer = data.get("answer", "沒有回傳答案")
        engine = data.get("engine", "unknown")
        sources = data.get("source_docs", [])

        st.session_state.chat_history.append(("user", user_input))
        st.session_state.chat_history.append(("assistant", answer))

        with st.chat_message("assistant"):
            st.markdown(f"**[{engine.upper()}]** {answer}")

            if sources:
                st.markdown("##### 參考來源")
                for src in sources:
                    st.markdown(f"- {src}")
