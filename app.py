"""Web UI for the agent: streamlit run app.py"""
import streamlit as st
import base64
from pathlib import Path


from agent import build_agent

st.set_page_config(page_title="Rafnas AI Assistant", page_icon="🤖")
st.title("🤖 Rafnas AI Assistant")

def set_background(image_path: str) -> None:
    data = (Path(__file__).parent / image_path).read_bytes()
    encoded = base64.b64encode(data).decode()
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image:
                linear-gradient(rgba(0, 0, 0, 0.6), rgba(0, 0, 0, 0.6)),
                url("data:image/jpeg;base64,{encoded}");
            background-size: cover;
            background-position: center;
            background-attachment: fixed;
        }}
        [data-testid="stHeader"] {{ background: transparent; }}
        </style>
        """,
        unsafe_allow_html=True,
    )
set_background("assets/banner.jpg")


@st.cache_resource
def get_executor():
    return build_agent()


def show(message: dict) -> None:
    with st.chat_message(message["role"]):
        st.markdown(message["text"])
        if message.get("steps"):
            with st.expander("How the agent got this answer"):
                for tool_name, tool_input, observation in message["steps"]:
                    st.markdown(f"**Tool used:** `{tool_name}`")
                    st.write(tool_input)
                    text = str(observation)
                    if "Error(" in text or text.startswith("Could not fetch"):
                        text = "This tool is temporarily unavailable."
                    st.code(text[:800], language=None, wrap_lines=True)


try:
    executor = get_executor()
except RuntimeError as error:
    st.error(str(error))
    st.stop()

history = st.session_state.setdefault("history", [])

with st.sidebar:
    if st.button("Clear chat"):
        history.clear()

for message in history:
    show(message)

question = st.chat_input("Try: What is the weather in the capital of India?")
if question and sum(m["role"] == "user" for m in history) >= 10:
    st.warning("Demo limit reached: 10 questions per chat.")

elif question:
    history.append({"role": "user", "text": question})
    show(history[-1])

    with st.spinner("Working on it..."):
        try:
            result = executor.invoke({"input": question})
            reply = {
                "role": "assistant",
                "text": result["output"],
                "steps": [
                    (action.tool, action.tool_input, observation)
                    for action, observation in result["intermediate_steps"]
                ],
            }
        except Exception as error:
            print(f"Agent error: {type(error).__name__}: {error}")  # for you, in the logs
            reply = {"role": "assistant",
                     "text": "Something went wrong. Please try again in a few minutes."}

    history.append(reply)
    show(reply)
