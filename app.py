"""Web UI for the agent: streamlit run app.py"""
import streamlit as st

from agent import build_agent

st.set_page_config(page_title="Search and weather agent", page_icon="🔎")
st.title("Search and weather agent")
st.caption("Each question is answered on its own; the agent does not remember earlier ones.")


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
                    st.code(str(observation)[:800], language=None, wrap_lines=True)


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
            reply = {"role": "assistant", "text": f"The request failed: {error}"}

    history.append(reply)
    show(reply)
