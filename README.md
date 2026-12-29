# Search and weather agent

A single LangChain tool-calling agent with web search (Tavily) and current weather (Weatherstack), running `openai/gpt-oss-20b` on Groq. It has a terminal app and a Streamlit UI.

## Setup

```bash
uv venv --python 3.11
source .venv/bin/activate
uv pip install -r requirements.txt
```

Create a `.env` file:

```
GROQ_API_KEY=your_key
TAVILY_API_KEY=your_key
WEATHERSTACK_API_KEY=your_key
```

## Run

```bash
python main.py          # terminal
streamlit run app.py    # web UI
```

## Live demo

[Try the agent](https://langchain-agent-mllyzebexjtjqcacsd6nzd.streamlit.app/)
