"""Agent logic shared by the terminal app (main.py) and the web UI (app.py)."""
import os

import requests
from dotenv import find_dotenv, load_dotenv
from langchain.agents import AgentExecutor, create_openai_tools_agent
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

load_dotenv(find_dotenv(usecwd=True), override=True)


@tool
def get_weather_data(city: str) -> str:
    """Fetch current weather information for a city."""
    try:
        response = requests.get(
            "https://api.weatherstack.com/current",
            params={"access_key": os.getenv("WEATHERSTACK_API_KEY"), "query": city},
            timeout=10,
        )
        data = response.json()
    except (requests.RequestException, ValueError):
        # Do not return the raw error: it can contain the URL with your API key.
        return f"Weather service is unreachable for {city}."

    if "current" not in data:
        reason = data.get("error", {}).get("info", "unknown error")
        return f"Could not fetch weather for {city}: {reason}"

    current = data["current"]
    return (
        f"City: {city}\n"
        f"Temperature: {current['temperature']}°C\n"
        f"Weather: {current['weather_descriptions'][0]}\n"
        f"Humidity: {current['humidity']}%"
    )


def build_agent(verbose: bool = False) -> AgentExecutor:
    required = ["GROQ_API_KEY", "TAVILY_API_KEY", "WEATHERSTACK_API_KEY"]
    missing = [name for name in required if not os.getenv(name)]
    if missing:
        raise RuntimeError(f"Add these to your .env file: {', '.join(missing)}")

    llm = ChatOpenAI(
        model="openai/gpt-oss-20b",
        api_key=os.getenv("GROQ_API_KEY"),
        base_url="https://api.groq.com/openai/v1",
        temperature=0,
    )
    tools = [TavilySearchResults(max_results=2), get_weather_data]
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful assistant. Use the search tool for facts "
                   "you need to look up and the weather tool for weather."),
        ("human", "{input}"),
        MessagesPlaceholder("agent_scratchpad"),
    ])
    agent = create_openai_tools_agent(llm, tools, prompt)
    return AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=verbose,
        max_iterations=5,  # stops endless tool loops
        return_intermediate_steps=True,
    )
