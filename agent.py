
import os
from pathlib import Path

import certifi
import requests
from dotenv import load_dotenv

from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain.tools import tool
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_groq import ChatGroq
from langchain_community.tools.tavily_search import TavilySearchResults


# --------------------------------------------------
# 1. Load environment variables
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")

os.environ["SSL_CERT_FILE"] = certifi.where()

GROQ_API_KEY = (os.getenv("GROQ_API_KEY") or "").strip()
TAVILY_API_KEY = (os.getenv("TAVILY_API_KEY") or "").strip()
WEATHER_API_KEY = (os.getenv("WEATHER_API_KEY") or "").strip()

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY is missing.")

if not TAVILY_API_KEY:
    raise ValueError("TAVILY_API_KEY is missing.")


# --------------------------------------------------
# 2. Initialize Groq LLM
# --------------------------------------------------

llm = ChatGroq(
    api_key=GROQ_API_KEY,
    model="openai/gpt-oss-20b",
    temperature=0,
)


# --------------------------------------------------
# 3. Initialize Tavily Search Tool
# --------------------------------------------------

search_tool = TavilySearchResults(
    tavily_api_key=TAVILY_API_KEY,
    max_results=4,
)


# --------------------------------------------------
# 4. Create Weather Tool
# --------------------------------------------------

@tool
def get_weather_city(city: str) -> str:
    """Get the current temperature and humidity for a city."""

    if not WEATHER_API_KEY:
        return "WEATHER_API_KEY is missing."

    try:
        response = requests.get(
            "http://api.weatherstack.com/current",
            params={
                "access_key": WEATHER_API_KEY,
                "query": city,
            },
            timeout=10,
        )

        response.raise_for_status()
        data = response.json()

        if "error" in data:
            return (
                "Weather API error: "
                + data["error"].get("info", "Unknown error")
            )

        current = data.get("current")

        if not current:
            return f"Weather information not found for {city}."

        location = data.get("location", {})

        return (
            f"City: {location.get('name', city)}\n"
            f"Temperature: {current['temperature']}°C\n"
            f"Humidity: {current['humidity']}%"
        )

    except requests.RequestException as exc:
        return f"Weather request failed: {exc}"

    except ValueError:
        return "Weather API returned an invalid response."


# --------------------------------------------------
# 5. Register Tools
# --------------------------------------------------

tools = [
    search_tool,
    get_weather_city,
]


# --------------------------------------------------
# 6. ReAct System Prompt
# --------------------------------------------------

prompt = """
You are an intelligent AI assistant that solves user problems
using reasoning, available tools, and reliable information.

Responsibilities:
- Understand the user's objective.
- Use tools whenever necessary.
- Analyze tool results before answering.
- Never invent tool results.
- Never claim an action succeeded if it failed.
- Handle errors gracefully.
- Protect API keys and confidential information.

Coding:
- Prefer Python unless another language is requested.
- Write clean, readable and maintainable code.
- Explain errors and provide corrected code.

Responses:
- Use simple and understandable language.
- Organize complex answers with headings and bullet points.
- Avoid unnecessary repetition.
- State assumptions and limitations clearly.

Your goal is to solve problems accurately, safely and efficiently.
"""


# --------------------------------------------------
# 7. Create ReAct Prompt Template
# --------------------------------------------------

react_prompt = ChatPromptTemplate.from_messages([
    ("system", prompt),

    MessagesPlaceholder(
        variable_name="chat_history",
        optional=True,
    ),

    ("human", "{input}"),

    MessagesPlaceholder(
        variable_name="agent_scratchpad",
    ),
])


# --------------------------------------------------
# 8. Create ReAct Agent
# --------------------------------------------------

agent = create_tool_calling_agent(
    llm=llm,
    prompt=react_prompt,
    tools=tools,
)


# --------------------------------------------------
# 9. Create Agent Executor
# --------------------------------------------------

agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True,
    handle_parsing_errors=True,
    max_iterations=5,
    stream_runnable=False,
)


# --------------------------------------------------
# 10. Create Function to Invoke Agent
# --------------------------------------------------

def get_agent_response(user_input: str, chat_history=None):

    if chat_history is None:
        chat_history = []

    response = agent_executor.invoke({
        "input": user_input,
        "chat_history": chat_history,
    })

    return response["output"]
