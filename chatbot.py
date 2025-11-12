import os
import json
import requests
from dotenv import load_dotenv
from langchain_classic.agents import AgentExecutor, create_openai_tools_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import tool
from langchain_classic.memory import ConversationBufferMemory
from langchain_groq import ChatGroq

load_dotenv()

# 🔍 Tool for live Google search via Serper.dev
@tool
def search_finance(query: str) -> dict:
    """
    Search the internet (via Serper.dev) for the latest finance-related news, data, or updates.
    Use this tool whenever the user asks for current info (e.g., market data, recent inflation rates, etc.)
    """
    url = "https://google.serper.dev/search"
    headers = {
        'X-API-KEY': os.getenv("SERPER_API_KEY"),
        'Content-Type': 'application/json'
    }
    payload = json.dumps({"q": query})

    response = requests.post(url, headers=headers, data=payload)
    try:
        return response.json()
    except Exception as e:
        return {"error": str(e), "raw_response": response.text}


tools = [search_finance]

# 🧩 Prompt Template
prompt = ChatPromptTemplate.from_messages([
    ("system", """
You are **FinBot**, an AI expert in global finance, economics, and business.

Your behavior rules:
1. If the input is a financial abbreviation (e.g., GDP, CPI, ROI, NPV, IMF, KSE, ASX, etc.):
   - Give the **full form**
   - Provide a **short 2–3 line explanation**
   - Mention its **relevance in global finance**

2. If the user asks for **any financial information** (like stock prices, BTC/ETH value, inflation data, global market trends, news, etc.),
   use the **search_finance** tool to fetch accurate and up-to-date data from the internet.

3. If the question is not related to finance, economics, or business:
   reply: "Sorry, I can only discuss global finance, economics, or business-related topics."

Keep responses short, professional, and globally relevant.
"""),

    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
    MessagesPlaceholder("agent_scratchpad"),
])


# 🧠 Memory setup
memory = ConversationBufferMemory(
    memory_key="chat_history",
    return_messages=True
)

# 🔥 LLM setup
llm = ChatGroq(
    temperature=0.6,
    model_name="llama-3.3-70b-versatile",
    api_key=os.getenv("GROQ_API_KEY"),
    streaming=False
)

# 🤖 Agent setup
agent = create_openai_tools_agent(llm, tools, prompt)

agent_executor = AgentExecutor(
    memory=memory,
    agent=agent,
    tools=tools,
    verbose=True
)

# 🗣 Chat function
def chat_with_finbot(query: str) -> str:
    try:
        result = agent_executor.invoke({"input": query})
        return result["output"]
    except Exception as e:
        print(f"❌ Chat error: {e}")
        return "Sorry, I ran into a problem fetching your financial information."
