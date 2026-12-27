from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, START, END
from typing import TypedDict,  Annotated
from langgraph.checkpoint.sqlite import SqliteSaver
import sqlite3
from dotenv import load_dotenv
from langsmith import traceable
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage
import os
from google.oauth2 import service_account
from googleapiclient.discovery import build
from langchain_core.tools import tool
from datetime import datetime
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()


embedding = HuggingFaceEmbeddings(model_name="wardydev/toolify-text-embedding-001")
vectorstore = Chroma(
    embedding_function=embedding,
    persist_directory="medical_assistant",      
    collection_name='cures'
)


retriver = vectorstore.as_retriever(
    search_kwargs={'k':5,'lambda_mult':0},
    search_type='mmr',

)


SERVICE_ACCOUNT_FILE = "callender_api_agent_key.json"  
SCOPES = ["https://www.googleapis.com/auth/calendar"]
credentials = service_account.Credentials.from_service_account_file(SERVICE_ACCOUNT_FILE, scopes=SCOPES)
calendar_service = build("calendar", "v3", credentials=credentials)
calendar_id ="prasannamadiwar71@gmail.com"

@tool
def retrive_medical_context(query:str) -> dict:
    """it retrives any helth related information context as per user query"""
    data = retriver.invoke(query)
    context = [doc.page_content for doc in data]
    metadata = [doc.metadata for doc in data]
    return  {
        "context":context,
        "metadata":metadata
    }


@tool
def create_calendar_event(summary: str, start_time: str, end_time: str, description: str = "",) -> dict:
    """Create a Google Calendar event. start_time / end_time must be ISO format (YYYY-MM-DDTHH:MM:SS)"""

    event = {"summary": summary, "description": description,"start": {"dateTime": start_time, "timeZone": "Asia/Kolkata"},
             "end": {"dateTime": end_time,"timeZone": "Asia/Kolkata"}}
    
    created_event = calendar_service.events().insert(calendarId=calendar_id, body=event).execute()

    return { "event_id": created_event.get("id"), "htmlLink": created_event.get("htmlLink"), "status": "created" }

 
 


search_tool = DuckDuckGoSearchRun()
tools = [search_tool, create_calendar_event, retrive_medical_context]
tool_node = ToolNode(tools)

from langchain_groq import ChatGroq
llm = ChatGroq(model="openai/gpt-oss-120b")
model_with_tools = llm.bind_tools(tools)

class ChatState(TypedDict):
    messages : Annotated[list[BaseMessage], add_messages]
    chat_names : dict[str:str]


@traceable(name="Calling_LLM",metadata= {'model':'groq'})
def chat(state:ChatState):
    """LLM node that may answer or request a tool call."""
    query = state['messages']
    response =  model_with_tools.invoke(query)
    return {'messages':[response]}

@traceable(name="Name_Dict")
def update_chat_name_node(state: ChatState):
    return { "chat_names": state.get("chat_names", {})}


conn = sqlite3.connect(database="chat_ass.db",check_same_thread=False)
checkpointer = SqliteSaver(conn= conn)

graph = StateGraph(ChatState)
graph.add_node("chat",chat)
graph.add_node("tools",tool_node)
graph.add_edge(START,'chat')
graph.add_conditional_edges('chat',tools_condition,{"tools": "tools","__end__": END})
graph.add_edge("tools",'chat')

workflow = graph.compile(checkpointer=checkpointer)


graph2 = StateGraph(ChatState)
graph2.add_node("name",update_chat_name_node)
graph2.add_edge(START, "name")
graph2.add_edge("name", END)

workflow_name = graph2.compile(checkpointer=checkpointer)

def retrive_all_threads():
    all_threads = set()
    for checkpoint in checkpointer.list(None):
        all_threads.add(checkpoint.config['configurable']['thread_id'])
    return list(all_threads)





 