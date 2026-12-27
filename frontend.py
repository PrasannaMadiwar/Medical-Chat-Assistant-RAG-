import streamlit as st
from backend import workflow, workflow_name, retrive_all_threads
from langchain_core.messages import HumanMessage
import uuid
from chat_name import get_chat_name
from dotenv import load_dotenv

load_dotenv()
#********************************************************** utility functions *******************************************

def store_chat_name(thread_id, chat_name):
    config1= {"configurable": {"thread_id": thread_id},
              "run_name":"updating_state_name"}
    workflow_name.invoke({"chat_names": {str(thread_id): str(chat_name)}}, config=config1)

def create_thread_id():
    thread_id = uuid.uuid4()
    return thread_id

def new_chat():
    thread_id = create_thread_id()
    st.session_state['thread_id'] = thread_id
    add_thread(thread_id)
    st.session_state['message_history'] = []
    st.session_state["chat_names"][thread_id] = "New Chat"

def add_thread(thread_id):
    if thread_id not in st.session_state['chat_thread']:
        st.session_state['chat_thread'].append(thread_id)

def load_conversation(thread_id):
    config_ = {"configurable":{"thread_id":thread_id}}
    messages = workflow.get_state(config=config_).values
    return messages.get("messages",[])  

def load_chats_dict(thread_id):
    config_ = {"configurable":{"thread_id":thread_id}}
    messages = workflow_name.get_state(config=config_).values
    return messages.get("chat_names",{}) 

def load_chat_name(message,thread_id):
    name = get_chat_name({'message_history': message})
    st.session_state["chat_names"][thread_id] = str(name)
    store_chat_name(thread_id, name)
    

#************************************************************ session set up ********************************************

if "message_history" not in st.session_state:
    st.session_state['message_history'] = []

if "user_input" not in st.session_state:
    st.session_state['user_input'] = False

if "chat_thread" not in st.session_state:
    st.session_state["chat_thread"] = retrive_all_threads()

if "chat_names" not in st.session_state:
    st.session_state['chat_names'] = {}

for thread_id in st.session_state["chat_thread"]:
    chat_names = load_chats_dict(thread_id)
    st.session_state["chat_names"].update(chat_names)


if "thread_id" not in st.session_state:
    st.session_state['thread_id'] = create_thread_id()
    add_thread(st.session_state['thread_id'])
    st.session_state["chat_names"][st.session_state['thread_id']] = "New Chat"


# ***************************************************************** sidebar ui ******************************************

st.sidebar.title("Prsanna's Chat Assistant")

if st.sidebar.button("New chat"):
    new_chat()

st.sidebar.header("My Conversations")

for thread_id in st.session_state['chat_thread'][::-1]:

    label = st.session_state["chat_names"].get(thread_id,f"Chat")

    if st.sidebar.button(label=label ,key=str(thread_id)):
        st.session_state['thread_id'] = thread_id
        messages = load_conversation(thread_id)
        
        temp = []

        for msg in messages:
            if isinstance(msg, HumanMessage):
                role = 'user'
            else :
                role = 'assistant'
            temp.append({'role':role,"content":msg.content})    
        st.session_state['message_history'] = temp
        


# *********************************************************** main ui **************************************************

config = {'configurable':{"thread_id":st.session_state['thread_id']},
          "metadata":{"thread_id":st.session_state['thread_id']},
          "run_name":"model_call"  }



for msg in st.session_state['message_history']:
    with st.chat_message(msg['role']):
        st.text(msg['content'])        


user_input = st.chat_input("Type here...") 

if user_input:
    st.session_state['user_input'] = True


if st.session_state['user_input']:

    st.session_state['message_history'].append({'role':'user','content':user_input})
    with st.chat_message('user'):
        st.text(user_input)

    with st.chat_message('assistant'):
        ai_message = st.write_stream(
            msg.content for msg, metdata in workflow.stream(
                {'messages': [HumanMessage(user_input)]},
                config=config,
                stream_mode='messages'
            ) 
        )
    st.session_state['message_history'].append({'role':'assistant','content':ai_message})
    st.session_state['user_input'] = False
    
    if st.session_state["chat_names"][st.session_state['thread_id']] == "New Chat":
        load_chat_name(
            message=st.session_state['message_history'],
            thread_id=st.session_state['thread_id']
        )



   