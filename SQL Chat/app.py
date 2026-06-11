from langgraph.checkpoint.memory import InMemorySaver
import streamlit as st
from pathlib import Path
from sqlalchemy import create_engine
import sqlite3
from langchain_community.utilities.sql_database import SQLDatabase
from langchain.agents import create_agent
from langchain_groq import ChatGroq
from langchain_community.agent_toolkits.sql.toolkit import SQLDatabaseToolkit
from urllib.parse import quote_plus





#configure sidebar and title
st.set_page_config(page_title="Langchain - SQL Chat")
st.title("Langchain - SQL Chat")

option = st.sidebar.radio("Choose a Option:",["Use SQLite Database","Use Mysql Database"])    

#configure the additional args based on selected option
if option=="Use SQLite Database":
    selected_db="SQLite"   
else:
    selected_db="MySQL"
    db_name=st.sidebar.text_input("Enter Database name")
    db_user=st.sidebar.text_input("Enter Database username")
    db_password=st.sidebar.text_input("Enter Database password",type="password")
    db_host=st.sidebar.text_input("Enter Database host")


#get groq api key
groq_api_key=st.sidebar.text_input("Enter Groq API key",type="password")

#setup connection with the database (save the connection in streamlit cache)
@st.cache_resource(ttl="1h")
def create_database_connection(selected_db,db_name=None,db_user=None,db_password=None,db_host=None):
    if selected_db =="SQLite":
        dbfilepath=(Path(__file__).parent/"student.db").absolute()
        print(dbfilepath)
        creator = lambda: sqlite3.connect(f"file:{dbfilepath}?mode=ro", uri=True)
        return SQLDatabase(create_engine("sqlite:///", creator=creator))
    elif selected_db=="MySQL":
        if not (db_host and db_user and db_password and db_name):
            st.error("Please provide all MySQL connection details.")
            st.stop()
        return SQLDatabase(create_engine(f"mysql+mysqlconnector://{db_user}:{quote_plus(db_password)}@{db_host}/{db_name}"))

if not groq_api_key:
    st.warning("Please enter your groq api key")
    st.stop()
    
if selected_db=="SQLite":
    db=create_database_connection(selected_db)
else:
    db=create_database_connection(selected_db,db_name,db_user,db_password,db_host)
    
#create toolkit
llm=ChatGroq(model="meta-llama/llama-4-scout-17b-16e-instruct",api_key=groq_api_key)

tool_kit=SQLDatabaseToolkit(db=db,llm=llm)
#get the list of available tools
tool_list=tool_kit.get_tools()


agent_executor=create_agent(
    model=llm,
    tools=tool_list,
    checkpointer=InMemorySaver(),
    system_prompt="""
You are an agent designed to interact with a SQL database.
    Given an input question, create a syntactically correct SQL query to run,
    then look at the results and return the answer. Unless the user specifies
    a specific number of examples, always limit your query to at most 10 results
"""
)
       


#set up messages in session state and then display messages
if "messages" not in st.session_state:
    st.session_state.messages=[{'role':'assistant','content':'Hi, I am your SQL Assistant. How can I help you'}]

for m in st.session_state.messages:
    st.chat_message(m['role']).write(m['content'])

if prompt:=st.chat_input():
    st.session_state.messages.append({'role':'user','content':prompt})
    st.chat_message('user').write(prompt)
    
    config={"configurable":{"thread_id":"thread_1"}}
    with st.chat_message('assistant'):
        answer=agent_executor.invoke({"messages":st.session_state.messages},config=config)["messages"][-1].content
        st.write(answer)
        st.session_state.messages.append({"role":"assistant","content":answer})
        
    
    


    

