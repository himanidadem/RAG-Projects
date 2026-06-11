from langgraph.checkpoint.memory import InMemorySaver
from langchain.agents import create_agent
from langchain_groq import ChatGroq
import streamlit as st
from langchain_community.utilities import WikipediaAPIWrapper
from langchain_community.tools import WikipediaQueryRun
from langchain_experimental.tools import PythonREPLTool
import os


# App Interface
st.set_page_config(page_title="Maths Solver using PythonREPL Tool",page_icon="🧮")
st.title("Math Problem Solver")

#Check if api key is present
groq_api_key=st.sidebar.text_input(label="Groq API Key",type="password")
if not groq_api_key.strip():
    st.info("Please add Groq API Key")
    st.stop()
#set enviroment veriable
os.environ["GROQ_API_KEY"]=groq_api_key

#Create tools
wiki_wrapper=WikipediaAPIWrapper(top_k_results=3,doc_content_chars_max=2000)
wiki_tool=WikipediaQueryRun(api_wrapper=wiki_wrapper)

python_tool=PythonREPLTool()

#create agent
@st.cache_resource
def build_agent():
    return create_agent(
        tools=[wiki_tool,python_tool],
        checkpointer=InMemorySaver(),
        model=("groq:meta-llama/llama-4-scout-17b-16e-instruct"),
        system_prompt="""
        You are a math problem solver. Use the tools to answer the question.
        """
    )
agent=build_agent()
#Initialize chat messages and display
if "chat_history" not in st.session_state:
    st.session_state.chat_history=[
        {"role":"assistant","content":"Hi, I'm a math problem solver. How can I help you today?"}
    ]

for msg in st.session_state.chat_history:
    st.chat_message(msg["role"]).write(msg["content"])


#get prompt 
prompt=st.chat_input("Enter your question")
if prompt:
    with st.spinner("Generating your response..."):
        st.session_state.chat_history.append({"role":"user","content":prompt})
        st.chat_message("user").write(prompt)

        #invoke the agent
        result=agent.invoke({"messages":{'role':'user','content':prompt}},config={'configurable':{'thread_id':'user1'}})["messages"][-1].content

        with st.chat_message("assistant"):
            st.write(result)
            st.session_state.chat_history.append({"role":"assistant","content":result})
    
#if submit button is clicked, check if prompt is not empty->append, display, invoke, display response
