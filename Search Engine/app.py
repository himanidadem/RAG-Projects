from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langchain_community.utilities import WikipediaAPIWrapper
from langchain_community.tools import WikipediaQueryRun,DuckDuckGoSearchRun,DuckDuckGoSearchResults,PubmedQueryRun
from langchain_experimental.tools import PythonREPLTool
import streamlit as st
from langgraph.checkpoint.memory import InMemorySaver
from langchain.agents.middleware import SummarizationMiddleware
import os

api_wrapper=WikipediaAPIWrapper(top_k_results=1,doc_content_chars_max=250)
wiki=WikipediaQueryRun(api_wrapper=api_wrapper)


#Format sidebar
st.sidebar.header("Settings")
api_key=st.sidebar.text_input("Enter your OpenAI API Key:",type="password")
os.environ["OPENAI_API_KEY"] = api_key

#Format chat interface
st.title("Langchain - Chat with Search Tools")
st.write("Tools-used - Wikipedia, DuckDuckGo, Pubmed, PythonREPLTool")

username=st.text_input(label="Username",placeholder="default_user")

if "messages" not in st.session_state:
    st.session_state.messages=[{"role":"assistant","content":"Hi! I am a chatbot who can help you with your queries."}]

for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

prompt=st.chat_input(placeholder="Type your message here...")
if prompt:
    if not api_key:
        st.warning("Please add your Groq API Key in the sidebar to continue.")
        st.stop()
    else:
        st.session_state.messages.append({"role":"user","content":prompt})
        st.chat_message("user").write(prompt)

        llm=ChatOpenAI(model="gpt-4o-mini",api_key=api_key)
        tools=[PubmedQueryRun(),DuckDuckGoSearchRun(),DuckDuckGoSearchResults(),PythonREPLTool()]

        agent=create_agent(
            model=llm,tools=tools,checkpointer=InMemorySaver(),
            middleware=[SummarizationMiddleware(
                model="gpt-4o-mini",
                trigger=("messages",10),
                keep=("messages",3),
                system_prompt="You are a helpful AI Assistant"

            )]
            )
        with st.chat_message("assistant"):
            config={"configurable":{"thread_id":username}}
            answer=agent.invoke({"messages":st.session_state.messages},config=config)["messages"][-1].content
            st.write(answer)
            st.session_state.messages.append({"role":"assistant","content":answer})


        
        

        


