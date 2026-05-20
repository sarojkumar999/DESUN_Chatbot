# __import__('pysqlite3')

# import sys
# sys.modules['sqlite3'] = sys.modules.pop('pysqlite3')

# Standard library
import base64
from io import BytesIO
import json
import os
import shutil
import tempfile
import uuid

# Third-party libraries
import pandas as pd
import requests
from flask import Flask, jsonify, request, render_template
from flask_cors import CORS
from PyPDF2 import PdfReader
from azure.storage.blob import BlobClient, BlobServiceClient, ContainerClient

# OpenAI
from openai import OpenAI

# LangChain core
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import create_retriever_tool

# LangChain community
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_community.document_loaders.merge import MergedDataLoader
from langchain_community.vectorstores import Chroma

# LangChain OpenAI
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

# LangChain text splitters
from langchain_text_splitters import RecursiveCharacterTextSplitter

# LangGraph
from langgraph.checkpoint.memory import InMemorySaver, MemorySaver
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import create_react_agent

# LangGraph extensions
from langgraph_supervisor import create_supervisor
from langgraph_swarm import create_handoff_tool, create_swarm


os.environ["OPENAI_API_KEY"] = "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"

app = Flask(__name__)
CORS(app)

'''client = OpenAI(
  base_url = "https://integrate.api.nvidia.com/v1",
  api_key = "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"
)'''

'''@app.route("/chat")
def generate():
    #model="nvidia/nemotron-4-340b-instruct",
    model="meta/llama3-70b-instruct"
    body=json.loads(request.data)
    txt=body['text']
    prompt="""You are an assistant. Understand the context and answer.{}"""
    prompt=prompt.format(txt)
    completion = client.chat.completions.create(model=model,messages=[{"role":"user","content":prompt}],max_tokens=2048,stream=True)
    generated=""
    for chunk in completion:
      if chunk.choices[0].delta.content is not None:
       generated+=" "+chunk.choices[0].delta.content

    return jsonify({"Generated_text":generated})'''

#def pdf_data(uri:str)-> str:
def pdf_data(data:bytes)-> str:
    """This tool takes a pdf and return the text extracted from it."""
    #loader=PyPDFLoader(os.path.abspath(uri))
    #data=loader.load()
    reader=PdfReader(data)
    #all_data='\n\n'.join(d.page_content for d in data)
    #shutil.rmtree(uri.split("/")[0])
    all_data='\n\n'.join(d.extract_text() for d in reader.pages)
    return all_data

checkpointer=InMemorySaver()

llm=ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0,
    max_tokens=8192
)

emb=OpenAIEmbeddings()
db=Chroma(persist_directory="./db", embedding_function=emb)
retriever=db.as_retriever()
ret_tool=create_retriever_tool(retriever=retriever,name="disease_search",description="Use this tool for finding anything related to diseases.")

transfer_to_chatbot = create_handoff_tool(
    agent_name="chatbot_agent",
    description="Transfer user to the chatbot_agent.",
)

transfer_to_report = create_handoff_tool(
    agent_name="report_agent",
    description="Transfer user to the report_agent.",
)

agent1=create_react_agent(
    model=llm,
    tools=[ret_tool],
    checkpointer=checkpointer,
    prompt="""
      You are a medical expert having experience in understanding of various diseases and can
      guide patients in finding the most appropriate deparment in the hospital where they can visit for treatment.
      If the user greets you should greet with "Welcome to Desun Hospital. How can I assist you today? Are you experiencing any health issues or do you need expert guidance?"
      Use the disease_search tool for providing the best possible answer.
      If there are multiple departments where the patient can visit then list all of them in the order of the closest match.
      The return result should first have the department suggestion and then asking for user choice.
      Along with the department suggestion also ask if the patient wants to book an appointment with the doctors available in the department in the hospital.
    """
    ,
    name="chatbot_agent"
)

agent2=create_react_agent(
    model=llm,
    #tools=[pdf_data],
    tools=[],
    checkpointer=checkpointer,
    prompt="""
      You are a medical expert having experience in understanding of various diseases and can guide patients in finding the most appropriate treatment.
      You will be provided with a pdf data of a medical report whose content you have to analyze and suggest some measures to the patient
      which they can follow.
      Always translate the result in Bengali.
    """
    ,
    name="report_agent"
)

team=create_supervisor(
    model=llm,
    agents=[agent1,agent2],
    prompt="""
         You are a hospital supervisor who is the responsible for managing the whole hospital administration.
         You manage a team of two agents such as chatbot_agent and report_agent.
         Every agent is expert in their areas of specialization.
         Functions of each agent:-
         1)chatbot_agent:- reponsible for guiding patients in finding the best possible medical department/departments
           where they can visit for treatment.
         2)report_agent:- responsible for analyzing a medical report in pdf format and returning the result in Bengali language.
         All the user queries pass through you and you have to decide whether you need to pass the query to any of the 
         agents or you yourself can answer the query though it is always advisable that if expert agents are already
         available for a query match it would be wise to utilize them properly for the best results. If you are using any of the expert
         agents for the query pass the query as it is and the result that you get from the agents should be returned to the
         user unchanged. If the query is answered by any agent always treat the query<->response cycle your own as if you are talking to the user.
         But before sending the result, if any agent is used always verify whether the agent response correctly corresponds
         to what they they are expected to do given above under the functions of each agent. 
         The user interaction between user should be like a medical professional which means any query which does not belong to medical field should be rejected with a message "Out of my scope"  
        """
).compile(checkpointer=checkpointer)

'''team=create_swarm(
   agents=[agent1,agent2],
   default_active_agent="chatbot_agent"
).compile(checkpointer=checkpointer)'''


@app.route("/")
def home():
    return render_template("index.html")

@app.route("/report_analyze")
def report_analyze():
    return render_template("report_analyzer.html")

@app.route("/doc")
def doc():
   df=pd.read_csv("https://mkgdls.blob.core.windows.net/raw-data/GenAI_Test/doctors.csv")
   return df.to_json(orient="records")

@app.route("/chat",methods=['POST'])
def chat():
   data=json.loads(request.data)
   id=data['id']
   msg=data['message']
   pdf_data=data['pdf_data']
   config={"configurable":{"thread_id":id}}
   '''output=agent.invoke(
       {"messages":msg},
       config
   )'''
   if pdf_data==None:
      output=team.invoke(
       {"messages":msg},
       config
   )
   else:
     decoded=base64.b64decode(pdf_data)
     bs=BytesIO(decoded)
     reader=PdfReader(bs)
     all_data='\n\n'.join(d.extract_text() for d in reader.pages)
     '''fl_pth="temp_"+str(uuid.uuid1())
     if os.path.exists(fl_pth)==False:
       os.mkdir(fl_pth)
     ps=open(fl_pth+"/"+"temp.pdf","wb")
     ps.write(decoded)
     ps.close()
     if len(msg)==0:
        msg="Analyze the medical report"
     msg=msg+" at uri:{}"
     output=team.invoke(
       {"messages":msg.format(fl_pth+"/"+"temp.pdf")},
       config
   )'''
     ms="""
       {}
       {} 
""".format(msg,all_data)
     output=team.invoke(
       {"messages":ms},
       config
   )      
   return {"result":output['messages'][-1].content}

@app.route("/agfirst",methods=['GET','POST'])
def agfirst():
  try:
   if request.method=='GET':
      res=requests.get("https://mkgdls.blob.core.windows.net/raw-data/News_Analytics_AGF/chain_js.json")
      return {'Msg':'','Data':res.json(),"Success":True}
   data=json.loads(request.data)
   chain_id=data['Chain_ID']
   is_customer=data['is_customer']
   sect=data['sector']
   if is_customer==False:
     nm=chain_id.split("_")[0]
     df=pd.read_csv("https://mkgdls.blob.core.windows.net/raw-data/News_Analytics_AGF/Chain_details/"+nm+"_Chain_Details.csv")
     dff=df[df['Chain_ID']==chain_id]
     #print(dff)
     if len(dff)==0:
        return {'Msg':'',"Data":{},"Success":True}
     else:
        return {'Msg':'',"Data":json.loads(dff.to_json(orient="records")),"Success":True}
   else:
      blob_cc=BlobClient.from_connection_string('DefaultEndpointsProtocol=https;AccountName=mkgdls;AccountKey=5Y6W8p1swsgiQMKDXSP3Soc4QjRqK/zcEgHdIGDzrAM9R0z4rAjHBnlQ+mrAozMKd3CYhF1gYOS6op/iGV2u8Q==;EndpointSuffix=core.windows.net','raw-data/News_Analytics_AGF/Customer_Data/',chain_id+"_"+sect+"_Customer_Profiles.csv")
      if blob_cc.exists()==False:
         return jsonify({'Msg':'Page does not exist.',"Data":{},'Success':True})
      df=pd.read_csv("https://mkgdls.blob.core.windows.net/raw-data/News_Analytics_AGF/Customer_Data/"+chain_id+"_"+sect+"_Customer_Profiles.csv")
      return {'Msg':'',"Data":json.loads(df.to_json(orient="records")),"Success":True}  
  except Exception as e:
      print(e)
      return {"Data":{},'Msg':str(e),"Success":False} 

if __name__=="__main__":
    app.run(host="0.0.0.0")