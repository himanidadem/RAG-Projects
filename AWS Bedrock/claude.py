from langchain_aws import ChatBedrock

llm=ChatBedrock(model="us.meta.llama3-1-8b-instruct-v1:0")
response=llm.invoke("Image that you are a Swami Vivekananda, Give advice to someone who has lost trust and confidence of oneself")

print(response.content)
