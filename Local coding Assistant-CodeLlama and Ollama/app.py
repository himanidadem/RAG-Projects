import gradio
import requests
import json

url="http://localhost:11434/api/generate"
headers={

    'Content-Type':'application/json'
}

history=[]

def generate_response(prompt):
    history.append(prompt)
    final_prompt=' '.join(history)

    data={
        "model":"CodeyDude",
        "prompt":final_prompt,
        "stream":False
    }
    response=requests.post(url,headers=headers,data=json.dumps(data))
    if response.status_code==200:
        data=json.loads(response.text)
        print(data)
        return data['response']
    else:
        print(f"FACED UNEXPECTED ERROR: {response.text}")

interface=gradio.Interface(
    fn=generate_response,
    inputs=gradio.Textbox(label="Enter the coding question"),
    outputs="text"
)
interface.launch()

