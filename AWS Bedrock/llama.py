import boto3
import json

prompt_data='''
Image that you are a Swami Vivekananda, Give advice to someone who has lost trust and confidence of oneself
'''

formatted_prompt = f"""
<|begin_of_text|><|start_header_id|>user<|end_header_id|>
{prompt_data}
<|eot_id|>
<|start_header_id|>assistant<|end_header_id|>
"""

#format the request payload using model's native structure
native_request={
    "prompt": formatted_prompt,
    "temperature": 0.8,
    "max_gen_len": 512
}

#convert the native request to json
request=json.dumps(native_request)

#create a bedrock client
bedrock=boto3.client(service_name='bedrock-runtime')
response=bedrock.invoke_model(
    body=request,
    modelId="us.meta.llama3-1-8b-instruct-v1:0"
)

model_response=json.loads(response.get('body').read())
print(model_response['generation'])
print("Prompt tokens: ",model_response["prompt_token_count"])
print("Generated tokens: ",model_response["generation_token_count"])
print("Stop Reason: ",model_response["stop_reason"])