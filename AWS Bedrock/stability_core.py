from PIL import Image
import json
import boto3
import base64
import io

bedrock=boto3.client(service_name='bedrock-runtime',region_name='us-west-2')

prompt="Generate a Moana Image on a boat from the animated Moana Movie"

native_request={
    "prompt":prompt
}

request=json.dumps(native_request)

response=bedrock.invoke_model(
    body=request,
    modelId='stability.stable-image-core-v1:1'
)
output_body = json.loads(response["body"].read().decode("utf-8"))
base64_output_image = output_body["images"][0]
image_data = base64.b64decode(base64_output_image)
image = Image.open(io.BytesIO(image_data))
image.save("image.png")