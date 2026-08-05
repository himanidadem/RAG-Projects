import json
import boto3
import botocore.config


def blog_generator():
    bedrock=boto3.client('bedrock-runtime',region_name='us-west-2')
    
def s3_blog(key,bucket,blog):
    


def lambda_handler(event, context):
    # TODO implement
    return {
        'statusCode': 200,
        'body': json.dumps('Hello from Lambda!')
    }