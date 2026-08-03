# API keys removed before publishing. Add your own API key locally or use environment variables.
import openai
import os

# 设置代理（根据你的代理软件调整端口）
os.environ['HTTP_PROXY'] = 'http://127.0.0.1:7890'  # Clash/V2Ray默认端口
os.environ['HTTPS_PROXY'] = 'http://127.0.0.1:7890'

# 或者在创建客户端时指定
client = openai.OpenAI(
    api_key='YOUR_API_KEY_HERE',
    base_url="https://aicvw.com/v1",
    timeout=60.0,
    http_client=openai.DefaultHttpxClient(
        proxies="http://127.0.0.1:7890",
        timeout=60.0
    )
)