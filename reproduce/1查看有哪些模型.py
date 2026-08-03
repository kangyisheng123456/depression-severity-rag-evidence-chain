# API keys removed before publishing. Add your own API key locally or use environment variables.
from openai import OpenAI
import pandas as pd
from datetime import datetime


# ==========================
# API
# ==========================

API_KEY =     "YOUR_API_KEY_HERE"

client = OpenAI(
    api_key=API_KEY,
    base_url="https://aicvw.com/v1"
)


# ==========================
# 获取模型
# ==========================

models = client.models.list()


model_list = []


for m in models.data:

    model_list.append(
        {
            "model": m.id,
            "created": getattr(
                m,
                "created",
                ""
            ),
            "owned_by": getattr(
                m,
                "owned_by",
                ""
            ),

            # 价格后面填写
            "input_price_1M_token": "",
            "output_price_1M_token": "",

        }
    )


df = pd.DataFrame(
    model_list
)


# ==========================
# 保存Excel
# ==========================

output = (
    "aicvw_models_"
    +
    datetime.now().strftime("%Y%m%d_%H%M")
    +
    ".xlsx"
)


df.to_excel(
    output,
    index=False
)


print(
    "完成:",
    output
)


print(
    "模型数量:",
    len(df)
)