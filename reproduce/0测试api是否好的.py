# API keys removed before publishing. Add your own API key locally or use environment variables.
"""
test_api.py - 简单测试API是否可用
"""

from openai import OpenAI
import time

# ===== API配置 =====
# API_KEYS = [
#     "YOUR_API_KEY_HERE",
#     "YOUR_API_KEY_HERE",
#    # "YOUR_API_KEY_HERE",
#    # "YOUR_API_KEY_HERE",#失败
#     "YOUR_API_KEY_HERE",
#     "YOUR_API_KEY_HERE",
#     "YOUR_API_KEY_HERE",
#     "YOUR_API_KEY_HERE",
#     "YOUR_API_KEY_HERE",
# ]

API_KEYS = [
    "YOUR_API_KEY_HERE",
    "YOUR_API_KEY_HERE",

    "YOUR_API_KEY_HERE",
    "YOUR_API_KEY_HERE",
    "YOUR_API_KEY_HERE",
    "YOUR_API_KEY_HERE",

    "YOUR_API_KEY_HERE",
    "YOUR_API_KEY_HERE",
    "YOUR_API_KEY_HERE",
    "YOUR_API_KEY_HERE",

    "YOUR_API_KEY_HERE",
    "YOUR_API_KEY_HERE",
    "YOUR_API_KEY_HERE",
    "YOUR_API_KEY_HERE",

    "YOUR_API_KEY_HERE",
    "YOUR_API_KEY_HERE",
    "YOUR_API_KEY_HERE",
    "YOUR_API_KEY_HERE",
    "YOUR_API_KEY_HERE",
    "YOUR_API_KEY_HERE",
]



BASE_URL = "https://aicvw.com/v1"
MODEL_NAME = "gpt-5.6-luna"  # 可以改成 gpt-4, glm-4 等 gpt-4o-mini  gpt-3.5-turbo "deepseek-v4-flash"




def test_single_key(api_key, model=MODEL_NAME):
    """
    测试单个API密钥
    """
    print(f"\n🔑 测试密钥: {api_key[:20]}...")

    try:
        # 创建客户端
        client = OpenAI(
            api_key=api_key,
            base_url=BASE_URL,
            timeout=30.0
        )

        # 发送测试请求
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "user", "content": "你好，请用一句话介绍你自己。"}
            ],
            temperature=0.7,
            max_tokens=50,
        )

        # 获取回复
        content = response.choices[0].message.content
        print(f"✅ 成功！")
        print(f"📝 回复: {content}")
        print(f"📊 使用模型: {model}")
        print(f"📊 Token使用: {response.usage}")

        return True, content

    except Exception as e:
        error_msg = str(e)
        print(f"❌ 失败: {error_msg[:100]}")
        return False, error_msg


def test_all_keys():
    """
    测试所有API密钥
    """
    print("=" * 60)
    print("🚀 开始测试所有API密钥")
    print("=" * 60)

    working_keys = []
    failed_keys = []

    for i, key in enumerate(API_KEYS, 1):
        print(f"\n[{i}/{len(API_KEYS)}] ", end="")
        success, result = test_single_key(key)

        if success:
            working_keys.append(key)
        else:
            failed_keys.append(key)

        # 避免请求过快
        if i < len(API_KEYS):
            time.sleep(0.5)

    # 输出总结
    print("\n" + "=" * 60)
    print("📊 测试完成!")
    print("=" * 60)
    print(f"✅ 可用密钥: {len(working_keys)} 个")
    print(f"❌ 失败密钥: {len(failed_keys)} 个")

    if working_keys:
        print(f"\n✅ 第一个可用密钥: {working_keys[0][:20]}...")
        print(f"💡 你可以使用这个密钥")
    else:
        print("\n❌ 没有找到可用的API密钥！")

    return working_keys, failed_keys


def test_different_models():
    """
    测试不同模型是否可用
    """
    print("\n" + "=" * 60)
    print("🔍 测试不同模型")
    print("=" * 60)

    models_to_test = [
        "gpt-3.5-turbo",
        "gpt-4",
        "glm-4",
        "deepseek-chat",
        "qwen-turbo",
    ]

    # 使用第一个密钥测试
    if not API_KEYS:
        print("❌ 没有API密钥")
        return

    test_key = API_KEYS[0]
    print(f"\n使用密钥: {test_key[:20]}...")

    working_models = []

    for model in models_to_test:
        print(f"\n📝 测试模型: {model}")
        try:
            client = OpenAI(
                api_key=test_key,
                base_url=BASE_URL,
                timeout=30.0
            )

            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": "Hi"}],
                max_tokens=5,
                temperature=0.7,
            )

            print(f"✅ 模型 {model} 可用")
            working_models.append(model)

        except Exception as e:
            print(f"❌ 模型 {model} 不可用: {str(e)[:50]}")

    print("\n" + "=" * 60)
    print("📊 模型测试结果")
    print("=" * 60)
    if working_models:
        print(f"✅ 可用模型: {working_models}")
    else:
        print("❌ 没有可用的模型")

    return working_models


def quick_test():
    """
    快速测试（只测试第一个密钥）
    """
    print("=" * 60)
    print("🔍 快速API测试")
    print("=" * 60)

    if not API_KEYS:
        print("❌ 没有配置API密钥")
        return False

    print(f"\n使用密钥: {API_KEYS[0][:20]}...")
    print(f"API地址: {BASE_URL}")
    print(f"模型: {MODEL_NAME}")
    print("-" * 60)

    # 测试
    success, result = test_single_key(API_KEYS[0])

    if success:
        print("\n" + "=" * 60)
        print("✅ API测试通过！可以正常使用")
        print("=" * 60)
        return True
    else:
        print("\n" + "=" * 60)
        print("❌ API测试失败，请检查网络或密钥")
        print("=" * 60)
        return False


if __name__ == "__main__":
    print("\n请选择测试模式:")
    print("1. 快速测试（仅测试第一个密钥）")
    print("2. 测试所有密钥")
    print("3. 测试不同模型")
    print("4. 全部测试")

    choice = input("\n请输入选择 (1/2/3/4，直接回车默认选择1): ").strip()

    if choice == "2":
        test_all_keys()
    elif choice == "3":
        test_different_models()
    elif choice == "4":
        print("\n开始全部测试...")
        print("\n【第一部分：快速测试】")
        quick_test()
        print("\n【第二部分：测试所有密钥】")
        test_all_keys()
        print("\n【第三部分：测试不同模型】")
        test_different_models()
    else:
        quick_test()