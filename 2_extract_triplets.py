import os
import json
import re
import time
from dotenv import load_dotenv

# LangChain 相关库
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ==========================================
# 1. 配置与初始化
# ==========================================

# 加载环境变量
load_dotenv()
api_key = os.getenv("DEEPSEEK_API_KEY")

if not api_key:
    print("⚠️ 警告: 未检测到 DEEPSEEK_API_KEY。请确保 .env 文件配置正确。")

# 初始化 DeepSeek LLM
llm = ChatOpenAI(
    model="deepseek-chat",  # DeepSeek-V3 模型名称
    openai_api_key=api_key,
    openai_api_base="https://api.deepseek.com",  # DeepSeek 官方 API 地址
    temperature=0.1,  # 低温度保证抽取结果稳定且遵循格式
    max_tokens=4000
)

# ==========================================
# 2. 定义 Prompt 模板
# ==========================================

prompt_template = ChatPromptTemplate.from_messages([
    ("system", """你是一名资深的金融合规专家。你的任务是从文本中提取知识图谱三元组。
请严格输出纯 JSON 格式。"""),
    ("user", """
请从以下金融文本中提取实体和关系。

### 提取规则
1. **实体 (Nodes)**: 提取具体的公司名(如 Goldman Sachs)、监管机构(SEC)、金融工具(Common Stock)、关键条款(Risk Factors)。
2. **关系 (Edges)**: 描述实体之间的动作或归属，使用大写下划线格式，如 "ISSUED_BY", "REGULATED_BY", "HAS_RISK", "LOCATED_IN"。
3. **格式**: 返回一个 JSON 列表，每个元素包含 "head" (主体), "tail" (客体), "type" (关系)。
4. **约束**: 
   - 不要使用代词（如"我们"、"该公司"），请根据上下文替换为具体名称。
   - 如果没有提取到有价值的信息，返回空列表 []。
   - **不要** 输出 Markdown 标记，只输出纯文本 JSON。

### 待处理文本
{text}

### 输出示例
[
  {{"head": "Goldman Sachs Group, Inc.", "tail": "Securities and Exchange Commission", "type": "FILED_WITH"}},
  {{"head": "Common Stock", "tail": "New York Stock Exchange", "type": "LISTED_ON"}}
]
""")
])


# ==========================================
# 3. 辅助函数
# ==========================================

def clean_json_string(content):
    """
    清洗 LLM 返回的字符串，去除 Markdown 代码块标记，提取 JSON 部分。
    """
    content = content.strip()

    # 动态构造 Markdown 标记，防止代码被编辑器截断
    backtick_token = "`"
    marker = backtick_token * 3  # 构造 ```

    if marker in content:
        # 使用正则提取标记之间的内容
        # pattern 匹配：标记开始，可选语言名，换行，内容，标记结束
        pattern = marker + r"(?:\w+)?\n(.*?)" + marker
        match = re.search(pattern, content, re.DOTALL)
        if match:
            return match.group(1).strip()

        # 简单替换兜底
        return content.replace(marker + "json", "").replace(marker, "").strip()

    return content


def load_and_chunk(pdf_path):
    """
    加载 PDF 并按 Token 数量切分
    """
    print(f"📄 正在加载 PDF: {pdf_path}...")
    try:
        loader = PyPDFLoader(pdf_path)
        docs = loader.load()

        # 使用 tiktoken 编码器进行切分
        text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
            chunk_size=600,  # 每个块约 600 token
            chunk_overlap=100  # 重叠 100 token 保持上下文连续
        )
        splits = text_splitter.split_documents(docs)
        print(f"✂️  切分完成，原文档 {len(docs)} 页，切分为 {len(splits)} 个文本块。")
        return splits
    except Exception as e:
        print(f"❌ 加载 PDF 失败: {e}")
        return []


def extract_triplets(chunks, limit=5):
    """
    主抽取逻辑
    :param chunks: 文本块列表
    :param limit: 处理的块数量限制 (测试用)
    """
    print(f"\n🚀 开始使用 DeepSeek 抽取前 {limit} 个块的三元组...")

    results = []
    chain = prompt_template | llm

    # 遍历切片
    for i, chunk in enumerate(chunks[:limit]):
        print(f"Processing Chunk {i + 1}/{limit}...", end="", flush=True)
        start_time = time.time()

        try:
            # 1. 调用 DeepSeek
            response = chain.invoke({"text": chunk.page_content})
            raw_content = response.content

            # 2. 清洗数据
            cleaned_content = clean_json_string(raw_content)

            # 3. 解析 JSON
            triplets = json.loads(cleaned_content)

            elapsed = time.time() - start_time
            print(f" ✅ 耗时 {elapsed:.2f}s | 提取到 {len(triplets)} 条关系")

            # 4. 打印示例并保存
            if triplets:
                # 打印第一条数据作为示例
                first_item = triplets[0]
                print(f"   └─ 示例: {first_item.get('head')} --[{first_item.get('type')}]--> {first_item.get('tail')}")
                results.extend(triplets)
            else:
                print("   ⚠️  未提取到关系 (可能是纯声明文本)")

        except json.JSONDecodeError:
            print(f"\n   ❌ JSON 解析失败。原始内容:\n{raw_content[:200]}...")
        except Exception as e:
            print(f"\n   ❌ API 调用或处理出错: {e}")

    return results


# ==========================================
# 4. 主程序入口
# ==========================================

if __name__ == "__main__":
    # 配置
    PDF_PATH = "ipo-prospectus-gs-pdf-file.pdf"
    OUTPUT_FILE = "deepseek_triplets.json"
    TEST_LIMIT = 5  # 为了省钱，先只跑前5个块。想跑全量设为 len(chunks) 即可

    if not os.path.exists(PDF_PATH):
        print(f"❌ 错误: 找不到文件 {PDF_PATH}，请确保文件在当前目录下。")
    else:
        # 1. 切分文档
        my_chunks = load_and_chunk(PDF_PATH)

        if my_chunks:
            # 2. 执行抽取
            all_triplets = extract_triplets(my_chunks, limit=TEST_LIMIT)

            # 3. 保存结果
            print(f"\n💾 正在保存结果到 {OUTPUT_FILE}...")
            try:
                with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
                    json.dump(all_triplets, f, ensure_ascii=False, indent=2)
                print(f"🎉 成功！共保存 {len(all_triplets)} 条三元组数据。")
                print("接下来，你可以使用这些 JSON 数据导入 Neo4j 图数据库。")
            except Exception as e:
                print(f"❌ 保存文件失败: {e}")