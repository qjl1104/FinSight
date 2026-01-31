import os
import pandas as pd
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
# 我们不再直接使用 app.py 的简单检索，而是定义一个增强版
from app import load_resources, generate_answer

load_dotenv()

# 初始化裁判 LLM
judge_llm = ChatOpenAI(
    model="deepseek-chat",
    openai_api_key=os.getenv("DEEPSEEK_API_KEY"),
    openai_api_base="https://api.deepseek.com",
    temperature=0
)

# 1. 定义测评集 (Benchmark)
TEST_CASES = [
    {
        "question": "What is the primary business of Goldman Sachs?",
        "expected_keywords": ["Investment Banking", "Securities", "Asset Management"]
    },
    {
        "question": "What are the specific risks mentioned regarding 'collateral'?",
        "expected_keywords": ["uncertainties", "market volatility", "exposure"]
    },
    {
        "question": "Which stock exchange is the common stock listed on?",
        "expected_keywords": ["New York Stock Exchange", "NYSE"]
    }
]


# ==========================================
# 🆕 增强版混合检索逻辑 (Advanced Hybrid Search)
# ==========================================
def extract_keywords(query):
    """
    简单的关键词提取：去除停用词，保留有意义的名词
    (生产环境通常使用 KeyBERT 或 NLTK)
    """
    stopwords = {"what", "is", "the", "of", "are", "which", "on", "in", "to", "and", "a", "an"}

    # 1. 数据清洗：将常见标点符号替换为空格，防止提取出带引号的词 (如 "'collateral'")
    clean_query = query
    for char in "?!.,'\"":
        clean_query = clean_query.replace(char, " ")

    words = clean_query.split()
    # 过滤停用词并转小写
    keywords = [w for w in words if w.lower() not in stopwords]
    return keywords


def advanced_hybrid_search(query):
    """
    优化后的检索策略：
    1. 向量检索：保持不变
    2. 图谱检索：使用提取的关键词进行多路召回
    """
    # 加载全局资源 (假设 app.py 已经加载了这些)
    # 为了脚本独立运行，这里重新获取引用
    import app
    # 确保资源已加载
    if not hasattr(app, 'vector_store'):
        app.vector_store, app.driver, app.llm = app.load_resources()

    driver = app.driver
    vector_store = app.vector_store

    # 1. 向量检索
    vec_docs = vector_store.similarity_search(query, k=3)

    # 2. 图谱检索 (增强版)
    graph_summaries = []

    # 提取关键词 (例如: "Which stock exchange..." -> ['stock', 'exchange', 'listed'])
    keywords = extract_keywords(query)
    print(f"   🔍 提取关键词: {keywords}")

    with driver.session() as session:
        # A. 查摘要 (Macro)
        # 只要摘要包含任意一个关键词，就召回
        # 修改为参数化查询，避免语法错误
        if keywords:
            # 使用 Cypher 的 ANY() 函数和参数列表，不再拼接字符串
            query_cypher = """
                MATCH (c:Community)
                WHERE any(kw IN $kws WHERE c.summary CONTAINS kw) OR c.summary CONTAINS 'Goldman'
                RETURN c.summary as summary LIMIT 3
            """
            res_sum = session.run(query_cypher, kws=keywords)
            graph_summaries = [r["summary"] for r in res_sum]

        # B. 查三元组 (Micro - Explicit Knowledge)
        # 这就是解决 "New York Stock Exchange" 问题的关键
        # 我们查找名字中包含关键词的实体，以及它的邻居
        graph_triplets = []
        if keywords:
            # 取前两个关键词进行实体匹配
            for kw in keywords[:2]:
                res_trip = session.run("""
                    MATCH (e:Entity)-[r]-(t:Entity)
                    WHERE toLower(e.name) CONTAINS toLower($kw) 
                    RETURN e.name, type(r) as rel, t.name LIMIT 5
                """, kw=kw.lower())
                for r in res_trip:
                    graph_triplets.append(f"{r['e.name']} --[{r['rel']}]--> {r['t.name']}")

        # 将三元组也加入到 Summaries 列表中，作为一种特殊的"结构化摘要"喂给模型
        if graph_triplets:
            triplet_text = "Knowledge Graph Triplets:\n" + "\n".join(graph_triplets)
            graph_summaries.append(triplet_text)

    return vec_docs, graph_summaries, None


def evaluate_answer(question, answer, keywords):
    """让 LLM 给回答打分"""
    prompt = f"""
    你是一个严格的考官。

    问题: {question}
    标准答案关键词: {keywords}

    考生的回答: {answer}

    请评分 (1-5分):
    - 5分: 完美涵盖所有关键词，逻辑清晰。
    - 3分: 涵盖部分关键词。
    - 1分: 完全错误或产生幻觉。

    请只输出一个数字（例如: 4）。
    """
    try:
        score = judge_llm.invoke(prompt).content.strip()
        # 提取数字
        import re
        match = re.search(r'\d', score)
        return int(match.group()) if match else 0
    except:
        return 0


def run_benchmark():
    print("🚀 开始运行 FinBench 自动化评测 (v2.0 Optimized)...")

    # 加载系统资源
    try:
        # 确保 app.py 的资源被加载
        import app
        if not hasattr(app, 'vector_store') or app.vector_store is None:
            app.vector_store, app.driver, app.llm = load_resources()
    except Exception as e:
        print(f"资源加载跳过: {e}")

    results = []

    for case in TEST_CASES:
        q = case["question"]
        print(f"\n🧪 测试问题: {q}")

        # 1. 运行系统生成回答 (使用增强版检索)
        vec_docs, graph_summaries, _ = advanced_hybrid_search(q)
        answer = generate_answer(q, vec_docs, graph_summaries)

        # 2. 裁判打分
        score = evaluate_answer(q, answer, case["expected_keywords"])
        print(f"   🤖 系统回答: {answer[:50]}...")
        print(f"   🏆 评分: {score}/5")

        results.append({"Question": q, "Score": score})

    # 计算平均分
    df = pd.DataFrame(results)
    avg_score = df["Score"].mean()
    print("\n" + "=" * 30)
    print(f"📊 最终测评结果 (FinBench)")
    print("=" * 30)
    print(df)
    print(f"\n✅ 平均得分: {avg_score:.1f} / 5.0")

    if avg_score > 4.0:
        print("✨ 结论: 系统达到白皮书 v2.0 的交付标准！")
    else:
        print("⚠️ 结论: 需进一步优化检索策略。")


if __name__ == "__main__":
    run_benchmark()