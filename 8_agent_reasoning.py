import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from neo4j import GraphDatabase

# ==========================================
# 1. 配置与初始化
# ==========================================
load_dotenv()

# ⚠️ 必须与 Step 6 使用完全相同的模型，否则向量库无法读取
MODEL_NAME = "BAAI/bge-small-en-v1.5"
VECTOR_STORE_PATH = "faiss_index"

# Neo4j 配置
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_AUTH = (os.getenv("NEO4J_USER", "neo4j"), os.getenv("NEO4J_PASSWORD", "your_password"))

print(f"⚙️  正在加载 Embedding 模型: {MODEL_NAME}...")
embeddings = HuggingFaceEmbeddings(
    model_name=MODEL_NAME,
    model_kwargs={'device': 'cpu'},
    encode_kwargs={'normalize_embeddings': True}
)


class FinSightAgent:
    def __init__(self):
        # 1. 加载向量数据库 (Vector)
        if os.path.exists(VECTOR_STORE_PATH):
            self.vector_store = FAISS.load_local(
                VECTOR_STORE_PATH,
                embeddings,
                allow_dangerous_deserialization=True
            )
        else:
            raise FileNotFoundError(f"❌ 找不到向量库 {VECTOR_STORE_PATH}，请先运行 Step 6。")

        # 2. 连接图数据库 (Graph)
        self.driver = GraphDatabase.driver(NEO4J_URI, auth=NEO4J_AUTH)

        # 3. 初始化推理大脑 (DeepSeek)
        # 这里的 temperature 设为 0.3，让它在严谨中带有一点总结能力
        self.llm = ChatOpenAI(
            model="deepseek-chat",
            openai_api_key=os.getenv("DEEPSEEK_API_KEY"),
            openai_api_base="https://api.deepseek.com",
            temperature=0.3
        )

    def close(self):
        self.driver.close()

    def retrieve_context(self, query):
        """
        执行混合检索：同时获取 Micro (Vector) 和 Macro (Graph) 信息
        """
        print(f"   🕵️‍♂️ [Retrieval] 正在执行混合检索...")

        # --- A. 向量检索 (找细节) ---
        vec_docs = self.vector_store.similarity_search(query, k=4)
        vec_text = "\n".join([f"- {d.page_content[:300]}..." for d in vec_docs])

        # --- B. 图谱检索 (找宏观摘要) ---
        graph_text = ""
        with self.driver.session() as session:
            # 这里的逻辑是：查找包含 Query 关键词的社区摘要
            # 实际生产中，这里应该用 "Vector Search on Summaries"
            # 但为了演示方便，我们用简单的关键词匹配
            res = session.run("""
                MATCH (c:Community)
                WHERE c.summary CONTAINS '风险' OR c.summary CONTAINS '业务' 
                   OR c.summary CONTAINS 'Stock' OR c.summary CONTAINS 'Goldman'
                RETURN c.summary as summary LIMIT 3
            """)
            summaries = [r["summary"] for r in res]
            if summaries:
                graph_text = "\n".join([f"- {s}" for s in summaries])
            else:
                graph_text = "未找到直接相关的社区摘要。"

        return vec_text, graph_text

    def reason_and_answer(self, query):
        print(f"\n🧠 [System 2] 推理启动: {query}")

        # 1. 获取上下文
        vec_context, graph_context = self.retrieve_context(query)

        # 2. 构建 Prompt (提示词工程)
        # 我们明确区分了“微观证据”和“宏观背景”，要求模型结合两者
        prompt = f"""
        你是一个专业的金融合规智能助手 (FinSight)。

        用户正在询问关于高盛 (Goldman Sachs) 的问题。你需要根据以下两类检索结果来回答。

        ### 🔍 来源 1：文档细节片段 (Vector Search)
        {vec_context}

        ### 🌍 来源 2：宏观社区摘要 (GraphRAG Knowledge)
        {graph_context}

        ### 用户问题
        {query}

        ### 回答要求
        1. **综合分析**：结合“文档细节”（具体的风险条款）和“宏观摘要”（公司整体业务背景）来回答。
        2. **结构清晰**：使用 Markdown 列表分点阐述。
        3. **语言**：虽然上下文包含中文，请**用英文**回答用户的问题（因为用户问的是英文）。
        4. **引用意识**：在回答中简要提及信息是来自具体的“text fragments”还是整体的“community summary”。

        请生成回答：
        """

        # 3. 调用 DeepSeek 生成答案
        print("   ⏳ DeepSeek 正在思考...")
        response = self.llm.invoke(prompt)

        print("\n" + "=" * 60)
        print("✅ FinSight 最终回答 (Final Answer):")
        print("=" * 60)
        print(response.content)


if __name__ == "__main__":
    agent = FinSightAgent()
    try:
        # 测试：这是一个非常典型的问题，需要宏观背景（高盛是干嘛的）+ 微观细节（有哪些具体风险）
        question = "What are the main risks and business activities of Goldman Sachs mentioned in the text?"
        agent.reason_and_answer(question)
    finally:
        agent.close()