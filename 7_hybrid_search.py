import os
from dotenv import load_dotenv
# ✅ 改用 HuggingFace
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_community.vectorstores import FAISS
from neo4j import GraphDatabase

# ==========================================
# 配置与初始化
# ==========================================
load_dotenv()

# 1. 向量数据库连接 (必须与 Step 6 保持一致)
MODEL_NAME = "BAAI/bge-small-en-v1.5"
VECTOR_STORE_PATH = "faiss_index"

print(f"⚙️  加载本地 Embedding 模型: {MODEL_NAME}...")
embeddings = HuggingFaceEmbeddings(
    model_name=MODEL_NAME,
    model_kwargs={'device': 'cpu'},
    encode_kwargs={'normalize_embeddings': True}
)

# 2. 图数据库连接
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_AUTH = (os.getenv("NEO4J_USER", "neo4j"), os.getenv("NEO4J_PASSWORD", "your_password"))

# 3. LLM (仅用于对话和实体提取，这里继续用 DeepSeek)
llm = ChatOpenAI(
    model="deepseek-chat",
    openai_api_key=os.getenv("DEEPSEEK_API_KEY"),
    openai_api_base="https://api.deepseek.com",
    temperature=0
)


class HybridRetriever:
    def __init__(self):
        # 加载 FAISS
        if os.path.exists(VECTOR_STORE_PATH):
            self.vector_store = FAISS.load_local(
                VECTOR_STORE_PATH,
                embeddings,
                allow_dangerous_deserialization=True
            )
        else:
            raise FileNotFoundError(f"❌ 找不到向量库 {VECTOR_STORE_PATH}，请先运行 Step 6。")

        # 连接 Neo4j
        self.driver = GraphDatabase.driver(NEO4J_URI, auth=NEO4J_AUTH)

    def close(self):
        self.driver.close()

    def vector_search(self, query, k=3):
        """路数 1: 向量检索"""
        print(f"   🔎 [Vector] 正在检索相似片段...")
        docs = self.vector_store.similarity_search(query, k=k)
        return [f"【文档片段】{d.page_content[:200]}..." for d in docs]

    def graph_search(self, query):
        """路数 2: 图谱检索"""
        print(f"   🕸️ [Graph] 正在检索图谱知识...")
        results = []
        with self.driver.session() as session:
            # 简化版：检索相关社区摘要
            # 这里的关键词匹配只是演示，实际可以用 LLM 提取 query 里的关键词
            summary_query = """
                MATCH (c:Community)
                WHERE c.summary CONTAINS 'Risk' OR c.summary CONTAINS 'Stock' OR c.summary CONTAINS 'Goldman'
                RETURN c.summary as summary LIMIT 2
            """
            summ_res = session.run(summary_query)
            for record in summ_res:
                results.append(f"【社区全景摘要】{record['summary']}")

            # 检索实体关系
            entity_query = """
                MATCH (e:Entity)
                WHERE toLower($q) CONTAINS toLower(e.name)
                MATCH (e)-[r]-(neighbor)
                RETURN e.name, type(r) as rel, neighbor.name as target LIMIT 5
            """
            ent_res = session.run(entity_query, q=query)
            for record in ent_res:
                results.append(f"【图谱三元组】{record['e.name']} --[{record['rel']}]--> {record['target']}")

        return results

    def hybrid_search(self, query):
        print(f"\n🚀 用户提问: {query}")

        # 1. 向量检索
        vec_results = self.vector_search(query, k=3)

        # 2. 图谱检索
        graph_results = self.graph_search(query)

        # 3. 合并结果
        combined = vec_results + graph_results

        print("\n✅ --- 检索结果预览 (Top 5) ---")
        for i, res in enumerate(combined[:5]):
            print(f"{i + 1}. {res}")

        return combined


if __name__ == "__main__":
    retriever = HybridRetriever()
    try:
        retriever.hybrid_search("What are the main risks mentioned in the document?")
    finally:
        retriever.close()