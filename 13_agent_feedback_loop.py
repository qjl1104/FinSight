import os
import time
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from neo4j import GraphDatabase
from sentence_transformers import CrossEncoder

# ==========================================
# 1. 配置与初始化 (自包含，不依赖 app_v2)
# ==========================================
load_dotenv()

MODEL_NAME = "BAAI/bge-small-en-v1.5"
RERANK_MODEL_NAME = "BAAI/bge-reranker-base"
VECTOR_STORE_PATH = "faiss_index"
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_AUTH = (os.getenv("NEO4J_USER", "neo4j"), os.getenv("NEO4J_PASSWORD", "your_password"))

print("⚙️  正在初始化智能体工作流资源...")

try:
    # A. Embedding
    embeddings = HuggingFaceEmbeddings(
        model_name=MODEL_NAME,
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )
    # B. Vector DB
    vector_store = FAISS.load_local(
        VECTOR_STORE_PATH, embeddings, allow_dangerous_deserialization=True
    )
    # C. Graph DB
    driver = GraphDatabase.driver(NEO4J_URI, auth=NEO4J_AUTH)
    # D. LLM
    llm = ChatOpenAI(
        model="deepseek-chat",
        openai_api_key=os.getenv("DEEPSEEK_API_KEY"),
        openai_api_base="https://api.deepseek.com",
        temperature=0.3
    )
    # E. Reranker
    reranker = CrossEncoder(RERANK_MODEL_NAME, device='cpu')

    print("✅ 资源加载完成")

except Exception as e:
    print(f"❌ 资源加载失败: {e}")
    exit(1)

# 定义最大重试次数
MAX_RETRIES = 3


# ==========================================
# 2. 辅助函数 (复用逻辑)
# ==========================================
def extract_keywords(query):
    stopwords = {"what", "is", "the", "of", "are", "which", "on", "in", "to", "and", "a", "an", "does", "do"}
    clean_query = query
    for char in "?!.,'\"":
        clean_query = clean_query.replace(char, " ")
    words = clean_query.split()
    return [w for w in words if w.lower() not in stopwords]


def get_graph_context(query, keywords):
    summaries = []
    triplets = []

    with driver.session() as session:
        # 1. 社区摘要
        if keywords:
            cypher_sum = """
                MATCH (c:Community)
                WHERE any(kw IN $kws WHERE c.summary CONTAINS kw) OR c.summary CONTAINS 'Goldman'
                RETURN c.summary as summary LIMIT 3
            """
            res_sum = session.run(cypher_sum, kws=keywords)
            summaries = [r["summary"] for r in res_sum]

        # 2. 实体路径
        if keywords:
            for kw in keywords[:2]:
                res_trip = session.run("""
                    MATCH (e:Entity)-[r]-(t:Entity)
                    WHERE toLower(e.name) CONTAINS toLower($kw)
                    RETURN e.name, type(r) as rel, t.name LIMIT 3
                """, kw=kw.lower())
                for r in res_trip:
                    triplets.append(f"{r['e.name']} --[{r['rel']}]--> {r['t.name']}")

    return summaries, triplets


# ==========================================
# 3. 智能体类定义
# ==========================================
class SelfReflectiveAgent:
    def __init__(self):
        self.llm = llm

    def retrieve_and_rerank(self, query):
        """执行混合检索 + 重排序"""
        print(f"   🕵️‍♂️ [Action] 正在检索: '{query}'")

        # 1. 混合检索
        vec_docs = vector_store.similarity_search(query, k=5)
        vec_texts = [d.page_content for d in vec_docs]

        keywords = extract_keywords(query)
        graph_summaries, graph_triplets = get_graph_context(query, keywords)

        # 2. 准备候选集
        candidates = []
        for t in vec_texts: candidates.append(t)
        for s in graph_summaries: candidates.append(s)

        if not candidates:
            return [], ""

        # 3. 重排序
        cross_inp = [[query, c] for c in candidates]
        scores = reranker.predict(cross_inp)
        ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)

        # 取 Top 3 高分内容
        top_context = [item for item, score in ranked[:3] if score > -5.0]

        # 拼接上下文
        context_str = "\n".join(top_context)
        if graph_triplets:
            context_str += "\n[Graph]: " + "; ".join(graph_triplets[:5])

        return top_context, context_str

    def grade_documents(self, query, context_str):
        print("   ⚖️  [Think] 正在评估检索质量...")
        if not context_str.strip():
            return False, "未检索到任何内容"

        prompt = f"""
        你是一个严厉的阅卷人。
        用户问题: {query}
        检索到的上下文:
        {context_str[:2000]}
        请判断：这些上下文是否包含足够的信息来回答用户问题？
        只需回答 "YES" 或 "NO"，并简述理由。
        """
        response = self.llm.invoke(prompt).content
        is_relevant = "YES" in response.upper().split("|")[0]
        return is_relevant, response

    def rewrite_query(self, original_query, feedback):
        print("   🔄 [Reflect] 检索结果不佳，正在重写查询...")
        # 修改点：将 Prompt 改为英文，并明确要求输出英文查询
        prompt = f"""
        You are a search query optimization expert.

        Original Query: {original_query}
        Feedback/Issue: {feedback}

        Please generate a new, more precise search query in English to better find the answer in a financial document.
        Output ONLY the new query string, no explanation.
        """
        new_query = self.llm.invoke(prompt).content.strip().replace('"', '')
        print(f"      -> 新查询: '{new_query}'")
        return new_query

    def final_answer(self, query, context_str):
        print("   🧠 [Reason] 上下文通过，正在生成回答...")
        prompt = f"""
        基于以下经过验证的上下文回答问题。
        上下文:
        {context_str}
        问题: {query}
        """
        return self.llm.invoke(prompt).content

    def run_workflow(self, user_query):
        current_query = user_query
        for attempt in range(MAX_RETRIES):
            print(f"\n--- 第 {attempt + 1} 次尝试 ---")
            _, context_str = self.retrieve_and_rerank(current_query)
            is_relevant, feedback = self.grade_documents(user_query, context_str)

            if is_relevant:
                print("   ✅ 检索评估通过！")
                return self.final_answer(user_query, context_str)
            else:
                print(f"   ❌ 评估未通过: {feedback}")
                if attempt < MAX_RETRIES - 1:
                    current_query = self.rewrite_query(user_query, feedback)
                else:
                    print("   ⚠️  达到最大重试次数，尝试强行回答...")
                    return self.final_answer(user_query, context_str)


if __name__ == "__main__":
    agent = SelfReflectiveAgent()
    question = "What is the penalty for default mentioned in the doc?"
    print(f"🚀 用户提问: {question}")
    try:
        final_response = agent.run_workflow(question)
        print("\n" + "=" * 50)
        print("🤖 最终回答:")
        print("=" * 50)
        print(final_response)
    finally:
        driver.close()