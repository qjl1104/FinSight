import streamlit as st
import os
import time
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from neo4j import GraphDatabase
from sentence_transformers import CrossEncoder

# ==========================================
# 1. 全局配置
# ==========================================
load_dotenv()
st.set_page_config(page_title="FinSight v2.0 Pro", layout="wide", page_icon="🦅")

MODEL_NAME = "BAAI/bge-small-en-v1.5"
RERANK_MODEL_NAME = "BAAI/bge-reranker-base"
VECTOR_STORE_PATH = "faiss_index"
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_AUTH = (os.getenv("NEO4J_USER", "neo4j"), os.getenv("NEO4J_PASSWORD", "your_password"))

# CSS 美化
st.markdown("""
<style>
    .reportview-container { margin-top: -2em; }
    .stDeployButton {display:none;}
    footer {visibility: hidden;}
    .st-emotion-cache-1v0mbdj > img {border-radius: 50%;}
</style>
""", unsafe_allow_html=True)


# ==========================================
# 2. 核心资源加载 (Singleton Pattern)
# ==========================================
@st.cache_resource
def load_core_resources():
    status_text = st.empty()
    status_text.info("⚙️ 正在初始化 FinSight 引擎 (加载模型中)...")

    # A. Embedding 模型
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

    # D. LLM (System 2)
    llm = ChatOpenAI(
        model="deepseek-chat",
        openai_api_key=os.getenv("DEEPSEEK_API_KEY"),
        openai_api_base="https://api.deepseek.com",
        temperature=0.3
    )

    # E. Reranker (The Judge)
    reranker = CrossEncoder(RERANK_MODEL_NAME, device='cpu')

    status_text.empty()
    return vector_store, driver, llm, reranker


# 加载资源
try:
    vector_store, driver, llm, reranker = load_core_resources()
except Exception as e:
    st.error(f"❌ 核心资源加载失败: {str(e)}")
    st.stop()


# ==========================================
# 3. 辅助函数库
# ==========================================
def extract_keywords(query):
    """v2.0: 智能关键词提取"""
    stopwords = {"what", "is", "the", "of", "are", "which", "on", "in", "to", "and", "a", "an", "does", "do"}
    clean_query = query
    for char in "?!.,'\"":
        clean_query = clean_query.replace(char, " ")
    words = clean_query.split()
    return [w for w in words if w.lower() not in stopwords]


def get_graph_context(query, keywords):
    """v2.0: 增强型图谱检索"""
    summaries = []
    triplets = []

    with driver.session() as session:
        # 1. 社区摘要检索 (Macro)
        if keywords:
            # 参数化查询
            cypher_sum = """
                MATCH (c:Community)
                WHERE any(kw IN $kws WHERE c.summary CONTAINS kw) OR c.summary CONTAINS 'Goldman'
                RETURN c.summary as summary LIMIT 3
            """
            res_sum = session.run(cypher_sum, kws=keywords)
            summaries = [r["summary"] for r in res_sum]

        # 2. 实体路径检索 (Micro - Explicit)
        if keywords:
            for kw in keywords[:2]:  # 限制查询量
                res_trip = session.run("""
                    MATCH (e:Entity)-[r]-(t:Entity)
                    WHERE toLower(e.name) CONTAINS toLower($kw)
                    RETURN e.name, type(r) as rel, t.name LIMIT 3
                """, kw=kw.lower())
                for r in res_trip:
                    triplets.append(f"{r['e.name']} --[{r['rel']}]--> {r['t.name']}")

    return summaries, triplets


# ==========================================
# 4. 主逻辑: 混合检索 + 重排序 + 推理
# ==========================================
def process_query(query):
    start_time = time.time()

    # --- Step 1: 并行检索 (Retrieval) ---
    with st.status("🕵️‍♂️ 正在执行混合检索...", expanded=True) as status:
        # A. 向量检索
        st.write("• 正在扫描向量数据库 (FAISS)...")
        vec_docs = vector_store.similarity_search(query, k=5)  # 召回多一点给 Reranker 挑
        vec_texts = [d.page_content for d in vec_docs]

        # B. 图谱检索
        st.write("• 正在遍历知识图谱 (Neo4j)...")
        keywords = extract_keywords(query)
        graph_summaries, graph_triplets = get_graph_context(query, keywords)

        status.update(label="✅ 检索完成! 进入重排序阶段", state="complete", expanded=False)

    # --- Step 2: 重排序 (Reranking) ---
    st.subheader("⚖️ Reranker 评分面板")

    # 混合所有候选 (Vector Fragments + Graph Summaries)
    # 给来源打上标签方便展示
    candidates = []
    for t in vec_texts: candidates.append({"type": "📄 Fragment", "content": t})
    for s in graph_summaries: candidates.append({"type": "🌍 Summary", "content": s})

    if not candidates:
        st.warning("未找到相关信息。")
        return

    # 执行打分
    cross_inp = [[query, item["content"]] for item in candidates]
    scores = reranker.predict(cross_inp)

    # 结合并排序
    ranked_results = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)

    # 展示 Top-3
    cols = st.columns(3)
    top_contexts = []

    for i, (item, score) in enumerate(ranked_results[:3]):
        top_contexts.append(item["content"])
        with cols[i]:
            color = "green" if score > 0.5 else "orange" if score > 0 else "red"
            st.markdown(f"**Rank {i + 1}** <span style='color:{color};'>({score:.4f})</span>", unsafe_allow_html=True)
            st.caption(f"来源: {item['type']}")
            with st.expander("查看内容", expanded=False):
                st.write(item["content"])

    # --- Step 3: Agent 推理 (Reasoning) ---
    st.divider()
    st.subheader("🧠 DeepSeek 最终推理")

    final_context = "\n".join(top_contexts)
    if graph_triplets:
        final_context += "\n\n[Knowledge Graph Evidence]:\n" + "\n".join(graph_triplets)

    prompt = f"""
    You are FinSight v2.0. Answer the user's question based on the rigorous context provided.

    ### Context (Reranked & Verified):
    {final_context}

    ### Question:
    {query}

    ### Instructions:
    1. Synthesize the 'Fragment' details and 'Summary' macro-views.
    2. Explicitly cite if information comes from the 'Knowledge Graph' or 'Document Text'.
    3. Be concise and professional.
    """

    with st.chat_message("assistant", avatar="🦅"):
        message_placeholder = st.empty()
        full_response = llm.invoke(prompt).content
        message_placeholder.markdown(full_response)

    total_time = time.time() - start_time
    st.caption(f"🚀 Total Latency: {total_time:.2f}s | Engine: DeepSeek-V3 + BGE-Reranker")


# ==========================================
# 5. UI 布局
# ==========================================
st.title("🦅 FinSight v2.0: Enterprise GraphRAG")
st.markdown("##### 融合知识图谱与语义重排序的下一代金融审查系统")

# 侧边栏
with st.sidebar:
    st.header("系统状态")
    st.success("Vector DB: Online")
    st.success("Graph DB: Online")
    st.success("Reranker: Loaded")
    st.markdown("---")
    st.markdown("**Version**: 2.0.1-stable")
    st.markdown("**Build**: 2026.01.28")

# 输入区
query = st.chat_input("请输入关于高盛招股书的问题 (例如: What are the main risks?)")

if query:
    with st.chat_message("user"):
        st.write(query)
    process_query(query)