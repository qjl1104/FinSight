import os
import json
from dotenv import load_dotenv
from neo4j import GraphDatabase
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

# ==========================================
# 1. 配置与初始化
# ==========================================
load_dotenv()
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "your_password_here")

# 初始化 DeepSeek LLM
llm = ChatOpenAI(
    model="deepseek-chat",
    openai_api_key=os.getenv("DEEPSEEK_API_KEY"),
    openai_api_base="https://api.deepseek.com",
    temperature=0.3,
)

# 定义摘要 Prompt
summary_prompt = ChatPromptTemplate.from_template("""
你是一个金融数据分析师。请根据以下提供的知识图谱子图数据（包含实体和它们之间的关系），
生成一段简明扼要的自然语言摘要。

### 目标
总结这个社区中包含的主要金融事件、实体关系和核心条款。摘要应能回答“这个部分主要讲了什么？”。

### 图数据 (Entities & Relationships)
{graph_data}

### 输出要求
1. 使用中文。
2. 长度控制在 100-200 字之间。
3. 直接输出摘要内容，不要包含"这是摘要"等废话。
""")


class CommunitySummarizer:
    def __init__(self, uri, user, password):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))

    def close(self):
        self.driver.close()

    def get_communities(self):
        """获取所有存在的社区ID"""
        with self.driver.session() as session:
            result = session.run("""
                MATCH (e:Entity) 
                WHERE e.communityId IS NOT NULL 
                RETURN DISTINCT e.communityId as community_id
            """)
            return [record["community_id"] for record in result]

    def get_community_data(self, community_id):
        """
        获取指定社区内的所有节点和关系文本描述
        """
        with self.driver.session() as session:
            result = session.run("""
                MATCH (e:Entity {communityId: $cid})
                // 找社区内部的关系
                OPTIONAL MATCH (e)-[r]->(target:Entity {communityId: $cid})
                RETURN e.name as entity, type(r) as rel, target.name as target
            """, cid=community_id)

            lines = []
            for record in result:
                entity = record['entity']
                rel = record['rel']
                target = record['target']
                if rel and target:
                    lines.append(f"({entity}) --[{rel}]--> ({target})")
                else:
                    lines.append(f"实体: {entity}")
            return "\n".join(list(set(lines)))  # 去重

    def save_summary(self, community_id, summary):
        """
        将摘要保存回 Neo4j
        创建一个新的 :Community 节点来存储摘要，方便后续检索
        """
        with self.driver.session() as session:
            session.run("""
                MERGE (c:Community {id: $cid})
                SET c.summary = $summary,
                    c.updated_at = datetime()
            """, cid=community_id, summary=summary)
            print(f"   💾 摘要已保存至 Community 节点 (ID: {community_id})")

    def run(self):
        community_ids = self.get_communities()
        print(f"🚀 发现 {len(community_ids)} 个社区，开始生成摘要...")

        for cid in community_ids:
            print(f"\nProcessing Community ID: {cid}...")

            # 1. 获取图数据文本
            graph_text = self.get_community_data(cid)
            if not graph_text:
                print("   ⚠️  该社区无有效数据，跳过。")
                continue

            # 缩略过长的文本，防止 Token 溢出
            if len(graph_text) > 3000:
                graph_text = graph_text[:3000] + "..."

            # 2. 调用 LLM 生成摘要
            try:
                print("   🤔 正在思考...")
                chain = summary_prompt | llm
                response = chain.invoke({"graph_data": graph_text})
                summary = response.content
                print(f"   📝 生成摘要: {summary[:50]}...")

                # 3. 存入数据库
                self.save_summary(cid, summary)

            except Exception as e:
                print(f"   ❌ 生成失败: {e}")


if __name__ == "__main__":
    summarizer = CommunitySummarizer(NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD)
    try:
        summarizer.run()
        print("\n🎉 所有社区摘要生成完毕！索引构建阶段 (Indexing Phase) 正式完成。")
    finally:
        summarizer.close()