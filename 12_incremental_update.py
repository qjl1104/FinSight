import os
import time
from dotenv import load_dotenv
from neo4j import GraphDatabase
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

# ==========================================
# 配置
# ==========================================
load_dotenv()
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_AUTH = (os.getenv("NEO4J_USER", "neo4j"), os.getenv("NEO4J_PASSWORD", "your_password"))

# 初始化 LLM (用于更新摘要)
llm = ChatOpenAI(
    model="deepseek-chat",
    openai_api_key=os.getenv("DEEPSEEK_API_KEY"),
    openai_api_base="https://api.deepseek.com",
    temperature=0.3
)

# 模拟新文档提取出的三元组
# 场景：高盛发布了一个新的战略，投资了一家叫 FinSight AI 的公司
NEW_TRIPLETS = [
    {"head": "Goldman Sachs Group, Inc.", "type": "INVESTS_IN", "tail": "FinSight AI"},
    {"head": "FinSight AI", "type": "LOCATED_IN", "tail": "Singapore"},
    {"head": "FinSight AI", "type": "DEVELOPS", "tail": "GraphRAG System"}
]


class IncrementalIndexer:
    def __init__(self):
        self.driver = GraphDatabase.driver(NEO4J_URI, auth=NEO4J_AUTH)

    def close(self):
        self.driver.close()

    def identify_anchors(self, triplets):
        """
        步骤 1: 锚点探测
        检查新数据中哪些实体已经在图谱中存在，并获取它们的 Community ID
        """
        print("1️⃣  正在探测锚点 (Anchor Detection)...")

        # 提取所有涉及的实体名称
        entities = set()
        for t in triplets:
            entities.add(t["head"])
            entities.add(t["tail"])

        affected_communities = set()
        anchors = []

        with self.driver.session() as session:
            # 查询这些实体是否存在且有社区ID
            result = session.run("""
                MATCH (e:Entity)
                WHERE e.name IN $names AND e.communityId IS NOT NULL
                RETURN e.name as name, e.communityId as cid
            """, names=list(entities))

            for record in result:
                anchors.append(record["name"])
                affected_communities.add(record["cid"])

        print(f"   ⚓ 发现锚点实体: {anchors}")
        print(f"   🔔 受影响的社区 ID: {list(affected_communities)}")
        return affected_communities

    def ingest_data_with_propagation(self, triplets, affected_communities):
        """
        步骤 2 & 3: 数据写入与社区传播
        将新数据写入图谱。如果新节点连接到了锚点，这简单的策略是让它继承锚点的社区ID。
        (注：严谨的做法国是局部重跑 Leiden，但继承法在增量场景非常高效)
        """
        print("2️⃣  正在写入新数据并传播社区 ID...")

        # 如果有多个受影响社区，我们简单取第一个作为主社区，或者新分配一个
        # 演示简化：假设主要受影响的是第一个社区
        target_cid = list(affected_communities)[0] if affected_communities else -1

        with self.driver.session() as session:
            for t in triplets:
                # 写入节点和关系
                # 并强制将新节点标记为 target_cid (社区扩张)
                session.run("""
                    MERGE (h:Entity {name: $head})
                    ON CREATE SET h.communityId = $cid  // 如果是新节点，继承社区ID

                    MERGE (t:Entity {name: $tail})
                    ON CREATE SET t.communityId = $cid  // 如果是新节点，继承社区ID

                    MERGE (h)-[:new_relation {type: $type}]->(t)
                """, head=t["head"], tail=t["tail"], type=t["type"], cid=target_cid)

        print(f"   ✅ 数据已合入，新节点已归入社区 #{target_cid}")
        return target_cid

    def refresh_summary(self, community_id):
        """
        步骤 4: 局部摘要更新
        只重新读取该社区的数据，生成新摘要
        """
        if community_id == -1:
            print("   ⚠️  无关联社区，跳过摘要更新（或应创建新社区）。")
            return

        print(f"3️⃣  正在刷新社区 #{community_id} 的摘要 (Incremental Summarization)...")

        with self.driver.session() as session:
            # 1. 获取该社区当前的所有数据 (包含刚写入的新知识)
            # 这里的查询会把新老数据一起查出来
            result = session.run("""
                MATCH (e:Entity {communityId: $cid})
                OPTIONAL MATCH (e)-[r]->(target:Entity {communityId: $cid})
                RETURN e.name as entity, type(r) as rel, target.name as target
            """, cid=community_id)

            lines = []
            for record in result:
                if record['rel']:
                    lines.append(f"({record['entity']}) --[{record['rel']}]--> ({record['target']})")
                else:
                    lines.append(f"实体: {record['entity']}")

            graph_text = "\n".join(list(set(lines)))

            print(f"   📄 社区当前图谱规模: {len(lines)} 条关系/实体")

            # 2. 调用 LLM 生成新摘要
            prompt = f"""
            你是一个金融数据分析师。
            这是一个更新后的知识图谱社区数据。请根据最新的数据生成一份更新的自然语言摘要。

            重点关注：是否有新的投资、新的实体加入？

            图数据:
            {graph_text[:3000]}

            请生成一段简短的中文摘要：
            """

            response = llm.invoke(prompt)
            new_summary = response.content

            print(f"   📝 [旧摘要被覆盖] 新摘要预览: {new_summary[:60]}...")

            # 3. 更新数据库
            session.run("""
                MATCH (c:Community {id: $cid})
                SET c.summary = $summary, c.last_updated = datetime()
            """, cid=community_id, summary=new_summary)

            print("   💾 数据库已更新。")

    def run(self):
        # 1. 探测
        affected_cids = self.identify_anchors(NEW_TRIPLETS)

        # 2. 写入
        primary_cid = self.ingest_data_with_propagation(NEW_TRIPLETS, affected_cids)

        # 3. 刷新
        self.refresh_summary(primary_cid)

        print("\n✅ 增量更新完成！GraphRAG 系统已实时感知新知识。")


if __name__ == "__main__":
    indexer = IncrementalIndexer()
    try:
        indexer.run()
    finally:
        indexer.close()