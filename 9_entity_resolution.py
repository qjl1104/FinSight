import os
import json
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

# 初始化 LLM (裁判)
llm = ChatOpenAI(
    model="deepseek-chat",
    openai_api_key=os.getenv("DEEPSEEK_API_KEY"),
    openai_api_base="https://api.deepseek.com",
    temperature=0
)


class EntityResolver:
    def __init__(self):
        self.driver = GraphDatabase.driver(NEO4J_URI, auth=NEO4J_AUTH)

    def close(self):
        self.driver.close()

    def get_all_entities(self):
        """获取图谱中所有实体的名称"""
        with self.driver.session() as session:
            result = session.run("MATCH (e:Entity) RETURN e.name as name")
            return [r["name"] for r in result]

    def find_candidates(self, entities):
        """
        简单的候选生成：利用 LLM 找出列表中可能的同义词组
        (生产环境通常先用 EditDistance 过滤，这里为了演示直接丢给 LLM)
        """
        print(f"   🔍 正在分析 {len(entities)} 个实体，寻找潜在的重复项...")

        # 为了演示，我们只取前 50 个实体，防止 Token 溢出
        sample_entities = entities[:50]

        prompt = ChatPromptTemplate.from_template("""
        你是一个数据清洗专家。以下是一组从金融文档中提取的实体名称。
        请找出其中指代同一个实体的名称对（例如 "Goldman Sachs" 和 "The Goldman Sachs Group, Inc."）。

        实体列表:
        {entity_list}

        输出要求:
        1. 返回一个 JSON 列表，每个元素是 ["实体A", "实体B"]，表示 A 和 B 是同一个东西。
        2. 如果没有发现重复，返回空列表 []。
        3. 严格只输出 JSON。
        """)

        chain = prompt | llm
        try:
            response = chain.invoke({"entity_list": ", ".join(sample_entities)})
            # 清洗 markdown 标记
            content = response.content.replace("```json", "").replace("```", "").strip()
            return json.loads(content)
        except Exception as e:
            print(f"   ❌ LLM 分析失败: {e}")
            return []

    def link_entities(self, pairs):
        """在图谱中创建 SAME_AS 关系"""
        if not pairs:
            print("   ✅ 未发现需要合并的实体。")
            return

        print(f"   🔗 发现 {len(pairs)} 对同义实体，正在建立链接...")
        with self.driver.session() as session:
            for n1, n2 in pairs:
                # 建立双向 SAME_AS 关系
                session.run("""
                    MATCH (e1:Entity {name: $n1}), (e2:Entity {name: $n2})
                    MERGE (e1)-[:SAME_AS]-(e2)
                """, n1=n1, n2=n2)
                print(f"      🔗 已连接: '{n1}' <==> '{n2}'")

    def run(self):
        print("🚀 开始执行实体对齐 (Entity Resolution)...")

        # 1. 获取数据
        entities = self.get_all_entities()
        if not entities:
            print("❌ 图谱为空，请先运行 Step 3。")
            return

        # 2. 发现同义词
        duplicates = self.find_candidates(entities)

        # 3. 写入图谱
        self.link_entities(duplicates)
        print("✅ 实体对齐完成！图谱质量已提升。")


if __name__ == "__main__":
    resolver = EntityResolver()
    try:
        resolver.run()
    finally:
        resolver.close()