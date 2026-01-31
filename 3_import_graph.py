import json
import os
import time
from neo4j import GraphDatabase
from dotenv import load_dotenv

# 加载环境变量
load_dotenv()

# ==========================================
# 1. 配置 Neo4j 连接信息
# ==========================================
# 默认本地地址通常是 bolt://localhost:7687
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
# 默认用户名通常是 neo4j
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
# ⚠️ 请确保这里填入了你安装 Neo4j 时设置的密码
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "your_password_here")

INPUT_FILE = "deepseek_triplets.json"


class GraphImporter:
    def __init__(self, uri, user, password):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))

    def close(self):
        self.driver.close()

    def create_constraints(self):
        """
        创建索引和唯一性约束，加快查询速度并防止重复节点
        """
        print("🛡️  正在创建索引和约束...")
        query = "CREATE CONSTRAINT IF NOT EXISTS FOR (e:Entity) REQUIRE e.name IS UNIQUE"
        with self.driver.session() as session:
            session.run(query)
            print("   └─ 约束已建立: Entity(name) 必须唯一")

    def import_triplets(self, data):
        """
        批量导入三元组
        """
        print(f"🚀 开始导入 {len(data)} 条数据...")

        # Cypher 模板: 使用 MERGE 避免重复创建
        # 注意: 关系类型(r:TYPE)在 Cypher 中不能参数化，必须使用字符串拼接或 APOC
        # 这里我们使用 Python f-string 动态构建，但在生产环境中需注意注入风险

        with self.driver.session() as session:
            for i, item in enumerate(data):
                head = item.get("head")
                tail = item.get("tail")
                rel_type = item.get("type")

                # 数据清洗：将关系中的空格替换为下划线，转大写，移除非法字符
                safe_rel_type = "".join(x for x in rel_type if x.isalnum() or x == "_").upper()
                if not safe_rel_type:
                    safe_rel_type = "RELATED_TO"

                # 构建 Cypher 查询
                # 逻辑: 找到或创建头节点 -> 找到或创建尾节点 -> 建立关系
                query = (
                    "MERGE (h:Entity {name: $head_name}) "
                    "MERGE (t:Entity {name: $tail_name}) "
                    f"MERGE (h)-[:{safe_rel_type}]->(t)"
                )

                try:
                    session.run(query, head_name=head, tail_name=tail)
                    if (i + 1) % 10 == 0:
                        print(f"   已处理 {i + 1}/{len(data)}...")
                except Exception as e:
                    print(f"   ❌ 导入第 {i + 1} 条出错: {e}")

        print("✅ 导入完成!")


if __name__ == "__main__":
    if not os.path.exists(INPUT_FILE):
        print(f"❌ 找不到文件 {INPUT_FILE}。请先运行 2_extract_triplets.py 生成数据。")
    else:
        # 1. 读取 JSON
        with open(INPUT_FILE, "r", encoding="utf-8") as f:
            triplets_data = json.load(f)

        # 2. 连接数据库并导入
        importer = GraphImporter(NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD)
        try:
            importer.create_constraints()
            importer.import_triplets(triplets_data)
        except Exception as e:
            print(f"❌ 连接 Neo4j 失败: {e}")
            print("💡 提示: 请检查 Neo4j 是否已启动，以及 .env 中的密码是否正确。")
        finally:
            importer.close()