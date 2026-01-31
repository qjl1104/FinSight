import os
from neo4j import GraphDatabase
from dotenv import load_dotenv

# 加载配置
load_dotenv()
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "your_password_here")


class CommunityDetector:
    def __init__(self, uri, user, password):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))

    def close(self):
        self.driver.close()

    def run_leiden(self):
        """
        使用 GDS 库运行 Leiden 算法
        1. 创建内存图投影 (Graph Projection)
        2. 运行 Leiden 算法并写回结果
        3. 删除投影释放内存
        """
        with self.driver.session() as session:
            # 1. 检查 GDS 是否可用
            try:
                session.run("RETURN gds.version()")
                print("✅ 检测到 GDS 库，准备运行算法...")
            except Exception:
                print("❌ 错误: 未检测到 Neo4j GDS 库。")
                print("   请在 Neo4j Desktop -> Plugins 中安装 'Graph Data Science Library' 并重启数据库。")
                return

            graph_name = "finsight_graph"

            # 2. 清理旧的投影（防止报错）
            session.run(f"""
                CALL gds.graph.exists('{graph_name}') 
                YIELD exists 
                WHERE exists 
                CALL gds.graph.drop('{graph_name}') YIELD graphName 
                RETURN graphName
            """)

            # 3. 创建内存投影 (Project Graph)
            # 我们将所有 Entity 节点和所有关系投射到内存中
            print("1️⃣  正在创建内存图谱投影...")
            session.run(f"""
                CALL gds.graph.project(
                    '{graph_name}',
                    'Entity',
                    {{
                        RELATIONSHIP: {{
                            type: '*',
                            orientation: 'UNDIRECTED'
                        }}
                    }}
                )
            """)

            # 4. 运行 Leiden 算法 (Write Mode)
            # 这会将 communityId 作为一个属性直接写回到数据库的节点上
            print("2️⃣  正在运行 Leiden 算法...")
            result = session.run(f"""
                CALL gds.leiden.write(
                    '{graph_name}',
                    {{
                        writeProperty: 'communityId'
                    }}
                ) 
                YIELD communityCount, modularity, ranLevels
                RETURN communityCount, modularity
            """)

            record = result.single()
            if record:
                print(f"✅ 算法执行完毕！")
                print(f"   - 发现社区数量: {record['communityCount']}")
                print(f"   - 模块度 (Modularity): {record['modularity']:.4f}")

            # 5. 清理投影
            session.run(f"CALL gds.graph.drop('{graph_name}')")
            print("3️⃣  内存清理完毕。")

            # 6. 验证结果
            print("\n📊 社区分布示例 (Top 5):")
            preview = session.run("""
                MATCH (e:Entity)
                RETURN e.communityId AS community, count(e) AS size, collect(e.name)[..3] AS examples
                ORDER BY size DESC
                LIMIT 5
            """)
            for row in preview:
                print(f"   社区 #{row['community']} (包含 {row['size']} 个节点): {row['examples']}...")


if __name__ == "__main__":
    detector = CommunityDetector(NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD)
    try:
        detector.run_leiden()
    except Exception as e:
        print(f"❌ 运行出错: {e}")
    finally:
        detector.close()