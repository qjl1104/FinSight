🦅 FinSight: Financial GraphRAG & Agentic Reasoning System

FinSight 是一个面向复杂金融文档（如招股书、授信合同）的下一代智能审查系统。

不同于传统的 RAG（检索增强生成），FinSight 融合了 GraphRAG（知识图谱增强）、Hybrid Search（混合检索） 以及 System 2 自反思智能体，能够同时回答微观的“细节条款”问题和宏观的“业务全景”问题。

🚀 核心特性 (Key Features)

双层记忆索引: 结合向量数据库 (FAISS) 与图数据库 (Neo4j)，兼顾语义搜索与结构化推理。

GraphRAG 架构: 使用 Leiden 算法进行社区聚类，并生成宏观摘要 (Community Summaries)。

混合检索与重排序: Vector + Graph + Keyword 三路召回，并通过 BGE-Reranker 进行精准排序。

智能体自反思 (Agentic Loop): 实现“检索-评估-重写”的 System 2 慢思考工作流，有效拒绝幻觉。

企业级特性: 支持增量更新 (Incremental Update) 与实体对齐 (Entity Resolution)。

🛠️ 安装指南 (Installation)

1. 环境准备

确保已安装 Python 3.10+ 和 Neo4j Desktop (或 Docker 版)。

git clone [https://github.com/your-username/FinSight.git](https://github.com/your-username/FinSight.git)
cd FinSight
pip install -r requirements.txt


2. 配置环境变量

复制 .env.example 为 .env，并填入你的 API Key：

# Neo4j 配置
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=your_password

# 模型 API 配置 (DeepSeek)
DEEPSEEK_API_KEY=sk-xxxxxxxx
OPENAI_API_BASE=[https://api.deepseek.com](https://api.deepseek.com)


🏃‍♂️ 快速开始 (Quick Start)

本项目分为 数据处理流水线 和 应用运行 两部分。

阶段一：构建索引 (Indexing Pipeline)

请按顺序运行以下脚本，完成从 PDF 到知识图谱的构建：

切分文档: 将 PDF 切分为文本块。

python 1_chunking.py


抽取三元组: 利用 LLM 抽取实体关系 (Entities & Relationships)。

python 2_extract_triplets.py


构建图谱: 将数据导入 Neo4j。

python 3_import_graph.py


社区检测: 运行 Leiden 算法发现子图社区。

python 4_community_detection.py


生成摘要: 为每个社区生成宏观摘要。

python 5_generate_summaries.py


构建向量索引: 生成 FAISS 向量库。

python 6_build_vector_index.py


阶段二：数据治理 (Data Governance)

实体对齐: 合并同义实体 (如 Goldman <=> Goldman Sachs)。

python 9_entity_resolution.py


阶段三：启动应用 (Run Application)

启动基于 Streamlit 的可视化界面，体验 GraphRAG 混合检索：

streamlit run app_v2.py


🧪 高级功能验证

自动化评测 (FinBench): 运行 python 10_evaluate.py 查看系统评分。

重排序演示: 运行 python 11_rerank.py 查看 BGE-Reranker 的去噪效果。

增量更新: 运行 python 12_incremental_update.py 模拟新文档入库的局部刷新。

智能体循环: 运行 python 13_agent_feedback_loop.py 体验 System 2 自反思逻辑。

数据蒸馏: 运行 python 14_distillation_pipeline.py 查看 Teacher-Student 数据合成过程。

📄 技术架构

graph TD
    A[PDF 文档] --> B(文本切片)
    B --> C{处理分支}
    C -->|分支 A| D[FAISS 向量库]
    C -->|分支 B| E[DeepSeek 抽取]
    E --> F[Neo4j 知识图谱]
    F --> G[Leiden 社区聚类]
    G --> H[社区摘要生成]
    
    User[用户提问] --> I[混合检索 Agent]
    I --> D
    I --> H
    I --> J[BGE-Reranker 重排序]
    J --> K[DeepSeek 推理回答]


📜 License

MIT License