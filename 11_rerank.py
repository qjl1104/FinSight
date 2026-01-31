import os
from dotenv import load_dotenv
from sentence_transformers import CrossEncoder
import numpy as np

# 引用之前写好的增强版检索逻辑
# 确保 10_evaluate.py 在同一目录
from app import load_resources

# 我们这里手动复制一下 advanced_hybrid_search 的逻辑，
# 或者如果 10_evaluate.py 里的函数可以导入，也可以直接用。
# 为了演示清晰，我们这里构建一个独立的 Reranker 模块。

load_dotenv()

# ==========================================
# 配置
# ==========================================
# 使用 BAAI 的重排序模型，效果业界领先
# base 版本比较轻量，适合 CPU
RERANK_MODEL_NAME = "BAAI/bge-reranker-base"


class RerankerEngine:
    def __init__(self):
        print(f"⚙️ 正在加载重排序模型: {RERANK_MODEL_NAME}...")
        print("   (初次运行会自动下载，约 500MB，请耐心等待)")
        # CrossEncoder 会同时输入 Query 和 Document，计算相关性得分
        self.model = CrossEncoder(RERANK_MODEL_NAME, device='cpu')

    def rerank(self, query, candidates, top_k=5):
        """
        对候选文档列表进行重排序
        :param query: 用户问题
        :param candidates: 混合检索找回来的原始列表 [doc1, doc2, ...]
        :param top_k: 最终保留前几名
        """
        if not candidates:
            return []

        print(f"   ⚖️ 正在对 {len(candidates)} 条候选片段进行重排序...")

        # 构造模型输入对: [[query, doc1], [query, doc2], ...]
        pairs = [[query, doc] for doc in candidates]

        # 预测得分
        scores = self.model.predict(pairs)

        # 将文档和分数打包
        scored_docs = list(zip(candidates, scores))

        # 按分数从高到低排序
        # x[1] 是分数，reverse=True 表示降序
        sorted_docs = sorted(scored_docs, key=lambda x: x[1], reverse=True)

        # 打印前 3 名的得分情况（Debug用）
        print("\n   🏆 Rerank 头部结果:")
        for i, (doc, score) in enumerate(sorted_docs[:3]):
            # 只显示文档前 50 个字符
            preview = doc.replace('\n', ' ')[:50]
            print(f"      [{i + 1}] Score: {score:.4f} | 内容: {preview}...")

        # 返回 Top-K 的文档内容
        return [doc for doc, score in sorted_docs[:top_k]]


def run_rerank_demo():
    # 1. 先执行之前的混合检索 (模拟)
    query = "What are the main risks of Goldman Sachs?"

    # 这里我们模拟 app.py 里的检索结果 (Vector + Graph)
    # 假设这是通过 advanced_hybrid_search 找回来的原始数据
    raw_candidates = [
        # 相关性低的干扰项 (Vector 可能会误召回)
        "The headquarters is located in New York.",
        # 强相关的图谱摘要
        "The macro community summary indicates that Goldman Sachs faces market risks and credit risks.",
        # 强相关的文档片段
        "Risk Factors: Market volatility could negatively impact our business.",
        # 完全不相关的噪音
        "This page intentionally left blank.",
        # 中等相关的
        "Goldman Sachs operates in Investment Banking."
    ]

    print(f"🧪 测试问题: {query}")
    print(f"📦 原始候选数量: {len(raw_candidates)}")

    # 2. 初始化重排序引擎
    reranker = RerankerEngine()

    # 3. 执行重排序
    final_results = reranker.rerank(query, raw_candidates, top_k=3)

    print("\n" + "=" * 40)
    print("✅ 最终喂给 DeepSeek 的 Top-3 上下文:")
    print("=" * 40)
    for i, res in enumerate(final_results):
        print(f"{i + 1}. {res}")


if __name__ == "__main__":
    run_rerank_demo()