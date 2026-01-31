import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
# ❌ 不再使用 OpenAI
# from langchain_openai import OpenAIEmbeddings
# ✅ 改用 HuggingFace
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# ==========================================
# 1. 配置
# ==========================================
load_dotenv()
PDF_PATH = "ipo-prospectus-gs-pdf-file.pdf"
VECTOR_STORE_PATH = "faiss_index"

# 使用本地 HuggingFace 模型 (完全免费)
# 这里使用 bge-small-en-v1.5，体积小效果好，适合英文文档
# 如果你的文档是中文，请改用 "BAAI/bge-small-zh-v1.5"
MODEL_NAME = "BAAI/bge-small-en-v1.5"

print(f"⚙️  正在初始化本地模型: {MODEL_NAME} ...")
print("   (第一次运行会自动下载模型，约 100MB-300MB，请耐心等待)")

# device_map="cuda" 如果你有 NVIDIA 显卡，否则用 "cpu"
embeddings = HuggingFaceEmbeddings(
    model_name=MODEL_NAME,
    model_kwargs={'device': 'cpu'},
    encode_kwargs={'normalize_embeddings': True}
)


def build_index():
    if not os.path.exists(PDF_PATH):
        print(f"❌ 找不到文件: {PDF_PATH}")
        return

    # 1. 加载与切分
    print("1️⃣  正在加载 PDF...")
    loader = PyPDFLoader(PDF_PATH)
    docs = loader.load()

    text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=600,
        chunk_overlap=100
    )
    splits = text_splitter.split_documents(docs)
    print(f"   ✂️  共切分为 {len(splits)} 个文本块。")

    # 2. 向量化并存入 FAISS
    print("2️⃣  正在生成向量索引 (正在本地计算向量，速度取决于CPU/GPU)...")
    try:
        vectorstore = FAISS.from_documents(documents=splits, embedding=embeddings)

        # 3. 保存到本地
        vectorstore.save_local(VECTOR_STORE_PATH)
        print(f"✅ 向量索引已保存至 '{VECTOR_STORE_PATH}' 文件夹。")

    except Exception as e:
        print(f"❌ 构建失败: {e}")


if __name__ == "__main__":
    build_index()