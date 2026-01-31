import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. 配置参数 (参考白皮书标准)
CHUNK_SIZE = 600  #
CHUNK_OVERLAP = 100  # 重叠部分，防止切断关键句子


def process_pdf(file_path):
    print(f"正在加载文件: {file_path}...")
    loader = PyPDFLoader(file_path)
    docs = loader.load()

    # 2. 初始化切分器
    # 使用 from_tiktoken_encoder 确保按 token 数量切分，而不是字符数
    text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )

    # 3. 执行切分
    splits = text_splitter.split_documents(docs)

    print(f"✅ 处理完成! 原文档页数: {len(docs)}")
    print(f"✅ 生成切片数量: {len(splits)}")

    # 打印前两个切片看看效果
    for i, split in enumerate(splits[:2]):
        print(f"\n--- Chunk {i + 1} ---")
        print(split.page_content[:200] + "...")  # 只打印前200字符预览

    return splits


if __name__ == "__main__":
    # 替换为你下载的PDF文件名
    pdf_path = "ipo-prospectus-gs-pdf-file.pdf"
    chunks = process_pdf(pdf_path)