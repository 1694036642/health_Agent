import os
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_community.embeddings import HuggingFaceEmbeddings

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_community.vectorstores import FAISS

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
import pandas as pd
from langchain_core.documents import Document
# 加载环境变量
load_dotenv()

# ======================
# 1. 初始化 LLM
# ======================

llm = ChatOpenAI(
    model=os.getenv("DEEPSEEK_MODEL"),
    openai_api_key=os.getenv("DEEPSEEK_API_KEY"),
    openai_api_base=os.getenv("DEEPSEEK_API_BASE"),
)

# ======================
# 2. Embedding
# ======================

embeddings = HuggingFaceEmbeddings(
    model_name="moka-ai/m3e-base"
)

# ======================
# 3. 加载 knowledgebase 文件夹
# ======================


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
knowledge_path = os.path.join(BASE_DIR, "knowledgebase")

all_docs = []

for file in os.listdir(knowledge_path):

    file_path = os.path.join(knowledge_path, file)

    print(f"发现文件: {file}")

    # =========================
    # TXT 文件
    # =========================
    if file.endswith(".txt"):

        with open(file_path, "r", encoding="utf-8") as f:

            content = f.read()

            all_docs.append(
                Document(
                    page_content=content,
                    metadata={"source": file}
                )
            )

    # =========================
    # CSV 文件
    # =========================
    elif file.endswith(".csv"):

        df = pd.read_csv(file_path, encoding="gbk")

        for _, row in df.iterrows():

            text = " | ".join(
                [f"{col}:{row[col]}" for col in df.columns]
            )

            all_docs.append(
                Document(
                    page_content=text,
                    metadata={"source": file}
                )
            )

    # =========================
    # Excel 文件
    # =========================
    elif file.endswith(".xlsx"):

        df = pd.read_excel(file_path)

        for _, row in df.iterrows():

            text = " | ".join(
                [f"{col}:{row[col]}" for col in df.columns]
            )

            all_docs.append(
                Document(
                    page_content=text,
                    metadata={"source": file}
                )
            )

print(f"\n成功加载 {len(all_docs)} 条文档")


print(f"成功加载 {len(all_docs)} 个文档")

# ======================
# 4. 文本切片
# ======================

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=50
)

split_docs = text_splitter.split_documents(all_docs)

print(f"切片后文档数：{len(split_docs)}")

# ======================
# 5. 构建向量数据库
# ======================

vectorstore = FAISS.from_documents(
    split_docs,
    embeddings
)

# 保存本地
vectorstore.save_local("./vectorstore")

print("FAISS 向量库已保存")

# ======================
# 6. 创建 Retriever
# ======================

retriever = vectorstore.as_retriever(
    search_kwargs={"k": 3}
)

# ======================
# 7. Prompt
# ======================

rag_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
你是一个专业医疗助手。

请严格根据提供的医疗知识回答问题。

要求：
1. 不允许编造医疗信息
2. 不允许胡乱推荐药物
3. 如果知识库没有答案，直接说“不知道”
4. 回答尽量专业且简洁

知识库内容：
{context}
"""
    ),
    ("human", "{question}")
])

# ======================
# 8. 格式化检索结果
# ======================

def format_docs(docs):

    result = []

    for doc in docs:

        source = doc.metadata.get("source", "未知来源")

        result.append(
            f"[来源: {source}]\n{doc.page_content}"
        )

    return "\n\n".join(result)

# ======================
# 9. 构建 RAG Chain
# ======================

rag_chain = (
    {
        "context": retriever | format_docs,
        "question": RunnablePassthrough()
    }
    | rag_prompt
    | llm
    | StrOutputParser()
)

# ======================
# 10. 测试
# ======================

while True:

    question = input("\n请输入问题：")

    if question == "exit":
        break

    answer = rag_chain.invoke(question)

    print("\n回答：")
    print(answer)