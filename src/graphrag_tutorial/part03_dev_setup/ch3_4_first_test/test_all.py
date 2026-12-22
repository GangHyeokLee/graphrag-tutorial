import os

from dotenv import load_dotenv
from neo4j import GraphDatabase
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_neo4j import Neo4jGraph

# 환경변수 로드
load_dotenv()

# Neo4j 연결 설정
URI = os.environ["NEO4J_URI"]
USERNAME = os.environ["NEO4J_USERNAME"]
PASSWORD = os.environ["NEO4J_PASSWORD"]

# Ollama 연결 설정
OLLAMA_URL = "http://127.0.0.1:11434/v1"
LLM_MODEL = "qwen3.5:9b"
EMBEDDING_MODEL = "qwen3-embedding:0.6b"

print("=" * 50)
print("GraphRAG 로컬 환경 통합 테스트")
print("=" * 50)

# 1. Neo4j 연결 테스트
print("\n1. Neo4j 연결 테스트...")

try:
    with GraphDatabase.driver(
        URI, auth=(USERNAME, PASSWORD)
    ) as driver:
        driver.verify_connectivity()
        print("   [OK] Neo4j 연결 성공!")

except Exception as e:
    print(f"   [FAIL] Neo4j 연결 실패: {e}")

# 2. 로컬 LLM 테스트
print("\n2. Ollama LLM 테스트...")

try:
    llm = ChatOpenAI(
        model=LLM_MODEL,
        base_url=OLLAMA_URL,
        api_key="ollama",
    )

    response = llm.invoke("1+1=? 숫자만 답해주세요.")

    if not response.content:
        raise ValueError("LLM 응답이 비어 있습니다.")

    print(f"   [OK] LLM 응답: {response.content}")

except Exception as e:
    print(f"   [FAIL] LLM 실패: {e}")

# 3. 로컬 임베딩 테스트
print("\n3. Ollama Embeddings 테스트...")

try:
    embeddings = OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        base_url=OLLAMA_URL,
        api_key="ollama",
        check_embedding_ctx_length=False,
        model_kwargs={"encoding_format": "float"},
    )

    vector = embeddings.embed_query("테스트")

    if len(vector) != 1024:
        raise ValueError(f"예상과 다른 임베딩 차원: {len(vector)}")

    print(f"   [OK] 임베딩 생성 성공! (차원: {len(vector)})")

except Exception as e:
    print(f"   [FAIL] 임베딩 실패: {e}")

# 4. LangChain + Neo4j 통합 테스트
print("\n4. LangChain-Neo4j 통합 테스트...")

try:
    with Neo4jGraph(
        url=URI,
        username=USERNAME,
        password=PASSWORD,
        database="neo4j",
    ) as graph:

        schema = graph.get_schema

        print("   [OK] Neo4j Graph 연결 성공!")
        print("\n===== 현재 그래프 스키마 =====")
        print(schema if schema else "스키마가 비어 있습니다.")

except Exception as e:
    print(f"   [FAIL] 통합 실패: {e}")

print("\n" + "=" * 50)
print("테스트 완료!")
print("=" * 50)