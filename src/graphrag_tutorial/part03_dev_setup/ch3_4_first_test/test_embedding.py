from langchain_openai import OpenAIEmbeddings
from math import sqrt, sumprod

# 로컬 임베딩 모델 설정
embeddings = OpenAIEmbeddings(
    model="qwen3-embedding:0.6b",
    base_url="http://127.0.0.1:11434/v1",
    api_key="ollama",
    check_embedding_ctx_length=False,
    model_kwargs={"encoding_format": "float"},
)

# 테스트 텍스트
text = "GraphRAG는 그래프와 RAG를 결합한 기술입니다."

# 임베딩 생성
vector = embeddings.embed_query(text)

# 결과 출력
print(f"임베딩 차원: {len(vector)}")
print(f"처음 5개 값: {vector[:5]}")
print(f"벡터 자료형: {type(vector)}")
print(f"원소 자료형: {type(vector[0])}")

# 코사인 유사도 계산
def cosine_similarity(a, b):
    dot_product = sumprod(a, b)

    magnitude_a = sqrt(sumprod(a, a))
    magnitude_b = sqrt(sumprod(b, b))

    return dot_product / (magnitude_a * magnitude_b)


# 비교할 문장
sentences = [
    "변압기의 온도가 상승했다.",
    "변압기가 뜨거워졌다.",
    "오늘 점심 메뉴는 김치찌개다.",
]

# 여러 문장을 한 번에 임베딩
vectors = embeddings.embed_documents(sentences)

a, b, c = vectors

print("\n===== 코사인 유사도 테스트 =====")

print(f"A-A 유사도: {cosine_similarity(a, a):.4f}")
print(f"A-B 유사도: {cosine_similarity(a, b):.4f}")
print(f"A-C 유사도: {cosine_similarity(a, c):.4f}")
print(f"B-C 유사도: {cosine_similarity(b, c):.4f}")