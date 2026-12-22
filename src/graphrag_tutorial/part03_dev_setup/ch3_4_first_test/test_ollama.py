from langchain_openai import ChatOpenAI

# 로컬 Ollama 모델 연결 설정
llm = ChatOpenAI(
    model="qwen3.5:9b",
    base_url="http://127.0.0.1:11434/v1",
    api_key="ollama",
)

# 모델에 질문 전달
response = llm.invoke("안녕하세요! 한 문장으로 자기소개 해주세요.")

# 응답 출력
print("Qwen 응답:", response.content)