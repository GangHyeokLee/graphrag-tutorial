import os

from dotenv import load_dotenv
from neo4j import GraphDatabase

load_dotenv()  # .env 파일에서 환경 변수 로드

# 연결정보
URI = os.environ["NEO4J_URI"]
AUTH = (os.environ["NEO4J_USERNAME"], os.environ["NEO4J_PASSWORD"])

# 드라이버 생성 및 연결 테스트
driver = GraphDatabase.driver(URI, auth=AUTH)

try:
    # 연결 확인
    driver.verify_connectivity()
    print("[OK] Neo4j 연결 성공!")

    # 간단한 쿼리 실행
    with driver.session() as session:
        result = session.run("RETURN 'Hello from Python!' AS message")
        record = result.single()
        print(f"응답: {record['message']}")

except Exception as e:
    print(f"[FAIL] 연결 실패: {e}")

finally:
    driver.close()