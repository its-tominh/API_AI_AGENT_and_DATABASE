import os
import json
from dotenv import load_dotenv
from google import genai
from google.genai import types
from qdrant_client.models import Distance, VectorParams, PointStruct
from db import client

load_dotenv()

COLLECTION_NAME = "my_collection"
TEXT_TO_EMBED = "Humans are biological machines."
VECTOR_SIZE = 512

# 1. Tạo vector 512 chiều bằng Gemini
ai_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

response = ai_client.models.embed_content(
    model="gemini-embedding-001",
    contents=TEXT_TO_EMBED,
    config=types.EmbedContentConfig(output_dimensionality=VECTOR_SIZE),
)

vector_data = response.embeddings[0].values


# In mảng vector theo hàng ngang (1 dòng duy nhất)
print(f"Size: {len(vector_data)}")
print("Vector hàng ngang:")
print(json.dumps(vector_data))

# 2. Xóa collection 3072 cũ và tạo lại collection 512 chiều
if client.collection_exists(collection_name=COLLECTION_NAME):
    client.delete_collection(collection_name=COLLECTION_NAME)

client.create_collection(
    collection_name=COLLECTION_NAME,
    vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
)

# 3. Đẩy point mới vào Qdrant
operation_info = client.upsert(
    collection_name=COLLECTION_NAME,
    wait=True,
    points=[
        PointStruct(
            id=1,
            vector=vector_data,
            payload={
                "text": TEXT_TO_EMBED,
                "source": "gemini-test",
            },
        )
    ],
)

print("Trạng thái Qdrant:", operation_info)