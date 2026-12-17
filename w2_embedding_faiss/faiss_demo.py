"""faiss_demo module."""
import os

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer


def main():
    # 1. 加载和 embedding_batch.py 相同的模型 path:~/recomm-pj/bge-base-zh-v1.5
    model_name = "./bge-base-zh-v1.5"
    model = SentenceTransformer(model_name)

    # 2. 加载向量和标题
    script_dir = os.path.dirname(os.path.abspath(__file__))
    csv_name = os.path.join(script_dir,"title_1000.csv")
    embeddings = np.load("title_embeddings.npy").astype("float32")
    df = pd.read_csv(csv_name, encoding="utf-8-sig")
    titles = df["title"].astype(str).tolist()

    assert embeddings.shape[0] == len(titles), "向量数量与标题数量不一致"
    print(f"向量 shape: {embeddings.shape}")

    # 3. 建 FAISS 内积索引（归一化后内积 = 余弦相似度）
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    print(f"FAISS 索引已建立，共 {index.ntotal} 条向量")

    # 4. 查询并取 top5
    query = "我想买个暴雨天可以使用的雨伞"
    query_vec = model.encode(
        [query],
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype("float32")

    scores, indices = index.search(query_vec, k=5)

    # 5. 打印结果，人工检验语义
    print(f"\n查询：{query}")
    for rank, (score, idx) in enumerate(zip(scores[0], indices[0]), 1):
        print(f"Top{rank} | score={score:.4f} | title={titles[idx]}")


if __name__ == "__main__":
    main()
