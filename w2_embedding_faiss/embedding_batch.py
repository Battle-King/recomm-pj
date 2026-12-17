"""embedding_batch module."""
import os
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

def main():
    # 1. 加载中文语义模型（输出维度 768）
    script_dir = os.path.dirname(os.path.abspath(__file__))
    model_name = "./bge-base-zh-v1.5"
    print(f"Loading model: {model_name}")
    model = SentenceTransformer(model_name)

    # 2. 读取 1000 条商品标题
    csv_path = os.path.join(script_dir, "title_1000.csv")
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    titles = df["title"].astype(str).tolist()
    print(f"Loaded {len(titles)} titles")

    # 3. 批量编码 + 归一化（内积即余弦相似度）
    embeddings = model.encode(
        titles,
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True,
    )

    # 4. 保存向量
    np.save("title_embeddings.npy", embeddings)

    # 5. 验收输出
    print("embedding shape:", embeddings.shape)
    norms = np.linalg.norm(embeddings[:3], axis=1)
    print("前 3 条向量的 L2 范数:", norms)

    assert embeddings.shape == (1000, 768), f"shape 异常: {embeddings.shape}"
    assert np.allclose(norms, 1.0, atol=1e-4), f"归一化异常: {norms}"
    print("OK: shape=(1000, 768), L2 norm≈1.0")

if __name__ == "__main__":
    main()

