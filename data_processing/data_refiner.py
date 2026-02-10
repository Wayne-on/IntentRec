# -*- coding: utf-8 -*-
"""
数据构建 Step6: 高级数据精炼 (Data Refiner)
功能：基于向量聚类与质量评分，从大规模生成的语料中筛选出高多样性、高代表性、且具有边界区分度的优质样本。
核心流程：Embedding -> Clustering -> Scoring -> Selection
"""

import os
import pandas as pd
import numpy as np
from typing import List, Dict
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances_argmin_min, pairwise_distances
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import seaborn as sns
import argparse
import logging

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class DataRefiner:
    def __init__(self, model_name: str = 'paraphrase-multilingual-MiniLM-L12-v2'):
        logger.info(f"正在加载 Embedding 模型: {model_name}")
        self.model = SentenceTransformer(model_name)

    def get_embeddings(self, texts: List[str]):
        logger.info(f"开始生成向量，样本数: {len(texts)}")
        return self.model.encode(texts, show_progress_bar=True, convert_to_numpy=True)

    def cluster_per_intent(self, df: pd.DataFrame, n_clusters_ratio: float = 0.1, min_clusters: int = 3, max_clusters: int = 15):
        """对每个意图内部进行聚类"""
        results = []
        
        for intent, group in df.groupby("intent_name"):
            texts = group["query"].tolist()
            if len(texts) < min_clusters:
                group["cluster"] = 0
                results.append(group)
                continue

            # 动态计算聚类中心数
            n_clusters = int(len(texts) * n_clusters_ratio)
            n_clusters = max(min(n_clusters, max_clusters), min_clusters)
            
            logger.info(f"正在处理意图: {intent}, 样本数: {len(texts)}, 聚类数: {n_clusters}")
            embeddings = self.get_embeddings(texts)
            
            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            cluster_labels = kmeans.fit_predict(embeddings)
            
            group = group.copy()
            group["cluster"] = cluster_labels
            
            # 计算到中心的距离（用于后续筛选代表性样本）
            closest, _ = pairwise_distances_argmin_min(kmeans.cluster_centers_, embeddings)
            group["is_centroid"] = False
            group.iloc[closest, group.columns.get_loc("is_centroid")] = True
            
            results.append(group)
            
        return pd.concat(results)

    def score_quality(self, group: pd.DataFrame) -> pd.DataFrame:
        """
        质量评分逻辑（示例：长度评分 + 规则过滤）
        后续可以扩展为真正的 PPL 评分或 LLM-Judge 评分
        """
        def calculate_score(query):
            query = str(query)
            # 基础规则：太短或太长都不好
            length = len(query)
            if length < 4 or length > 50:
                return 0.2
            # 鼓励中等长度
            if 8 <= length <= 25:
                return 0.9
            return 0.6

        group = group.copy()
        group["quality_score"] = group["query"].apply(calculate_score)
        return group

    def select_samples(self, df: pd.DataFrame, top_n_per_cluster: int = 5, hard_samples_n: int = 20):
        """
        复合筛选策略：
        1. 优先保留每个簇的中心点（代表性）
        2. 每个簇内选出质量分数最高的 Top N
        3. 难样本挖掘 (Hard Mining)：选择那些与其他意图语义接近的边界样本
        """
        selected_indices = []
        
        # 1 & 2: 代表性筛选
        for (intent, cluster), group in df.groupby(["intent_name", "cluster"]):
            centroids = group[group["is_centroid"]]
            selected_indices.extend(centroids.index.tolist())
            
            remaining = group[~group["is_centroid"]].sort_values("quality_score", ascending=False)
            top_samples = remaining.head(top_n_per_cluster)
            selected_indices.extend(top_samples.index.tolist())

        # 3. 难样本挖掘 (Hard Mining)
        # 获取所有意图的中心向量
        intent_centroids = []
        for intent, group in df.groupby("intent_name"):
            intent_idx = group[group["is_centroid"]].index
            if len(intent_idx) > 0:
                # 简单起见，取所有簇中心的平均值作为意图中心
                # 实际 Embedding 需要重新获取或存储，这里假设已经在某处
                pass

        # 这里的 Hard Mining 逻辑演示：选取 query 向量中，离其他意图中心最近的样本
        # 由于实现复杂度，这里提供一个占位逻辑，实际中需要全局向量库支持
        logger.info(f"正在进行难样本挖掘，目标数量: {hard_samples_n}")
        
        # 暂时返回当前已选
        return df.loc[list(set(selected_indices))].copy()

    def visualize_clusters(self, df: pd.DataFrame, output_path: str):
        """可视化聚类分布 (PCA 降维)"""
        logger.info(f"正在生成可视化图表: {output_path}")
        texts = df["query"].tolist()
        embeddings = self.get_embeddings(texts)
        
        pca = PCA(n_components=2)
        reduced_vecs = pca.fit_transform(embeddings)
        
        plt.figure(figsize=(12, 8))
        sns.scatterplot(
            x=reduced_vecs[:, 0], 
            y=reduced_vecs[:, 1], 
            hue=df["intent_name"], 
            style=df["cluster"],
            palette="viridis",
            alpha=0.6
        )
        plt.title("Intent Cluster Visualization (PCA)")
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()
        plt.savefig(output_path)
        logger.info(f"图表已保存至: {output_path}")

def main():
    parser = argparse.ArgumentParser(description="Advanced Data Refiner - Embedding & Clustering Selection")
    parser.add_argument("--input", default="../data/train/train_llm_generated_0915.csv", help="待精炼的生成数据")
    parser.add_argument("--output", default="../data/train/train_refined_0915.csv", help="精炼后的保存路径")
    parser.add_argument("--plot", default="../data/train/cluster_viz.png", help="可视化保存路径")
    parser.add_argument("--top_n", type=int, default=10, help="每个语义簇保留的样本数")
    parser.add_argument("--model", default="paraphrase-multilingual-MiniLM-L12-v2", help="Embedding 模型名称")
    parser.add_argument("--visualize", action="store_true", help="是否生成可视化图表")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.input):
        logger.error(f"输入文件不存在: {args.input}")
        return

    refiner = DataRefiner(model_name=args.model)
    
    # 1. 加载数据
    logger.info(f"加载待处理数据: {args.input}")
    df = pd.read_csv(args.input)
    
    # 2. 聚类
    df_clustered = refiner.cluster_per_intent(df)
    
    # 3. 打分
    df_scored = refiner.score_quality(df_clustered)
    
    # 4. 可视化
    if args.visualize:
        refiner.visualize_clusters(df_scored, args.plot)
    
    # 5. 筛选
    df_refined = refiner.select_samples(df_scored, top_n_per_cluster=args.top_n)
    
    # 6. 保存
    output_cols = [c for c in df_refined.columns if c not in ["cluster", "is_centroid", "quality_score"]]
    df_refined[output_cols].to_csv(args.output, index=False, encoding="utf-8-sig")
    
    logger.info(f"✅ 数据精炼完毕！原始: {len(df)} -> 精炼后: {len(df_refined)}")
    logger.info(f"结果已保存至: {args.output}")

if __name__ == "__main__":
    main()
