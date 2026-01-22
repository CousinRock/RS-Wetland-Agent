from crewai.tools import BaseTool
from sklearn.preprocessing import StandardScaler
from typing import Optional, Dict, List
from pydantic import BaseModel, Field
from sklearn.cluster import KMeans
import numpy as np
import rasterio
import os


class KMeansClusteringToolSchema(BaseModel):
    """Schema for KMeansClusteringTool input"""
    input_image_path: str = Field(description="Path to input remote sensing image")
    output_path: str = Field(description="Path for output clustering result")
    n_clusters: Optional[int] = Field(default=5, description="Number of clusters for K-means")
    max_iter: Optional[int] = Field(default=300, description="Maximum number of iterations")
    random_state: Optional[int] = Field(default=42, description="Random state for reproducibility")
    use_all_bands: Optional[bool] = Field(default=True, description="Whether to use all bands")
    standardize: Optional[bool] = Field(default=True, description="Whether to standardize features")
    extra_params: Optional[Dict] = Field(default={}, description="Additional parameters")


class KMeansClusteringTool(BaseTool):
    name: str = "Land use classification Tool"
    description: str = """Land use classification without using pre-trained models. Perform K-means clustering on remote sensing
    imagery for unsupervised classification and exploratory data analysis.
    Supports configurable clustering parameters, feature selection, and data preprocessing options.
    Useful for land cover classification, pattern recognition, and data exploration when labeled training data is unavailable.
    Parameters: n_clusters (default 5), max_iter (default 300), random_state (default 42),
    use_all_bands (default True), standardize (default True)"""
    args_schema: type[BaseModel] = KMeansClusteringToolSchema

    def _run(
        self,
        input_image_path: str,
        output_path: str,
        n_clusters: Optional[int] = None,
        max_iter: Optional[int] = None,
        random_state: Optional[int] = None,
        use_all_bands: Optional[bool] = None,
        standardize: Optional[bool] = None,
        extra_params: Optional[Dict] = None
    ) -> dict:
        """
        Perform K-means clustering on remote sensing imagery
        
        Args:
            input_image_path: Path to input remote sensing image
            output_path: Path for output clustered image
            n_clusters: Number of clusters (default 5)
            max_iter: Maximum iterations (default 300)
            random_state: Random seed for reproducibility (default 42)
            use_all_bands: Whether to use all bands or just RGB (default True)
            standardize: Whether to standardize features (default True)
            extra_params: Additional parameters
        
        Returns:
            dict: Clustering results and statistics
        """
        try:
            if not os.path.exists(input_image_path):
                return {"error": f"输入影像路径不存在: {input_image_path}"}

            # 设置默认参数
            n_clusters = n_clusters or 5
            max_iter = max_iter or 300
            random_state = random_state or 42
            use_all_bands = use_all_bands if use_all_bands is not None else True
            standardize = standardize if standardize is not None else True

            print(f"🔍 开始K均值聚类分析...")
            print(f"   输入影像: {input_image_path}")
            print(f"   聚类数量: {n_clusters}")
            print(f"   最大迭代次数: {max_iter}")
            print(f"   使用所有波段: {use_all_bands}")
            print(f"   数据标准化: {standardize}")

            # 读取影像数据
            with rasterio.open(input_image_path) as src:
                # 获取影像信息
                width, height = src.width, src.height
                num_bands = src.count
                crs = src.crs
                transform = src.transform
                profile = src.profile.copy()
                
                print(f"   影像尺寸: {width} x {height}")
                print(f"   波段数量: {num_bands}")

                # 读取所有波段数据
                if use_all_bands:
                    # 使用所有波段
                    data = src.read()  # Shape: (bands, height, width)
                    print(f"   使用所有 {num_bands} 个波段")
                else:
                    # 使用RGB波段或第一个波段
                    if num_bands >= 3:
                        data = src.read([1, 2, 3])  # RGB bands
                        print(f"   使用RGB波段")
                    else:
                        data = src.read([1])  # Single band
                        print(f"   使用单波段")

                # 重塑数据为二维数组 (pixels, features)
                data_reshaped = data.transpose(1, 2, 0).reshape(-1, data.shape[0])
                print(f"   数据形状: {data_reshaped.shape}")

                # 数值有效性过滤（NaN + Inf）
                valid_mask = np.isfinite(data_reshaped).all(axis=1)

                if np.sum(valid_mask) == 0:
                    return {"error": "影像中不存在有效像元（全为 NaN）"}

                data_valid = data_reshaped[valid_mask]
                # 数据预处理
                if standardize:
                    print("   正在进行数据标准化...")
                    scaler = StandardScaler()
                    data_scaled = scaler.fit_transform(data_valid)
                else:
                    data_scaled = data_valid

                # 执行K均值聚类
                print(f"   执行K均值聚类（{n_clusters}个聚类）...")
                kmeans = KMeans(
                    n_clusters=n_clusters,
                    max_iter=max_iter,
                    random_state=random_state,
                    n_init=10
                )
                
                # 拟合聚类模型
                cluster_labels = kmeans.fit_predict(data_scaled)
                
                # 重塑标签回原始影像形状
                full_labels = np.zeros(height * width, dtype=np.int32)
                full_labels[valid_mask] = cluster_labels
                cluster_map = full_labels.reshape(height, width)

                
                print(f" 聚类完成！")

                # 计算聚类统计信息
                unique_labels, counts = np.unique(cluster_labels, return_counts=True)
                cluster_stats = {}
                for label, count in zip(unique_labels, counts):
                    percentage = (count / len(cluster_labels)) * 100
                    cluster_stats[f"cluster_{label}"] = {
                        "pixel_count": int(count),
                        "percentage": round(percentage, 2)
                    }

                # 保存聚类结果
                print(f"   保存聚类结果到: {output_path}")
                
                # 更新profile用于输出
                profile.update({
                    'dtype': 'uint8',
                    'count': 1,
                    'nodata': 0
                })

                with rasterio.open(output_path, 'w', **profile) as dst:
                    # 将聚类标签转换为uint8格式（0-255）
                    cluster_map_uint8 = (cluster_map % 256).astype(np.uint8)
                    dst.write(cluster_map_uint8, 1)
                    dst.write_colormap(1, {
                        i: tuple(np.random.randint(0, 255, 3)) for i in range(n_clusters)
                    })

                # 计算聚类质量指标
                inertia = kmeans.inertia_
                silhouette_avg = None
                
                try:
                    from sklearn.metrics import silhouette_score
                    # 为了提高计算效率，使用子采样
                    sample_size = min(10000, len(data_scaled))
                    sample_indices = np.random.choice(len(data_scaled), sample_size, replace=False)
                    sample_data = data_scaled[sample_indices]
                    sample_labels = cluster_labels[sample_indices]
                    silhouette_avg = silhouette_score(sample_data, sample_labels)
                except Exception as e:
                    print(f"   警告: 无法计算轮廓系数: {e}")

                print(f"✅ K均值聚类完成！")
                print(f"   聚类数量: {n_clusters}")
                print(f"   簇内平方和: {inertia:.2f}")
                if silhouette_avg is not None:
                    print(f"   轮廓系数: {silhouette_avg:.3f}")

                result = {
                    "status": "聚类完成",
                    "output_path": output_path,
                    "input_image": input_image_path,
                    "clustering_parameters": {
                        "n_clusters": n_clusters,
                        "max_iter": max_iter,
                        "random_state": random_state,
                        "use_all_bands": use_all_bands,
                        "standardize": standardize
                    },
                    "image_info": {
                        "width": width,
                        "height": height,
                        "num_bands_used": data.shape[0],
                        "total_pixels": width * height
                    },
                    "cluster_statistics": cluster_stats,
                    "quality_metrics": {
                        "inertia": round(inertia, 2),
                        "silhouette_score": round(silhouette_avg, 3) if silhouette_avg is not None else None
                    }
                }

                return result

        except Exception as e:
            error_msg = f"K均值聚类失败: {str(e)}"
            print(f"❌ {error_msg}")
            return {"error": error_msg}