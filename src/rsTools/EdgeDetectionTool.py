from crewai.tools import BaseTool
from typing import Optional, Dict, List
from pydantic import BaseModel, Field
from multiclean import clean_array
import numpy as np
import rasterio
import os
import cv2


class EdgeDetectionToolSchema(BaseModel):
    """Schema for EdgeDetectionTool input"""
    input_image_path: str = Field(description="Path to input remote sensing image")
    output_path: str = Field(description="Path for output edge detection result")
    method: Optional[str] = Field(default="canny", description="Edge detection method (canny/sobel/laplacian/morphological)")
    low_threshold: Optional[float] = Field(default=50.0, description="Low threshold for Canny edge detection")
    high_threshold: Optional[float] = Field(default=150.0, description="High threshold for Canny edge detection")
    kernel_size: Optional[int] = Field(default=3, description="Kernel size for edge detection")
    use_all_bands: Optional[bool] = Field(default=False, description="Whether to use all bands or just RGB")
    extra_params: Optional[Dict] = Field(default={}, description="Additional parameters")


class EdgeDetectionTool(BaseTool):
    name: str = "Edge Detection Tool"
    description: str = """Perform edge detection on remote sensing imagery using various algorithms.
    Supports multiple edge detection methods including Canny, Sobel, Laplacian, and morphological operations.
    Parameters: method (canny/sobel/laplacian/morphological), low_threshold (default 50), high_threshold (default 150),
    kernel_size (default 3), use_all_bands (default False)"""
    args_schema: type[BaseModel] = EdgeDetectionToolSchema

    def _run(
        self,
        input_image_path: str,
        output_path: str,
        method: Optional[str] = None,
        low_threshold: Optional[float] = None,
        high_threshold: Optional[float] = None,
        kernel_size: Optional[int] = None,
        use_all_bands: Optional[bool] = None,
        extra_params: Optional[Dict] = None
    ) -> dict:
        """
        Perform edge detection on remote sensing imagery
        
        Args:
            input_image_path: Path to input remote sensing image
            output_path: Path for output edge detection result
            method: Edge detection method (canny/sobel/laplacian/morphological)
            low_threshold: Low threshold for Canny edge detection (default 50)
            high_threshold: High threshold for Canny edge detection (default 150)
            kernel_size: Kernel size for edge detection (default 3)
            use_all_bands: Whether to use all bands or just RGB (default False)
            extra_params: Additional parameters
        
        Returns:
            dict: Edge detection results and statistics
        """
        try:
            if not os.path.exists(input_image_path):
                return {"error": f"输入影像路径不存在: {input_image_path}"}

            # 设置默认参数
            method = method or "canny"
            low_threshold = low_threshold or 50
            high_threshold = high_threshold or 150
            kernel_size = kernel_size or 3
            use_all_bands = use_all_bands if use_all_bands is not None else False

            print(f"🔍 开始边缘检测分析...")
            print(f"   输入影像: {input_image_path}")
            print(f"   检测方法: {method}")
            print(f"   使用所有波段: {use_all_bands}")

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

                # 读取数据
                if use_all_bands:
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

                # 转换为numpy数组进行处理
                if data.shape[0] > 1:
                    # 多波段：转换为灰度图像
                    gray_data = np.mean(data, axis=0)
                else:
                    gray_data = data[0]

                # 归一化到0-255
                gray_data = ((gray_data - gray_data.min()) / (gray_data.max() - gray_data.min()) * 255).astype(np.uint8)

                print(f"   执行{method}边缘检测...")

                # 执行边缘检测
                if method.lower() == "canny":
                    edges = cv2.Canny(gray_data, low_threshold, high_threshold)
                elif method.lower() == "sobel":
                    # Sobel边缘检测
                    sobelx = cv2.Sobel(gray_data, cv2.CV_64F, 1, 0, ksize=kernel_size)
                    sobely = cv2.Sobel(gray_data, cv2.CV_64F, 0, 1, ksize=kernel_size)
                    edges = np.sqrt(sobelx**2 + sobely**2)
                    edges = np.uint8(edges / edges.max() * 255)
                elif method.lower() == "laplacian":
                    # Laplacian边缘检测
                    edges = cv2.Laplacian(gray_data, cv2.CV_64F, ksize=kernel_size)
                    edges = np.uint8(np.absolute(edges))
                elif method.lower() == "morphological":
                    # 形态学边缘检测
                    kernel = np.ones((kernel_size, kernel_size), np.uint8)
                    dilated = cv2.dilate(gray_data, kernel, iterations=1)
                    eroded = cv2.erode(gray_data, kernel, iterations=1)
                    edges = dilated - eroded
                else:
                    return {"error": f"不支持的边缘检测方法: {method}"}

                print(f"   边缘检测完成！")

                # 计算边缘统计信息
                edge_pixels = np.sum(edges > 0)
                total_pixels = edges.size
                edge_percentage = (edge_pixels / total_pixels) * 100

                # 保存边缘检测结果
                print(f"   保存边缘检测结果到: {output_path}")
                
                # 更新profile用于输出
                profile.update({
                    'dtype': 'uint8',
                    'count': 1,
                    'nodata': 0
                })

                with rasterio.open(output_path, 'w', **profile) as dst:
                    dst.write(edges, 1)

                print(f"✅ 边缘检测完成！")
                print(f"   检测方法: {method}")
                print(f"   边缘像素数: {edge_pixels}")
                print(f"   边缘像素比例: {edge_percentage:.2f}%")

                result = {
                    "status": "边缘检测完成",
                    "output_path": output_path,
                    "input_image": input_image_path,
                    "detection_parameters": {
                        "method": method,
                        "low_threshold": low_threshold,
                        "high_threshold": high_threshold,
                        "kernel_size": kernel_size,
                        "use_all_bands": use_all_bands
                    },
                    "image_info": {
                        "width": width,
                        "height": height,
                        "num_bands_used": data.shape[0],
                        "total_pixels": total_pixels
                    },
                    "edge_statistics": {
                        "edge_pixels": int(edge_pixels),
                        "edge_percentage": round(edge_percentage, 2),
                        "total_pixels": int(total_pixels)
                    }
                }

                return result

        except Exception as e:
            error_msg = f"边缘检测失败: {str(e)}"
            print(f"❌ {error_msg}")
            return {"error": error_msg}