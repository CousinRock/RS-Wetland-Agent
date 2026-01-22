from crewai.tools import BaseTool
from typing import Optional, Dict, List
from pydantic import BaseModel, Field
import numpy as np
import rasterio
import os
import cv2
from scipy import ndimage


class ImageEnhancementToolSchema(BaseModel):
    """Schema for ImageEnhancementTool input"""
    input_image_path: str = Field(description="Path to input remote sensing image")
    output_path: str = Field(description="Path for output enhanced image")
    enhancement_method: Optional[str] = Field(default="spatial_filter", description="Enhancement method (histogram/contrast/noise_reduction/morphological)")
    filter_type: Optional[str] = Field(default="gaussian", description="Filter type (gaussian/median/bilateral)")
    kernel_size: Optional[int] = Field(default=3, description="Kernel size for filtering")
    sigma: Optional[float] = Field(default=1.0, description="Sigma for Gaussian filter")
    contrast_factor: Optional[float] = Field(default=1.5, description="Contrast enhancement factor")
    use_all_bands: Optional[bool] = Field(default=True, description="Whether to use all bands")
    extra_params: Optional[Dict] = Field(default={}, description="Additional parameters")


class ImageEnhancementTool(BaseTool):
    name: str = "Image Enhancement Tool"
    description: str = """Perform image enhancement and spatial filtering on remote sensing imagery.
    Supports multiple enhancement methods including histogram equalization, contrast adjustment, noise reduction,image sharpening,
    and various spatial filters (Gaussian, median, bilateral, morphological).
    
    Required parameters: input_image_path, output_path
    Optional parameters: enhancement_method (histogram/contrast/noise_reduction/morphological, default: contrast), 
    filter_type (gaussian/median/bilateral, default: gaussian),
    kernel_size (default: 3), sigma (default: 1.0), contrast_factor (default: 1.5), 
    use_all_bands (default: True), extra_params (default: {})"""
    args_schema: type[BaseModel] = ImageEnhancementToolSchema

    def _run(
        self,
        input_image_path: str,
        output_path: str,
        enhancement_method: Optional[str] = None,
        filter_type: Optional[str] = None,
        kernel_size: Optional[int] = None,
        sigma: Optional[float] = None,
        contrast_factor: Optional[float] = None,
        use_all_bands: Optional[bool] = None,
        extra_params: Optional[Dict] = None
    ) -> dict:
        """
        Perform image enhancement and spatial filtering on remote sensing imagery
        
        Args:
            input_image_path: Path to input remote sensing image
            output_path: Path for output enhanced image
            enhancement_method: Enhancement method (histogram/contrast/noise_reduction/morphological/sharpen)
            filter_type: Filter type for spatial filtering (gaussian/median/bilateral)
            kernel_size: Kernel size for filtering (default 3)
            sigma: Sigma value for Gaussian filter (default 1.0)
            contrast_factor: Contrast enhancement factor (default 1.5)
            use_all_bands: Whether to use all bands (default True)
            extra_params: Additional parameters
        
        Returns:
            dict: Enhancement results and statistics
        """
        try:
            if not os.path.exists(input_image_path):
                return {"error": f"输入影像路径不存在: {input_image_path}"}

            # 设置默认参数
            enhancement_method = enhancement_method or "sharpen"
            filter_type = filter_type or "gaussian"
            kernel_size = kernel_size or 3
            sigma = sigma or 1.0
            contrast_factor = contrast_factor or 1.5
            use_all_bands = use_all_bands if use_all_bands is not None else True

            print(f"🎨 开始图像增强处理...")
            print(f"   输入影像: {input_image_path}")
            print(f"   增强方法: {enhancement_method}")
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
                    # 使用RGB波段或前3个波段
                    if num_bands >= 3:
                        data = src.read([1, 2, 3])  # RGB bands
                        print(f"   使用RGB波段")
                    else:
                        data = src.read([1])  # Single band
                        print(f"   使用单波段")

                # 处理每个波段
                enhanced_data = np.zeros_like(data, dtype=np.float32)
                
                for band_idx in range(data.shape[0]):
                    band_data = data[band_idx].astype(np.float32)
                    
                    print(f"   处理波段 {band_idx + 1}/{data.shape[0]}...")
                    
                    if enhancement_method.lower() == "histogram":
                        # 直方图均衡化
                        # 归一化到0-1
                        band_normalized = (band_data - band_data.min()) / (band_data.max() - band_data.min())
                        # 直方图均衡化
                        enhanced_band = cv2.equalizeHist((band_normalized * 255).astype(np.uint8)).astype(np.float32) / 255
                        # 恢复原始范围
                        enhanced_band = enhanced_band * (band_data.max() - band_data.min()) + band_data.min()
                        
                    elif enhancement_method.lower() == "contrast":
                        # 对比度增强
                        mean_val = np.mean(band_data)
                        enhanced_band = (band_data - mean_val) * contrast_factor + mean_val
                        # 裁剪到原始范围
                        enhanced_band = np.clip(enhanced_band, band_data.min(), band_data.max())
                        
                    elif enhancement_method.lower() == "noise_reduction":
                        # 噪声减少 - 在浮点数数据上直接处理
                        band_min, band_max = band_data.min(), band_data.max()
                        band_range = band_max - band_min
                        
                        if filter_type.lower() == "gaussian":
                            # 使用scipy的Gaussian滤波，支持浮点数
                            enhanced_band = ndimage.gaussian_filter(band_data, sigma=sigma)
                        elif filter_type.lower() == "median":
                            # 使用scipy的中值滤波，支持浮点数
                            enhanced_band = ndimage.median_filter(band_data, size=kernel_size)
                        elif filter_type.lower() == "bilateral":
                            # 双边滤波需要归一化到0-255范围
                            if band_range > 0:
                                normalized = (band_data - band_min) / band_range * 255.0
                                filtered = cv2.bilateralFilter(normalized.astype(np.uint8), kernel_size, sigma*80, sigma*80)
                                enhanced_band = (filtered.astype(np.float32) / 255.0) * band_range + band_min
                            else:
                                enhanced_band = band_data
                        else:
                            enhanced_band = band_data
                            
                    elif enhancement_method.lower() == "morphological":
                        band_min, band_max = band_data.min(), band_data.max()
                        band_range = band_max - band_min
                        # 形态学滤波需要归一化到0-255范围
                        if band_range > 0:
                            normalized = (band_data - band_min) / band_range * 255.0
                            kernel = np.ones((kernel_size, kernel_size), np.uint8)
                            # 开运算去噪
                            opened = cv2.morphologyEx(normalized.astype(np.uint8), cv2.MORPH_OPEN, kernel)
                            # 闭运算填充
                            closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)
                            enhanced_band = (closed.astype(np.float32) / 255.0) * band_range + band_min
                        else:
                            enhanced_band = band_data

                    elif enhancement_method.lower() == "sharpen":
                        # USM锐化（非锐化掩蔽），兼容浮点数波段数据
                        band_min, band_max = band_data.min(), band_data.max()
                        band_range = band_max - band_min
                        
                        # 步骤1：归一化到0-255（方便OpenCV处理）
                        if band_range > 0:
                            normalized = (band_data - band_min) / band_range * 255.0
                        else:
                            enhanced_band = band_data
                            # 跳过后续处理
                            pass
                        
                        # 步骤2：生成模糊图像（高斯模糊）
                        # sigma控制模糊程度，建议设为1-3，可作为参数传入
                        blur_sigma = sigma if sigma > 0 else 1.0
                        blurred = cv2.GaussianBlur(normalized.astype(np.float32), (0, 0), blur_sigma)
                        
                        # 步骤3：计算锐化掩膜（原始 - 模糊）
                        mask = normalized - blurred
                        
                        # 步骤4：叠加掩膜实现锐化（sharpness_factor控制锐化强度）
                        # 建议sharpness_factor=1-3，可和contrast_factor复用或新增参数
                        sharpness_factor = contrast_factor if contrast_factor > 0 else 1.5
                        sharpened = normalized + sharpness_factor * mask
                        
                        # 步骤5：裁剪到0-255范围，恢复原始数据范围
                        sharpened_clipped = np.clip(sharpened, 0, 255)
                        enhanced_band = (sharpened_clipped / 255.0) * band_range + band_min
                    else:
                        enhanced_band = band_data

                    enhanced_data[band_idx] = enhanced_band

                print(f"   图像增强完成！")

                # 计算增强统计信息
                original_mean = np.mean(data)
                enhanced_mean = np.mean(enhanced_data)
                enhancement_ratio = enhanced_mean / original_mean if original_mean > 0 else 1.0

                # 保存增强结果
                print(f"   保存增强结果到: {output_path}")
                
                # 转换为原始数据类型
                if profile['dtype'] == 'uint8':
                    enhanced_data = np.clip(enhanced_data, 0, 255).astype(np.uint8)
                elif profile['dtype'] == 'uint16':
                    enhanced_data = np.clip(enhanced_data, 0, 65535).astype(np.uint16)
                else:
                    enhanced_data = enhanced_data.astype(profile['dtype'])

                with rasterio.open(output_path, 'w', **profile) as dst:
                    dst.write(enhanced_data)

                print(f"✅ 图像增强完成！")
                print(f"   增强方法: {enhancement_method}")
                print(f"   滤波器类型: {filter_type}")
                print(f"   增强比例: {enhancement_ratio:.2f}")

                result = {
                    "status": "图像增强完成",
                    "output_path": output_path,
                    "input_image": input_image_path,
                    "enhancement_parameters": {
                        "enhancement_method": enhancement_method,
                        "filter_type": filter_type,
                        "kernel_size": kernel_size,
                        "sigma": sigma,
                        "contrast_factor": contrast_factor,
                        "use_all_bands": use_all_bands
                    },
                    "image_info": {
                        "width": width,
                        "height": height,
                        "num_bands_processed": enhanced_data.shape[0],
                        "original_mean": round(float(original_mean), 2),
                        "enhanced_mean": round(float(enhanced_mean), 2),
                        "enhancement_ratio": round(float(enhancement_ratio), 2)
                    }
                }

                return result

        except Exception as e:
            error_msg = f"图像增强失败: {str(e)}"
            print(f"❌ {error_msg}")
            return {"error": error_msg}