from crewai.tools import BaseTool
from typing import Optional, Dict, List
from pydantic import BaseModel, Field
from samgeo.text_sam import LangSAM
import numpy as np
import rasterio
import os


class LangSAMToolSchema(BaseModel):
    """Schema for LangSAMTool input"""
    input_image_path: str = Field(description="Path to input remote sensing image")
    output_path: str = Field(description="Path for output segmentation result")
    text_prompt: str = Field(description="Text prompt for segmentation (e.g., 'water', 'forest', 'building')")
    confidence_threshold: Optional[float] = Field(default=0.3, description="Confidence threshold for segmentation")
    box_threshold: Optional[float] = Field(default=0.25, description="Box threshold for detection")
    use_all_bands: Optional[bool] = Field(default=False, description="Whether to use all bands")
    extra_params: Optional[Dict] = Field(default={}, description="Additional parameters")


class LangSAMTool(BaseTool):
    name: str = "LangSAM Semantic Segmentation Tool"
    description: str = """Perform semantic segmentation on remote sensing imagery using LangSAM (Language Segment Anything Model).
    Supports text-prompted segmentation for various objects and land cover types.
    Parameters: text_prompt (required), confidence_threshold (default 0.3), box_threshold (default 0.25),
    use_all_bands (default False)"""
    args_schema: type[BaseModel] = LangSAMToolSchema

    def _run(
        self,
        input_image_path: str,
        output_path: str,
        text_prompt: str,
        confidence_threshold: Optional[float] = None,
        box_threshold: Optional[float] = None,
        use_all_bands: Optional[bool] = None,
        extra_params: Optional[Dict] = None
    ) -> dict:
        """
        Perform semantic segmentation using LangSAM
        
        Args:
            input_image_path: Path to input remote sensing image
            output_path: Path for output segmentation result
            text_prompt: Text description of objects to segment
            confidence_threshold: Confidence threshold for segmentation (default 0.3)
            box_threshold: Box threshold for detection (default 0.25)
            use_all_bands: Whether to use all bands or just RGB (default False)
            extra_params: Additional parameters
        
        Returns:
            dict: Segmentation results and statistics
        """
        try:
            if not os.path.exists(input_image_path):
                return {"error": f"输入影像路径不存在: {input_image_path}"}

            if not text_prompt:
                return {"error": "请提供文本提示词"}

            # 设置默认参数
            confidence_threshold = confidence_threshold or 0.3
            box_threshold = box_threshold or 0.25
            use_all_bands = use_all_bands if use_all_bands is not None else False

            print(f"🎯 开始LangSAM语义分割...")
            print(f"   输入影像: {input_image_path}")
            print(f"   文本提示: {text_prompt}")
            print(f"   置信度阈值: {confidence_threshold}")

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

                # 读取数据 - 改进的图像读取逻辑
                print(f"   NoData值: {src.nodata}")
                
                if num_bands >= 3:
                    # 读取RGB波段
                    data = src.read([1, 2, 3])  # RGB bands
                    print(f"   使用RGB波段")
                else:
                    # 单波段图像
                    data = src.read([1])  # Single band
                    print(f"   使用单波段")

                # 处理NoData值
                if src.nodata is not None:
                    data = np.where(data == src.nodata, 0, data)
                    print(f"   已处理NoData值: {src.nodata}")

                # 调试信息
                print(f"   原始数据形状: {data.shape}")
                print(f"   原始数据范围: {data.min()} - {data.max()}")
                print(f"   原始数据类型: {data.dtype}")

                # 转换为PIL图像格式
                if data.shape[0] == 3:
                    # RGB图像
                    rgb_data = data.transpose(1, 2, 0)
                    print(f"   转置后数据形状: {rgb_data.shape}")
                    print(f"   转置后数据范围: {rgb_data.min()} - {rgb_data.max()}")
                    
                    # 改进的归一化逻辑 - 使用百分位数避免极值影响
                    if rgb_data.max() > rgb_data.min():
                        # 使用2%和98%百分位数进行归一化，避免极值
                        p2, p98 = np.percentile(rgb_data, (2, 98))
                        print(f"   使用百分位数归一化: {p2:.2f} - {p98:.2f}")
                        
                        # 归一化到0-255
                        rgb_data_norm = np.clip((rgb_data - p2) / (p98 - p2), 0, 1)
                        rgb_data_uint8 = (rgb_data_norm * 255).astype(np.uint8)
                        
                        print(f"   归一化后范围: {rgb_data_uint8.min()} - {rgb_data_uint8.max()}")
                    else:
                        # 数据范围太小，直接使用
                        rgb_data_uint8 = rgb_data.astype(np.uint8)
                        print(f"   数据范围太小，直接转换")
                    
                    from PIL import Image
                    image_pil = Image.fromarray(rgb_data_uint8, 'RGB')
                    
                    # 验证图像不是全黑
                    if rgb_data_uint8.max() == 0:
                        print("   ⚠️ 警告: 图像全黑，尝试其他归一化方法")
                        # 尝试线性拉伸
                        rgb_data_uint8 = ((rgb_data - rgb_data.min()) / (rgb_data.max() - rgb_data.min()) * 255).astype(np.uint8)
                        image_pil = Image.fromarray(rgb_data_uint8, 'RGB')
                        print(f"   线性拉伸后范围: {rgb_data_uint8.min()} - {rgb_data_uint8.max()}")
                else:
                    # 单波段图像，转换为RGB
                    band_data = data[0]
                    print(f"   单波段数据形状: {band_data.shape}")
                    print(f"   单波段数据范围: {band_data.min()} - {band_data.max()}")
                    
                    # 单波段归一化
                    if band_data.max() > band_data.min():
                        p2, p98 = np.percentile(band_data, (2, 98))
                        band_data_norm = np.clip((band_data - p2) / (p98 - p2), 0, 1)
                        band_data_uint8 = (band_data_norm * 255).astype(np.uint8)
                    else:
                        band_data_uint8 = band_data.astype(np.uint8)
                    
                    from PIL import Image
                    image_pil = Image.fromarray(band_data_uint8, 'L').convert('RGB')

                print(f"   初始化LangSAM模型...")
                
                # 初始化LangSAM模型
                model = LangSAM()
                
                print(f"   执行语义分割...")
                
                # 执行分割 - LangSAM的predict方法没有返回值，结果存储在实例变量中
                model.predict(image_pil, text_prompt, box_threshold=box_threshold, text_threshold=confidence_threshold)
                
                print(f"   处理分割结果...")
                
                # 从模型实例中获取结果
                masks = model.masks
                boxes = model.boxes
                phrases = model.phrases
                prediction = model.prediction
                
                print(f"   检测到的对象数量: {len(boxes) if boxes is not None else 0}")
                print(f"   检测到的短语: {phrases}")
                
                # 处理结果
                if masks is not None and len(masks) > 0:
                    print(f"   掩膜数量: {len(masks)}")
                    print(f"   掩膜形状: {masks[0].shape if len(masks) > 0 else 'None'}")
                    
                    # 获取第一个掩膜
                    mask = masks[0].cpu().numpy() if hasattr(masks[0], 'cpu') else masks[0]
                    
                    # 显示掩膜信息
                    print(f"   掩膜数据类型: {mask.dtype}")
                    print(f"   掩膜值范围: {mask.min()} - {mask.max()}")
                    print(f"   非零像素数: {np.sum(mask > 0)}")
                    
                    # 转换为uint8格式
                    if mask.max() <= 1.0:
                        mask_uint8 = (mask * 255).astype(np.uint8)
                    else:
                        mask_uint8 = mask.astype(np.uint8)
                    
                    # 保存分割结果
                    print(f"   保存分割结果到: {output_path}")
                    
                    # 更新profile用于输出
                    profile.update({
                        'dtype': 'uint8',
                        'count': 1,
                        'nodata': 0
                    })

                    with rasterio.open(output_path, 'w', **profile) as dst:
                        dst.write(mask_uint8, 1)

                    # 计算统计信息
                    segmented_pixels = np.sum(mask > 0)
                    total_pixels = mask.size
                    segmentation_percentage = (segmented_pixels / total_pixels) * 100

                    print(f"✅ LangSAM语义分割完成！")
                    print(f"   文本提示: {text_prompt}")
                    print(f"   分割像素数: {segmented_pixels}")
                    print(f"   分割比例: {segmentation_percentage:.2f}%")

                    result_data = {
                        "status": "语义分割完成",
                        "output_path": output_path,
                        "input_image": input_image_path,
                        "detected_phrases": phrases.tolist() if hasattr(phrases, 'tolist') else list(phrases) if phrases is not None else [],
                        "segmentation_parameters": {
                            "text_prompt": text_prompt,
                            "confidence_threshold": confidence_threshold,
                            "box_threshold": box_threshold,
                            "use_all_bands": use_all_bands
                        },
                        "image_info": {
                            "width": width,
                            "height": height,
                            "num_bands_used": data.shape[0],
                            "total_pixels": total_pixels
                        },
                        "segmentation_statistics": {
                            "segmented_pixels": int(segmented_pixels),
                            "segmentation_percentage": round(segmentation_percentage, 2),
                            "total_pixels": int(total_pixels),
                            "num_detected_objects": len(masks) if masks is not None else 0
                        }
                    }

                    return result_data
                else:
                    print(f"   未检测到任何对象")
                    print(f"   尝试降低置信度阈值...")
                    return {"error": "未检测到指定的对象，请尝试降低置信度阈值或更换文本提示"}

        except Exception as e:
            error_msg = f"LangSAM语义分割失败: {str(e)}"
            print(f"❌ {error_msg}")
            return {"error": error_msg}