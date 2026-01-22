from crewai.tools import BaseTool
from typing import Optional
from pydantic import BaseModel, Field
from geoai.tools.cloudmask import predict_cloud_mask_from_raster
import geoai
import rasterio
import numpy as np
import os



class CloudDetectionToolSchema(BaseModel):
    """Schema for CloudDetectionTool input"""
    input_image_path: str = Field(description="Path to input remote sensing image (GeoTIFF format)")
    output_mask_path: str = Field(description="Path for output cloud mask (0=clear, 1=thick_cloud, 2=thin_cloud, 3=cloud_shadow)")
    output_cloudfree_path: Optional[str] = Field(default=None, description="Path for output cloud-free image (optional, clouds masked as NaN)")
    red_band: int = Field(default=3, description="Index of red band (1-based indexing, default: 3)")
    green_band: int = Field(default=2, description="Index of green band (1-based indexing, default: 2)")
    nir_band: int = Field(default=4, description="Index of NIR band (1-based indexing, default: 4)")


class CloudDetectionTool(BaseTool):
    name: str = "Cloud Detection Tool"
    description: str = """Detect and remove clouds from remote sensing imagery using pre-trained deep learning models.
    This tool can:
    1. Generate cloud mask classifying pixels as clear, thick cloud, thin cloud, or cloud shadow
    2. Optionally create cloud-free image by masking detected clouds with NaN values
    
    Parameters:
    - input_image_path: Path to input GeoTIFF image
    - output_mask_path: Path to save cloud mask
    - output_cloudfree_path: (Optional) Path to save cloud-free image
    - red_band: Red band index (default: 3)
    - green_band: Green band index (default: 2)
    - nir_band: NIR band index (default: 4)
    
    Returns dictionary with:
    - status: 'success' or 'error'
    - cloud_mask_path: Path to generated cloud mask
    - cloudfree_image_path: Path to cloud-free image (if requested)
    - cloud_statistics: Percentage of clear/cloud/shadow pixels
    """
    args_schema: type[BaseModel] = CloudDetectionToolSchema

    def _run(
        self,
        input_image_path: str,
        output_mask_path: str,
        output_cloudfree_path: Optional[str] = None,
        red_band: int = 3,
        green_band: int = 2,
        nir_band: int = 4,
    ) -> dict:
        """
        Execute cloud detection on remote sensing image
        
        Args:
            input_image_path: Path to input GeoTIFF
            output_mask_path: Path for cloud mask output
            output_cloudfree_path: Optional path for cloud-free image
            red_band: Red band index (1-based)
            green_band: Green band index (1-based)
            nir_band: NIR band index (1-based)
            inference_device: 'cpu' or 'cuda'
            
        Returns:
            Dictionary with status, paths, and statistics
        """
        try:
            # Validate input file
            if not os.path.exists(input_image_path):
                return {"error": f"输入影像不存在: {input_image_path}"}
            
            inference_device = geoai.get_device()
            print(f"🔍 开始云检测处理...")
            print(f"   输入影像: {input_image_path}")
            print(f"   波段配置: R={red_band}, G={green_band}, NIR={nir_band}")
            print(f"   推理设备: {inference_device}")
            
            # Step 1: Predict cloud mask
            print("📊 步骤 1/3: 生成云掩膜...")
            predict_cloud_mask_from_raster(
                input_path=input_image_path,
                output_path=output_mask_path,
                red_band=red_band,
                green_band=green_band,
                nir_band=nir_band,
                inference_device=inference_device
            )
            
            if not os.path.exists(output_mask_path):
                return {"error": "云掩膜生成失败"}
            
            print(f"✅ 云掩膜已保存: {output_mask_path}")
            
            # Step 2: Calculate cloud statistics
            print("📈 步骤 2/3: 计算云覆盖统计...")
            with rasterio.open(output_mask_path) as src_mask:
                mask = src_mask.read(1)
            
            # Calculate statistics
            total_pixels = mask.size
            clear_pixels = np.sum(mask == 0)
            thick_cloud = np.sum(mask == 1)
            thin_cloud = np.sum(mask == 2)
            cloud_shadow = np.sum(mask == 3)
            
            statistics = {
                "total_pixels": int(total_pixels),
                "clear_percentage": float(clear_pixels / total_pixels * 100),
                "thick_cloud_percentage": float(thick_cloud / total_pixels * 100),
                "thin_cloud_percentage": float(thin_cloud / total_pixels * 100),
                "cloud_shadow_percentage": float(cloud_shadow / total_pixels * 100)
            }
            
            print(f"   晴空区域: {statistics['clear_percentage']:.2f}%")
            print(f"   厚云区域: {statistics['thick_cloud_percentage']:.2f}%")
            print(f"   薄云区域: {statistics['thin_cloud_percentage']:.2f}%")
            print(f"   云阴影区域: {statistics['cloud_shadow_percentage']:.2f}%")
            
            result = {
                "status": "success",
                "cloud_mask_path": output_mask_path,
                "cloud_statistics": statistics
            }
            
            # Step 3: Generate cloud-free image (optional)
            if output_cloudfree_path:
                print("🌤️  步骤 3/3: 生成去云影像...")
                
                # Read cloud mask
                with rasterio.open(output_mask_path) as src_mask:
                    mask = src_mask.read(1)
                    profile = src_mask.profile
                
                # Read original image
                with rasterio.open(input_image_path) as src: 
                    image = src.read().astype(np.float32)
                    src_profile = src.profile.copy()
                
                # Create clear mask (non-cloud areas = True, where mask==0)
                clear_mask = (mask == 0)
                
                # Apply mask: set cloud areas to NaN
                image_cloudfree = np.where(clear_mask, image, np.nan)
                
                # Update profile for output
                src_profile.update(
                    dtype=rasterio.float32,
                    count=image.shape[0],
                    nodata=np.nan,
                    compress="lzw"
                )
                
                # Save cloud-free image
                with rasterio.open(output_cloudfree_path, "w", **src_profile) as dst:
                    dst.write(image_cloudfree.astype(np.float32))
                
                if os.path.exists(output_cloudfree_path):
                    print(f"✅ 去云影像已保存: {output_cloudfree_path}")
                    result["cloudfree_image_path"] = output_cloudfree_path
                else:
                    print("⚠️ 去云影像生成失败")
            else:
                print("ℹ️  步骤 3/3: 跳过（未指定去云影像输出路径）")
            
            print(f"🎉 云检测处理完成！")
            
            return result
            
        except ImportError as e:
            error_msg = f"GeoAI库未安装或导入失败: {str(e)}"
            print(f"❌ {error_msg}")
            return {
                "status": "error",
                "error": error_msg,
                "suggestion": "请安装GeoAI库: pip install geoai"
            }
            
        except Exception as e:
            import traceback
            error_msg = f"云检测失败: {str(e)}"
            print(f"❌ {error_msg}")
            traceback.print_exc()
            return {
                "status": "error",
                "error": error_msg
            }

