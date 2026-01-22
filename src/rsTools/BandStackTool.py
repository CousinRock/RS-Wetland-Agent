from crewai.tools import BaseTool
from typing import Optional, Dict, List
from pydantic import BaseModel, Field
import rasterio
import os


class BandStackToolSchema(BaseModel):
    """Schema for BandStackTool input"""
    input_image_paths: List[str] = Field(description="List of input image paths to stack")
    output_path: str = Field(description="Path to save the stacked multi-band image")
    band_names: List[str] = Field(default=[], description="Optional list of band names/descriptions")


class BandStackTool(BaseTool):
    name: str = "Band Stack Tool"
    description: str = """Stacks multiple single-band or multi-band images into one multi-band image.
    Useful for combining classification results, spectral indices, or different processing outputs.
    All input images must have the same dimensions and spatial reference.
    Parameters: input_image_paths (list of paths), output_path (output file path),
    band_names (optional, list of descriptive names for each band)"""
    args_schema: type[BaseModel] = BandStackToolSchema

    def _run(
        self,
        input_image_paths: List[str],
        output_path: str,
        band_names: List[str] = [],
    ) -> dict:
        """
        Stack multiple images into one multi-band image.
        
        Args:
            input_image_paths: List of input image paths to stack
            output_path: Path to save the stacked multi-band image
            band_names: Optional list of band names/descriptions
            
        Returns:
            Dictionary with stacking results and band information
        """
        try:
            # Validate inputs
            if not input_image_paths or len(input_image_paths) < 1:
                return {"error": "至少需要提供一个输入影像路径"}
            
            # Check all files exist
            for img_path in input_image_paths:
                if not os.path.exists(img_path):
                    return {"error": f"影像不存在: {img_path}"}
            
            print(f"📚 波段堆叠工具")
            print(f"   输入影像数: {len(input_image_paths)}")
            
            # Read metadata from first image as reference
            with rasterio.open(input_image_paths[0]) as ref_src:
                ref_width = ref_src.width
                ref_height = ref_src.height
                ref_crs = ref_src.crs
                ref_transform = ref_src.transform
                ref_dtype = ref_src.dtypes[0]
                
                print(f"   参考影像: {os.path.basename(input_image_paths[0])}")
                print(f"   尺寸: {ref_width} x {ref_height}")
                print(f"   坐标系: {ref_crs}")
            
            # Collect all bands from all images
            all_bands = []
            band_sources = []
            
            for idx, img_path in enumerate(input_image_paths):
                with rasterio.open(img_path) as src:
                    # Validate dimensions
                    if src.width != ref_width or src.height != ref_height:
                        return {
                            "error": f"影像尺寸不匹配: {os.path.basename(img_path)} "
                                   f"({src.width}x{src.height}) vs 参考影像 ({ref_width}x{ref_height})"
                        }
                    
                    # Validate CRS
                    if src.crs != ref_crs:
                        print(f"   ⚠️  警告: {os.path.basename(img_path)} 的坐标系不同")
                    
                    # Read all bands from this image
                    num_bands = src.count
                    for band_idx in range(1, num_bands + 1):
                        band_data = src.read(band_idx)
                        all_bands.append(band_data)
                        band_sources.append({
                            "file": os.path.basename(img_path),
                            "band": band_idx,
                            "total_bands": num_bands
                        })
                    
                    print(f"   读取: {os.path.basename(img_path)} ({num_bands} 波段)")
            
            total_bands = len(all_bands)
            print(f"✅ 共收集 {total_bands} 个波段")
            
            # Prepare band names
            if band_names and len(band_names) != total_bands:
                print(f"   ⚠️  警告: 提供的波段名称数量({len(band_names)})与实际波段数({total_bands})不匹配")
                band_names = []
            
            if not band_names:
                # Auto-generate band names
                band_names = [f"Band_{i+1}" for i in range(total_bands)]
            
            # Write stacked image
            print(f"💾 保存堆叠影像...")
            with rasterio.open(
                output_path,
                'w',
                driver='GTiff',
                height=ref_height,
                width=ref_width,
                count=total_bands,
                dtype=ref_dtype,
                crs=ref_crs,
                transform=ref_transform,
                compress='lzw'
            ) as dst:
                for idx, band_data in enumerate(all_bands):
                    dst.write(band_data, idx + 1)
                    dst.set_band_description(idx + 1, band_names[idx])
            
            print(f"✅ 波段堆叠完成!")
            print(f"   输出路径: {output_path}")
            print(f"   总波段数: {total_bands}")
            
            # Build band info
            band_info_list = []
            for idx, (source, name) in enumerate(zip(band_sources, band_names)):
                band_info_list.append({
                    "band_number": idx + 1,
                    "band_name": name,
                    "source_file": source["file"],
                    "source_band": source["band"]
                })
            
            result_data = {
                "status": "波段堆叠完成",
                "output_path": output_path,
                "input_images": [os.path.basename(p) for p in input_image_paths],
                "total_input_images": len(input_image_paths),
                "total_output_bands": total_bands,
                "image_info": {
                    "width": ref_width,
                    "height": ref_height,
                    "dtype": str(ref_dtype),
                    "crs": str(ref_crs)
                },
                "bands": band_info_list
            }
            
            return result_data
            
        except Exception as e:
            import traceback
            error_msg = f"波段堆叠失败: {str(e)}"
            print(f"❌ {error_msg}")
            return {
                "error": error_msg,
                "traceback": traceback.format_exc()
            }