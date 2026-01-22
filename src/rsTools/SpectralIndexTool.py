from crewai.tools import BaseTool
from typing import Optional, Dict, List
from pydantic import BaseModel, Field
import numpy as np
import rasterio
import os


class SpectralIndexToolSchema(BaseModel):
    """Schema for SpectralIndexTool input"""
    input_image_path: str = Field(description="Path to input remote sensing image")
    output_path: str = Field(description="Path for output spectral index result")
    index_name: str = Field(description="Name of the spectral index (e.g., NDVI, NDWI) or empty string for custom")
    formula: str = Field(description="Custom formula for spectral index calculation or empty string for predefined")
    band_mapping: Dict = Field(description="Mapping of band names to band numbers")
    constants: Dict = Field(description="Constants for the spectral index calculation")


class SpectralIndexTool(BaseTool):
    name: str = "Spectral Index Calculation Tool"
    description: str = """Calculates spectral indices from remote sensing imagery.
    For predefined indices (NDVI, NDWI, MNDWI, EVI, SAVI, NDBI, WRI, LSWI, BSI): 
      - Provide index_name, formula="", band_mapping={}, constants={}
      - Example: index_name="NDVI", formula="", band_mapping={"NIR": 5, "Red": 4}, constants={}
    For custom formulas:
      - Provide formula and band_mapping, set index_name=""
      - Example: index_name="", formula="(NIR-Red)/(NIR+Red)", band_mapping={"NIR":5, "Red":4}, constants={}
    IMPORTANT: Always provide all 4 parameters (index_name, formula, band_mapping, constants), use empty string or empty dict for unused ones."""
    args_schema: type[BaseModel] = SpectralIndexToolSchema

    def _run(
        self,
        input_image_path: str,
        output_path: str,
        index_name: str,
        formula: str,
        band_mapping: Dict,
        constants: Dict,
    ) -> dict:
        """
        Calculate spectral index from remote sensing imagery.
        
        Args:
            input_image_path: Path to input image
            output_path: Path to save the calculated index
            index_name: Name of predefined index or empty string for custom formula
            formula: Custom formula string or empty string for predefined index
            band_mapping: Band name to band number mapping (required dict, can be empty {})
            constants: Additional constants for formula (required dict, can be empty {})
            
        Returns:
            Dictionary with calculation results and band information
        """
        try:
            # Validate input
            if not os.path.exists(input_image_path):
                return {"error": f"影像不存在: {input_image_path}"}
            
            # Convert empty strings to None for internal logic
            index_name = index_name.strip() if index_name else None
            formula = formula.strip() if formula else None
            band_mapping = band_mapping if band_mapping else None
            constants = constants if constants else None
            
            if not index_name and not formula:
                return {"error": "必须提供 index_name 或 formula 参数"}
            
            # Predefined indices formulas
            predefined_indices = {
                "NDVI": {
                    "formula": "(NIR - Red) / (NIR + Red)",
                    "description": "归一化植被指数",
                    "default_mapping": {"NIR": 5, "Red": 4}  # Landsat 8/9
                },
                "EVI": {
                    "formula": "2.5 * (NIR - Red) / (NIR + 6 * Red - 7.5 * Blue + 1)",
                    "description": "增强植被指数",
                    "default_mapping": {"NIR": 5, "Red": 4, "Blue": 2}
                },
                "SAVI": {
                    "formula": "((NIR - Red) / (NIR + Red + L)) * (1 + L)",
                    "description": "土壤调节植被指数",
                    "default_mapping": {"NIR": 5, "Red": 4},
                    "default_constants": {"L": 0.5}
                },
                "NDWI": {
                    "formula": "(Green - NIR) / (Green + NIR)",
                    "description": "归一化水体指数",
                    "default_mapping": {"Green": 3, "NIR": 5}
                },
                "MNDWI": {
                    "formula": "(Green - SWIR) / (Green + SWIR)",
                    "description": "改进归一化水体指数",
                    "default_mapping": {"Green": 3, "SWIR": 6}
                },
                "NDMI": {
                    "formula": "(NIR - SWIR) / (NIR + SWIR)",
                    "description": "归一化水分指数",
                    "default_mapping": {"NIR": 5, "SWIR": 6}
                },
                "NDBI": {
                    "formula": "(SWIR - NIR) / (SWIR + NIR)",
                    "description": "归一化建筑指数",
                    "default_mapping": {"SWIR": 6, "NIR": 5}
                },
                "WRI": {
                    "formula": "(Green + Red) / (NIR + SWIR)",
                    "description": "湿地比率指数",
                    "default_mapping": {"Green": 3, "Red": 4, "NIR": 5, "SWIR": 6}
                },
                "LSWI": {
                    "formula": "(NIR - SWIR) / (NIR + SWIR)",
                    "description": "地表水分指数",
                    "default_mapping": {"NIR": 5, "SWIR": 6}
                },
                "BSI": {
                    "formula": "((SWIR + Red) - (NIR + Blue)) / ((SWIR + Red) + (NIR + Blue))",
                    "description": "裸土指数",
                    "default_mapping": {"SWIR": 6, "Red": 4, "NIR": 5, "Blue": 2}
                }
            }
            
            # Read image metadata
            with rasterio.open(input_image_path) as src:
                band_count = src.count
                width, height = src.width, src.height
                crs = src.crs
                transform = src.transform
                resolution = src.res  # (x_resolution, y_resolution)
                
                # Determine resolution unit based on CRS
                if crs and crs.is_geographic:
                    # Geographic coordinate system (degrees)
                    res_str = f"{resolution[0]:.6f} x {resolution[1]:.6f} 度"
                    # Approximate conversion to meters at equator (1 degree ≈ 111 km)
                    res_meters = f"{abs(resolution[0]) * 111000:.2f} x {abs(resolution[1]) * 111000:.2f} 米 (近似)"
                else:
                    # Projected coordinate system (meters or other units)
                    res_str = f"{resolution[0]:.2f} x {resolution[1]:.2f}"
                    res_meters = None
                
                print(f"📊 影像信息:")
                print(f"   波段数: {band_count}")
                print(f"   尺寸: {width} x {height}")
                print(f"   分辨率: {res_str}")
                if res_meters:
                    print(f"          {res_meters}")
                print(f"   坐标系: {crs}")
            
            # Determine formula and mapping
            if index_name:
                index_name_upper = index_name.upper()
                if index_name_upper not in predefined_indices:
                    available = ", ".join(predefined_indices.keys())
                    return {"error": f"未知的指数: {index_name}。可用指数: {available}"}
                
                index_info = predefined_indices[index_name_upper]
                calc_formula = formula or index_info["formula"]
                calc_mapping = band_mapping or index_info.get("default_mapping", {})
                calc_constants = constants or index_info.get("default_constants", {})
                description = index_info["description"]
                
                print(f"🔢 计算指数: {index_name_upper} ({description})")
            else:
                calc_formula = formula
                calc_mapping = band_mapping or {}
                calc_constants = constants or {}
                description = "自定义公式"
                
                print(f"🔢 使用自定义公式: {calc_formula}")
            
            print(f"   公式: {calc_formula}")
            print(f"   波段映射: {calc_mapping}")
            if calc_constants:
                print(f"   常量: {calc_constants}")
            
            # Read required bands based on formula
            bands_data = {}
            with rasterio.open(input_image_path) as src:
                # Parse band names from formula
                import re
                band_names = re.findall(r'\b([A-Z][A-Za-z]*)\b', calc_formula)
                band_names = [name for name in band_names if name not in ['L', 'E']]  # Filter out constants
                
                for band_name in set(band_names):
                    if band_name in calc_mapping:
                        band_num = calc_mapping[band_name]
                        if band_num <= band_count:
                            bands_data[band_name] = src.read(band_num).astype(float)
                            print(f"   读取 {band_name} = Band {band_num}")
                        else:
                            return {"error": f"波段 {band_num} 超出范围 (共 {band_count} 个波段)"}
                    else:
                        return {"error": f"未提供波段 '{band_name}' 的映射关系"}
            
            # Prepare namespace for evaluation
            namespace = {**bands_data, **calc_constants}
            
            # Add numpy functions
            namespace['np'] = np
            
            # Calculate index
            print(f"⚙️  计算中...")
            try:
                result = eval(calc_formula, {"__builtins__": {}}, namespace)
            except Exception as e:
                return {"error": f"公式计算失败: {str(e)}"}
            
            # Handle division by zero and invalid values
            result = np.where(np.isfinite(result), result, 0)
            
            # Save result
            with rasterio.open(
                output_path,
                'w',
                driver='GTiff',
                height=height,
                width=width,
                count=1,
                dtype=result.dtype,
                crs=crs,
                transform=transform,
                compress='lzw'
            ) as dst:
                dst.write(result, 1)
            
            # Calculate statistics
            valid_mask = np.isfinite(result) & (result != 0)
            if np.any(valid_mask):
                min_val = float(np.min(result[valid_mask]))
                max_val = float(np.max(result[valid_mask]))
                mean_val = float(np.mean(result[valid_mask]))
                std_val = float(np.std(result[valid_mask]))
            else:
                min_val = max_val = mean_val = std_val = 0.0
            
            print(f"✅ 计算完成!")
            print(f"   最小值: {min_val:.4f}")
            print(f"   最大值: {max_val:.4f}")
            print(f"   平均值: {mean_val:.4f}")
            print(f"   标准差: {std_val:.4f}")
            
            # Format resolution info for result
            if crs and crs.is_geographic:
                resolution_info = {
                    "value": f"{resolution[0]:.6f} x {resolution[1]:.6f}",
                    "unit": "degrees",
                    "approximate_meters": f"{abs(resolution[0]) * 111000:.2f} x {abs(resolution[1]) * 111000:.2f}"
                }
            else:
                resolution_info = {
                    "value": f"{resolution[0]:.2f} x {resolution[1]:.2f}",
                    "unit": "meters" if crs and "metre" in str(crs).lower() else "unknown"
                }
            
            result_data = {
                "status": "光谱指数计算完成",
                "output_path": output_path,
                "index_name": index_name or "Custom",
                "description": description,
                "formula": calc_formula,
                "band_mapping": calc_mapping,
                "constants": calc_constants,
                "input_image": input_image_path,
                "image_info": {
                    "width": width,
                    "height": height,
                    "band_count": band_count,
                    "resolution": resolution_info,
                    "crs": str(crs)
                },
                "statistics": {
                    "min": round(min_val, 4),
                    "max": round(max_val, 4),
                    "mean": round(mean_val, 4),
                    "std": round(std_val, 4)
                }
            }
            
            return result_data
            
        except Exception as e:
            import traceback
            error_msg = f"光谱指数计算失败: {str(e)}"
            print(f"❌ {error_msg}")
            return {
                "error": error_msg,
                "traceback": traceback.format_exc()
            }