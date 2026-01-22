from crewai.tools import BaseTool
from typing import Optional
from pydantic import BaseModel, Field
import rasterio
import os


class SpatialInterpolationToolSchema(BaseModel):
    """Schema for SpatialInterpolationTool input"""
    input_image_path: str = Field(description="Path to input GeoTIFF with missing values")
    output_path: str = Field(description="Path for output interpolated image")
    idw_k: Optional[int] = Field(default=10, description="Number of neighbors for IDW")
    idw_power: Optional[float] = Field(default=2.0, description="Power parameter for IDW")
    variogram_model: Optional[str] = Field(default="linear", description="Variogram model (linear/spherical/exponential)")
    block_size: Optional[int] = Field(default=100, description="Block size for kriging")
    max_iter: Optional[int] = Field(default=3, description="Maximum iterations")
    expand_k: Optional[int] = Field(default=50, description="Extended neighbors for large gaps")


class SpatialInterpolationTool(BaseTool):
    name: str = "Spatial Interpolation Tool"
    description: str = """Spatial Interpolation Tool/Image repair tool. Advanced spatial interpolation tool using
    IDW+Kriging hybrid method for filling missing values in remote sensing imagery (Image restoration/Image repair).
    Combines Inverse Distance Weighting (IDW) for fast coarse filling and Kriging for high-precision refinement.
    Supports multi-band iterative processing with automatic parameter optimization.
    Input: GeoTIFF with missing values (nodata pixels).
    Output: Complete raster with filled missing values using statistical interpolation.
    Parameters: idw_k (neighbors), idw_power (distance weight), variogram_model (linear/spherical/exponential), 
    block_size (kriging blocks), max_iter (iterations), expand_k (extended neighbors for large gaps)"""
    args_schema: type[BaseModel] = SpatialInterpolationToolSchema

    def _run(
        self,
        input_image_path: str,
        output_path: str,
        idw_k: int = 10,
        idw_power: float = 2.0,
        variogram_model: str = "linear",
        block_size: int = 100,
        max_iter: int = 3,
        expand_k: int = 50,
    ) -> dict:
        """
        Perform spatial interpolation to fill missing values using IDW+Kriging hybrid method.
        
        Args:
            input_image_path: Path to input GeoTIFF with missing values
            output_path: Path for output filled GeoTIFF
            idw_k: Number of neighbors for IDW interpolation (default: 10)
            idw_power: Distance weight power for IDW (default: 2.0)
            variogram_model: Variogram model for Kriging (linear/spherical/exponential, default: linear)
            block_size: Block size for Kriging processing (default: 100)
            max_iter: Maximum iterations for hybrid filling (default: 3)
            expand_k: Extended neighbors for large gaps (default: 50)
            
        Returns:
            Dictionary with interpolation results and statistics
        """
        try:
            import numpy as np
            from scipy.spatial import cKDTree
            from pykrige.ok import OrdinaryKriging
            
            # Validate input file
            if not os.path.exists(input_image_path):
                return {"error": f"输入影像不存在: {input_image_path}"}
            
            print(f"🌊 空间插值填补工具 (IDW+Kriging混合方法)")
            print(f"   输入影像: {input_image_path}")
            print(f"   输出路径: {output_path}")
            print(f"   IDW参数: k={idw_k}, power={idw_power}")
            print(f"   Kriging参数: model={variogram_model}, block_size={block_size}")
            print(f"   迭代参数: max_iter={max_iter}, expand_k={expand_k}")
            
            # Read input image
            with rasterio.open(input_image_path) as src:
                img_all = src.read().astype(np.float32)
                profile = src.profile.copy()
                nodata = src.nodata
                height, width = img_all.shape[1], img_all.shape[2]
                
                print(f"   影像尺寸: {src.width} x {src.height}")
                print(f"   波段数: {src.count}")
                print(f"   数据类型: {src.dtypes}")
                print(f"   Nodata值: {nodata}")
            
            # Calculate initial missing statistics
            total_pixels = height * width
            missing_stats = []
            
            for b in range(img_all.shape[0]):
                band_data = img_all[b]
                missing_mask = band_data == nodata
                missing_count = np.sum(missing_mask)
                missing_percent = (missing_count / total_pixels) * 100
                missing_stats.append({
                    "band": b + 1,
                    "missing_pixels": int(missing_count),
                    "missing_percent": round(missing_percent, 2)
                })
                print(f"   波段{b+1}缺失: {missing_count} 像素 ({missing_percent:.1f}%)")
            
            # IDW fast interpolation function
            def idw_knn_fast(xy_known, z_known, xy_missing, k=10, power=2):
                if len(xy_known) == 0 or len(xy_missing) == 0:
                    return np.array([])

                tree = cKDTree(xy_known)
                dists, idxs = tree.query(xy_missing, k=min(k, len(xy_known)))

                if dists.ndim == 1:  # Single nearest point
                    dists = dists[:, np.newaxis]
                    idxs = idxs[:, np.newaxis]

                dists[dists == 0] = 1e-10
                weights = 1 / np.power(dists, power)
                z_filled = np.sum(weights * z_known[idxs], axis=1) / np.sum(weights, axis=1)
                return z_filled

            def idw_fill(img, nodata, k=10, power=2):
                mask = img != nodata
                missing_mask = ~mask
                if not np.any(missing_mask):
                    return img.copy()

                xy_known = np.column_stack(np.where(mask))
                z_known = img[mask]
                xy_missing = np.column_stack(np.where(missing_mask))

                z_filled = idw_knn_fast(xy_known, z_known, xy_missing, k=k, power=power)
                filled_img = img.copy()
                filled_img[missing_mask] = z_filled
                return filled_img

            # Kriging refinement function
            def kriging_refine(img, nodata, variogram_model='linear', block_size=100):
                filled_img = img.copy()
                h, w = img.shape
                for i in range(0, h, block_size):
                    for j in range(0, w, block_size):
                        block = filled_img[i:i+block_size, j:j+block_size]
                        mask = block != nodata
                        missing_mask = ~mask
                        if not np.any(missing_mask) or np.sum(mask) < 2:
                            continue

                        y_idx, x_idx = np.indices(block.shape)
                        x_known, y_known = x_idx[mask], y_idx[mask]
                        z_known = block[mask]
                        x_missing, y_missing = x_idx[missing_mask], y_idx[missing_mask]

                        try:
                            OK = OrdinaryKriging(
                                x_known, y_known, z_known,
                                variogram_model=variogram_model,
                                verbose=False,
                                enable_plotting=False
                            )
                            z_filled, _ = OK.execute('points', x_missing, y_missing)
                            block[missing_mask] = z_filled
                            filled_img[i:i+block_size, j:j+block_size] = block
                        except Exception as e:
                            # If Kriging fails, keep IDW result
                            continue
                return filled_img

            # Multi-band iterative processing
            print(f"\n🔄 开始迭代插值处理...")
            filled_all = img_all.copy()
            processing_stats = []
            
            for b in range(img_all.shape[0]):
                print(f"   处理波段 {b+1}/{img_all.shape[0]}...")
                filled = filled_all[b]
                band_stats = {"band": b + 1, "iterations": []}
                
                for it in range(max_iter):
                    print(f"      迭代 {it+1}/{max_iter}...")
                    
                    # IDW coarse filling
                    filled = idw_fill(filled, nodata, k=idw_k if it==0 else expand_k, power=idw_power)
                    
                    # Kriging refinement
                    filled = kriging_refine(filled, nodata, variogram_model=variogram_model, block_size=block_size)

                    missing_mask = filled == nodata
                    remain = np.sum(missing_mask)
                    remain_percent = (remain / total_pixels) * 100
                    
                    iteration_stat = {
                        "iteration": it + 1,
                        "remaining_pixels": int(remain),
                        "remaining_percent": round(remain_percent, 2)
                    }
                    band_stats["iterations"].append(iteration_stat)
                    
                    print(f"        剩余未填充像素: {remain} ({remain_percent:.1f}%)")
                    if remain == 0:
                        print(f"        ✅ 波段{b+1}填补完成!")
                        break

                filled_all[b] = filled
                processing_stats.append(band_stats)

            # Save result
            profile.update(dtype=rasterio.float32)
            with rasterio.open(output_path, 'w', **profile) as dst:
                dst.write(filled_all)
            
            print(f"💾 插值结果已保存: {output_path}")
            
            # Calculate final statistics
            final_stats = []
            for b in range(filled_all.shape[0]):
                band_data = filled_all[b]
                missing_mask = band_data == nodata
                missing_count = np.sum(missing_mask)
                missing_percent = (missing_count / total_pixels) * 100
                
                # Calculate band statistics
                valid_data = band_data[band_data != nodata]
                if len(valid_data) > 0:
                    band_mean = np.mean(valid_data)
                    band_std = np.std(valid_data)
                    band_min = np.min(valid_data)
                    band_max = np.max(valid_data)
                else:
                    band_mean = band_std = band_min = band_max = 0
                
                final_stats.append({
                    "band": b + 1,
                    "missing_pixels": int(missing_count),
                    "missing_percent": round(missing_percent, 2),
                    "filled_pixels": int(total_pixels - missing_count),
                    "filled_percent": round(100 - missing_percent, 2),
                    "statistics": {
                        "mean": round(band_mean, 4),
                        "std": round(band_std, 4),
                        "min": round(band_min, 4),
                        "max": round(band_max, 4)
                    }
                })
            
            # Overall statistics
            total_filled_pixels = sum(stat["filled_pixels"] for stat in final_stats)
            total_possible_pixels = total_pixels * img_all.shape[0]
            overall_fill_percent = (total_filled_pixels / total_possible_pixels) * 100
            
            print(f"\n📊 插值统计摘要:")
            print(f"   总填充像素: {total_filled_pixels:,} / {total_possible_pixels:,}")
            print(f"   总体填充率: {overall_fill_percent:.1f}%")
            
            result_data = {
                "status": "空间插值完成",
                "output_path": output_path,
                "interpolation_method": "IDW+Kriging混合插值",
                "parameters": {
                    "idw_k": idw_k,
                    "idw_power": idw_power,
                    "variogram_model": variogram_model,
                    "block_size": block_size,
                    "max_iter": max_iter,
                    "expand_k": expand_k
                },
                "input_statistics": missing_stats,
                "processing_statistics": processing_stats,
                "final_statistics": final_stats,
                "overall_summary": {
                    "total_filled_pixels": total_filled_pixels,
                    "total_possible_pixels": total_possible_pixels,
                    "overall_fill_percent": round(overall_fill_percent, 2),
                    "bands_processed": img_all.shape[0]
                }
            }
            
            return result_data
            
        except Exception as e:
            import traceback
            error_msg = f"空间插值失败: {str(e)}"
            print(f"❌ {error_msg}")
            return {
                "error": error_msg,
                "traceback": traceback.format_exc()
            }
