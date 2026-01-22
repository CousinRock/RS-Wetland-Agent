from crewai.tools import BaseTool
from pydantic import BaseModel, Field
from typing import Optional, Dict
import rasterio
from rasterio.mask import mask
import geopandas as gpd
import ee
import geemap
import tempfile
import os


class ClipImageToolSchema(BaseModel):
    """Schema for GEE-based raster clipping tool"""
    input_raster_path: str = Field(
        description="Path to input raster (GeoTIFF) to be clipped"
    )
    roi_asset_id: str = Field(
        description="Earth Engine FeatureCollection asset ID used as ROI"
    )
    output_path: Optional[str] = Field(
        default=None,
        description="Path to save clipped raster. If None, overwrite input raster"
    )
    nodata: Optional[float] = Field(
        default=None,
        description="Optional nodata value to use in output raster"
    )
    verbose: Optional[bool] = Field(
        default=True,
        description="Whether to print progress messages"
    )


class ClipImageTool(BaseTool):
    name: str = "GEE Clip Raster Tool"
    description: str = (
        "Clip a raster image using a FeatureCollection ROI from Google Earth Engine.\n"
        "The tool will automatically export the ROI to a temporary shapefile, "
        "perform clipping using rasterio, and clean up temporary files.\n"
        "Parameters: input_raster_path, roi_asset_id, output_path (optional), nodata (optional)."
    )
    args_schema: type[BaseModel] = ClipImageToolSchema

    def _run(
        self,
        input_raster_path: str,
        roi_asset_id: str,
        output_path: Optional[str] = None,
        nodata: Optional[float] = None,
        verbose: bool = True,
        extra_params: Optional[Dict] = None
    ) -> dict:
        """
        Clip a raster using a GEE FeatureCollection ROI.

        Args:
            input_raster_path (str): Path to the raster to clip
            roi_asset_id (str): GEE FeatureCollection asset ID
            output_path (str, optional): Path to save clipped raster. If None, overwrite input
            nodata (float, optional): nodata value for output raster
            verbose (bool): whether to print progress

        Returns:
            dict: status, input/output paths, and info about clipping
        """
        try:
            # 1️⃣ 初始化 GEE（从环境变量获取 project）
            project = os.environ.get("GEE_PROJECT")
            if verbose:
                print(f"🌎 Initializing GEE with project: {project}")
            ee.Authenticate()
            ee.Initialize(project=project)

            # 2️⃣ 获取 ROI
            roi = ee.FeatureCollection(roi_asset_id)

            # 3️⃣ 临时目录存 shp
            with tempfile.TemporaryDirectory() as tmpdir:
                shp_path = os.path.join(tmpdir, "clip.shp")
                geemap.ee_to_shp(roi, shp_path)

                # 4️⃣ 读取 shp
                gdf = gpd.read_file(shp_path)

                # 5️⃣ 打开 raster
                with rasterio.open(input_raster_path) as src:
                    # CRS 对齐
                    if gdf.crs != src.crs:
                        gdf = gdf.to_crs(src.crs)

                    # 6️⃣ 执行裁剪
                    out_image, out_transform = mask(
                        src,
                        gdf.geometry,
                        crop=True,
                        nodata=nodata if nodata is not None else src.nodata
                    )

                    # 7️⃣ 更新 meta
                    out_meta = src.meta.copy()
                    out_meta.update({
                        "height": out_image.shape[1],
                        "width": out_image.shape[2],
                        "transform": out_transform,
                        "nodata": nodata if nodata is not None else src.nodata
                    })

                # 8️⃣ 输出路径处理
                if output_path is None:
                    output_path = input_raster_path

                with rasterio.open(output_path, "w", **out_meta) as dst:
                    dst.write(out_image)

            if verbose:
                print(f"✅ Raster clipped successfully: {output_path}")

            return {
                "status": "success",
                "input_raster": input_raster_path,
                "output_raster": output_path,
                "roi_asset_id": roi_asset_id
            }

        except Exception as e:
            import traceback
            error_msg = f"GEE Raster clipping failed: {str(e)}"
            print(f"❌ {error_msg}")
            return {
                "error": error_msg,
                "traceback": traceback.format_exc()
            }
