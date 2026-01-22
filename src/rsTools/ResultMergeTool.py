from crewai.tools import BaseTool
from typing import Optional, Dict, List
from pydantic import BaseModel, Field
import rasterio
import numpy as np
import os


class ResultMergeToolSchema(BaseModel):
    """Schema for ResultMergeTool input"""
    input_results: List[Dict] = Field(description="List of input results with path, name, and optional label")
    output_path: str = Field(description="Path for output merged result")
    priority_order: Optional[List[str]] = Field(default=None, description="Priority order for merging")


class ResultMergeTool(BaseTool):
    name: str = "Result Merge Tool"
    description: str = """Merge multiple binary/single-class segmentation results into a single multi-class raster image.
    Input format: input_results should be a list where each element contains:
    - path (required): File path to the segmentation result.
    - name (required): Class name.
    - label (optional): Class label (integer). If not provided, labels are auto-assigned starting from 1.
    Example: [{"name": "tidal flats", "path": "/tmp/tidal.tif"}, {"name": "salt marshes", "path": "/tmp/salt.tif"}]
    """
    args_schema: type[BaseModel] = ResultMergeToolSchema

    def _run(
        self,
        input_results: List[Dict],
        output_path: str,
        priority_order: List[str] = None
    ) -> dict:

        """
        Parameters:
            input_results (List[Dict]): List of input results, where each element is a dictionary containing:
                - "path" (str, required): File path of the input raster (GeoTIFF).
                - "name" (str, required): Class name, e.g., "tidalFlat", "salt marshes".
                - "label" (int, optional): Integer code corresponding to the class, e.g., 1, 2, 3.
                  If not provided, labels will be automatically assigned starting from 1.
            output_path (str): File path to save the merged multi-class result (GeoTIFF).
            priority_order (List[str], optional): List defining the priority order of classes. 
                If provided, classes appearing earlier in the list will take precedence 
                when overlaps occur. Classes not in the list are processed last.
        
        Example:
            input_results = [
                {"name": "tidal flats", "path": "/tmp/tidal.tif"},
                {"name": "salt marshes", "path": "/tmp/salt.tif", "label": 2}
            ]
        """
        try:
            if not input_results:
                return {"error": "没有输入结果"}

            # 如果结果文件已存在，先删除旧文件
            if os.path.exists(output_path):
                print(f"⚠️ 发现旧的合并结果，正在删除: {output_path}")
                try:
                    os.remove(output_path)
                    print(f"✅ 已删除旧文件，准备生成新结果")
                except Exception as e:
                    print(f"❌ 删除旧文件失败: {e}")

            # ✅ 自动为缺少 label 的结果生成标签
            for i, res in enumerate(input_results):
                if "label" not in res:
                    res["label"] = i + 1  # 从1开始编号
                    print(f"⚠️ 为 '{res['name']}' 自动分配标签: {res['label']}")

            # 按优先级排序
            if priority_order:
                input_results.sort(
                    key=lambda x: priority_order.index(x["name"]) 
                    if x["name"] in priority_order else len(priority_order)
                )

            print(f"🔄 开始合并 {len(input_results)} 个结果...")
            
            # 读取第一个影像作为基准
            with rasterio.open(input_results[0]["path"]) as src:
                height, width = src.height, src.width
                crs = src.crs
                transform = src.transform

            # 初始化最终结果
            final_result = np.zeros((height, width), dtype=np.uint8)

            # 按优先级合并 - 优化：批量处理
            for i, res in enumerate(input_results):
                print(f"   处理 {i+1}/{len(input_results)}: {res['name']}")
                with rasterio.open(res["path"]) as src:
                    data = src.read(1)
                    mask = data > 0
                    final_result[mask] = res["label"]

            # 保存最终多分类影像
            print(f"💾 保存合并结果到: {output_path}")
            with rasterio.open(
                output_path,
                "w",
                driver="GTiff",
                height=height,
                width=width,
                count=1,
                dtype=np.uint8,
                crs=crs,
                transform=transform,
                compress='lzw'  # 添加压缩减少文件大小
            ) as dst:
                dst.write(final_result, 1)

            # # 删除中间单分类 tifs
            # for res in input_results:
            #     if os.path.exists(res["path"]):
            #         os.remove(res["path"])

            # 返回映射信息
            label_map = {res["label"]: res["name"] for res in input_results}
            return {"status": "合并完成", "output_path": output_path, "label_map": label_map}

        except Exception as e:
            return {"error": str(e)}