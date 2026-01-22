from crewai.tools import BaseTool
from multiclean import clean_array
from typing import Optional, Dict, List
from pydantic import BaseModel, Field
import numpy as np
import rasterio


class MultiCleanToolSchema(BaseModel):
    """Schema for MultiCleanTool input"""
    input_raster_path: str = Field(description="Path to input raster data")
    output_path: str = Field(description="Path for output cleaned raster")
    class_values: Optional[List[int]] = Field(default=[1, 2, 3, 4], description="Class values to process")
    smooth_edge_size: Optional[int] = Field(default=1, description="Size for edge smoothing")
    min_island_size: Optional[int] = Field(default=25, description="Minimum island size to keep")
    connectivity: Optional[int] = Field(default=8, description="Connectivity for morphological operations")
    fill_nan: Optional[bool] = Field(default=False, description="Whether to fill NaN values")
    extra_params: Optional[Dict] = Field(default={}, description="Additional parameters")


class MultiCleanTool(BaseTool):
    name: str = "Clean Classification Results"
    description: str = (
        "Clean and improve classification results by removing noise, small islands, and smoothing edges.\n"
        "Use this tool to clean merged classification results, remove isolated pixels, and improve map quality.\n"
        "Perfect for post-processing classification outputs to create cleaner, more professional maps.\n"
        "Parameters: "
        "input_raster_path (classification result to clean), "
        "output_path (cleaned output), "
        "class_values (default [1,2,3,4]), "
        "min_island_size (default 25), "
        "smooth_edge_size (default 1)"
    )
    args_schema: type[BaseModel] = MultiCleanToolSchema

    def _run(
        self,
        input_raster_path: str,
        output_path: str,
        class_values: list = None,
        smooth_edge_size: int = 1,
        min_island_size: int = 25,
        connectivity: int = 8,
        fill_nan: bool = False,
        extra_params: dict = None
    ) -> dict:
        """
        Perform morphological cleaning (multi-clean) on a multi-class raster image.

        Args:
            input_raster_path (str): Path to input classification raster (e.g., land cover).
            output_path (str): Path to save cleaned raster.
            class_values (list): List of class values to preserve (default: [1,2,3,4]).
            smooth_edge_size (int): Edge smoothing kernel size (default: 1).
            min_island_size (int): Minimum island size to keep (default: 25).
            connectivity (int): Connectivity for morphology (4 or 8, default: 8).
            fill_nan (bool): Whether to fill NaN regions (default: False).
            extra_params (dict): Any additional parameters.

        Returns:
            dict: Status, paths, cleaning parameters, and summary statistics.
        """
        try:

            if not class_values:
                class_values = [1, 2, 3, 4]

            print(f"🧹 Starting Multi-Class Morphological Cleaning...")
            print(f"   Input: {input_raster_path}")
            print(f"   Output: {output_path}")
            print(f"   Classes: {class_values}")
            print(f"   Smoothing edge size: {smooth_edge_size}")
            print(f"   Min island size: {min_island_size}")
            print(f"   Connectivity: {connectivity}")
            print(f"   Fill NaN: {fill_nan}")

            with rasterio.open(input_raster_path) as src:
                arr = src.read(1)  # assume 1-band classification mask
                nodata = src.nodata
                profile = src.profile.copy()

            # Clean with multi-clean
            cleaned = clean_array(
                arr,
                class_values=class_values,
                smooth_edge_size=smooth_edge_size,
                min_island_size=min_island_size,
                connectivity=connectivity,
                fill_nan=fill_nan
            )

            # Preserve nodata if present
            if nodata is not None:
                cleaned[arr == nodata] = nodata
                profile['nodata'] = nodata

            # Save to disk
            with rasterio.open(output_path, 'w', **profile) as dst:
                dst.write(cleaned.astype(profile['dtype']), 1)

            # Collect statistics
            original_unique, original_counts = np.unique(arr, return_counts=True)
            cleaned_unique, cleaned_counts = np.unique(cleaned, return_counts=True)
            summary = {
                "original_class_distribution": dict(zip(map(int, original_unique), map(int, original_counts))),
                "cleaned_class_distribution": dict(zip(map(int, cleaned_unique), map(int, cleaned_counts))),
                "num_changed_pixels": int(np.sum(arr != cleaned)),
                "total_pixels": int(arr.size)
            }

            print(f"✅ Cleaning complete. {summary['num_changed_pixels']} pixels changed.")

            return {
                "status": "success",
                "input_path": input_raster_path,
                "output_path": output_path,
                "parameters": {
                    "class_values": class_values,
                    "smooth_edge_size": smooth_edge_size,
                    "min_island_size": min_island_size,
                    "connectivity": connectivity,
                    "fill_nan": fill_nan
                },
                "summary": summary
            }
        except Exception as e:
            import traceback
            error_msg = f"Multi-class cleaning failed: {str(e)}"
            print(f"❌ {error_msg}")
            return {
                "error": error_msg,
                "traceback": traceback.format_exc()
            }