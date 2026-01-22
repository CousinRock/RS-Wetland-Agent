from crewai.tools import BaseTool
from typing import Optional, Dict, List
from pydantic import BaseModel, Field
from geoai import change_detection
import os

class ChangeDetectionToolSchema(BaseModel):
    """Schema for ChangeDetectionTool input"""
    image1_path: str = Field(description="Path to the first (earlier) image")
    image2_path: str = Field(description="Path to the second (later) image")
    output_path: str = Field(description="Output path for binary change mask")
    target_size: Optional[int] = Field(default=1024, description="Target size for processing")
    sam_model_type: Optional[str] = Field(default="vit_h", description="SAM model type - vit_h, vit_l, or vit_b")
    change_confidence_threshold: Optional[int] = Field(default=145, description="Confidence threshold")
    points_per_side: Optional[int] = Field(default=32, description="Points per side for mask generation")
    stability_score_thresh: Optional[float] = Field(default=0.95, description="Stability score threshold")
    export_probability: Optional[bool] = Field(default=True, description="Whether to export probability map")
    export_instance_masks: Optional[bool] = Field(default=True, description="Whether to export instance masks")


class ChangeDetectionTool(BaseTool):
    name: str = "Change Detection Tool"
    description: str = """Change Detection Tool. Detects changes between two temporal remote sensing images using advanced instance segmentation.
    Outputs binary masks, probability maps, and instance-level change detection results.
    Ideal for monitoring land cover changes, urban development, vegetation dynamics, wetland changes, etc.
    Parameters: target_size (default 1024), sam_model_type (vit_h/vit_l/vit_b, default vit_h),
    change_confidence_threshold (default 145), points_per_side (default 32), stability_score_thresh (default 0.95)"""
    args_schema: type[BaseModel] = ChangeDetectionToolSchema

    def _run(
        self,
        image1_path: str,
        image2_path: str,
        output_path: str,
        target_size: Optional[int] = None,
        sam_model_type: Optional[str] = None,
        change_confidence_threshold: Optional[int] = None,
        points_per_side: Optional[int] = None,
        stability_score_thresh: Optional[float] = None,
        export_probability: Optional[bool] = None,
        export_instance_masks: Optional[bool] = None,
    ) -> dict:
        """
        Execute change detection between two temporal images.
        
        Args:
            image1_path: Path to the first (earlier) image
            image2_path: Path to the second (later) image
            output_path: Output path for binary change mask
            target_size: Target size for processing (default: 1024)
            sam_model_type: SAM model type - vit_h, vit_l, or vit_b (default: vit_h)
            change_confidence_threshold: Confidence threshold (default: 145)
            points_per_side: Points per side for mask generation (default: 32)
            stability_score_thresh: Stability score threshold (default: 0.95)
            export_probability: Whether to export probability map (default: True)
            export_instance_masks: Whether to export instance masks (default: True)
            
        Returns:
            Dictionary with detection results and output paths
        """
        try:  
            # Validate input files
            if not os.path.exists(image1_path):
                return {"error": f"第一张影像不存在: {image1_path}"}
            if not os.path.exists(image2_path):
                return {"error": f"第二张影像不存在: {image2_path}"}
            
            # Set default parameters
            target_size = target_size or 1024
            sam_model_type = sam_model_type or "vit_h"
            change_confidence_threshold = change_confidence_threshold or 145
            points_per_side = points_per_side or 32
            stability_score_thresh = stability_score_thresh or 0.95
            export_probability = export_probability if export_probability is not None else True
            export_instance_masks = export_instance_masks if export_instance_masks is not None else True
            
            # Create output directory

            
            # Generate related output paths based on the main output path
            base_name = os.path.splitext(output_path)[0]
            binary_path = output_path
            prob_path = f"{base_name}_probability.tif" if export_probability else None
            instance_path = f"{base_name}_instances.tif" if export_instance_masks else None
            
            # Initialize change detection
            print(f"🔍 初始化变化检测 (模型: {sam_model_type})...")
            detector = change_detection.ChangeDetection(sam_model_type=sam_model_type)
            
            # Configure parameters
            detector.set_hyperparameters(
                change_confidence_threshold=change_confidence_threshold,
                use_normalized_feature=True,
                bitemporal_match=True,
            )
            
            detector.set_mask_generator_params(
                points_per_side=points_per_side,
                stability_score_thresh=stability_score_thresh,
            )
            
            print(f"📊 运行变化检测:")
            print(f"   时相1: {os.path.basename(image1_path)}")
            print(f"   时相2: {os.path.basename(image2_path)}")
            print(f"   输出路径: {binary_path}")
            
            # Build detection parameters
            detect_params = {
                "output_path": binary_path,
                "target_size": target_size,
                "return_detailed_results": True,
                "return_results": False,
            }
            
            # Add optional exports
            if export_probability and prob_path:
                detect_params["export_probability"] = True
                detect_params["probability_output_path"] = prob_path
            
            if export_instance_masks and instance_path:
                detect_params["export_instance_masks"] = True
                detect_params["instance_masks_output_path"] = instance_path
            
            # Run detection with all outputs (NO visualization)
            results = detector.detect_changes(
                image1_path,
                image2_path,
                **detect_params
            )
            
            # Extract summary information
            total_instances = results['summary']['total_masks']
            image_shape = results['summary']['original_shape']
            
            print(f"✅ 变化检测完成!")
            print(f"   影像尺寸: {image_shape}")
            print(f"   检测到变化实例数: {total_instances}")
            
            # Build statistics
            statistics = {}
            if "statistics" in results and results["statistics"]:
                for metric, stats in results["statistics"].items():
                    statistics[metric] = {
                        "mean": round(stats['mean'], 3),
                        "std": round(stats['std'], 3)
                    }
            
            # Get top instances info
            top_instances = []
            if "masks" in results and len(results["masks"]) > 0:
                for i, mask in enumerate(results["masks"][:5]):
                    top_instances.append({
                        "rank": i + 1,
                        "mask_id": mask['mask_id'],
                        "iou": round(mask['iou_pred'], 3),
                        "stability": round(mask['stability_score'], 3),
                        "area": int(mask['area'])
                    })
            
            # Build output files dict
            output_files = {"binary_mask": binary_path}
            if prob_path and os.path.exists(prob_path):
                output_files["probability_map"] = prob_path
            if instance_path and os.path.exists(instance_path):
                output_files["instance_masks"] = instance_path
            
            result_data = {
                "status": "变化检测完成",
                "output_path": binary_path,  # 主输出路径
                "output_files": output_files,
                "input_images": {
                    "image1": image1_path,
                    "image2": image2_path
                },
                "detection_info": {
                    "total_change_instances": total_instances,
                    "image_shape": image_shape,
                    "model_type": sam_model_type
                },
                "configuration": {
                    "confidence_threshold": change_confidence_threshold,
                    "points_per_side": points_per_side,
                    "stability_threshold": stability_score_thresh,
                    "target_size": target_size
                },
                "statistics": statistics,
                "top_instances": top_instances
            }
            
            return result_data
            
        except ImportError as e:
            return {
                "error": "geoai库未安装，请使用以下命令安装: pip install geoai",
                "details": str(e)
            }
        except Exception as e:
            import traceback
            error_msg = f"变化检测失败: {str(e)}"
            print(f"❌ {error_msg}")
            return {
                "error": error_msg,
                "traceback": traceback.format_exc()
            }