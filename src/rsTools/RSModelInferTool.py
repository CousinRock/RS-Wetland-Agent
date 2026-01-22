from crewai.tools import BaseTool
from typing import Optional, Dict
from pydantic import BaseModel, Field
import rasterio
import os
import geoai

from util import ModelRegistry


class RSModelInferToolSchema(BaseModel):
    """Schema for RSModelInferTool input"""
    input_image_path: str = Field(description="Path to input remote sensing image")
    output_path: str = Field(description="Path for output inference result")
    model_name: str = Field(description="Name of the model to use for inference")
    window_size: Optional[int] = Field(default=128, description="Window size for processing (default: 128)")
    overlap: Optional[int] = Field(default=64, description="Overlap between windows (default: 64)")
    batch_size: Optional[int] = Field(default=8, description="Batch size for processing (default: 8)")
    confidence_threshold: Optional[float] = Field(default=0.95, description="Confidence threshold for instance segmentation (default: 0.95)")
    extra_params: Optional[Dict] = Field(default={}, description="Additional parameters for the model")


class ModelListToolSchema(BaseModel):
    """Schema for ModelListTool input"""
    pass  # No parameters needed for this tool


class ModelListTool(BaseTool):
    name: str = "Model List Tool"
    description: str = "获取当前可用的模型信息（名称、任务类型、架构、编码器等）"
    args_schema: type[BaseModel] = ModelListToolSchema

    def _run(self) -> dict:
        try:
            registry = ModelRegistry()
            models = registry.get_model_info()
            if not models:
                return {"error": "未找到模型信息"}
            return {"available_models": models}
        except Exception as e:
            return {"error": str(e)}

class RSModelInferTool(BaseTool):
    name: str = "RS Model Infer Tool"
    description: str = """Using the pretrain model remote sensing model to execute remote sensing model inference with configurable parameters. 
    Supports semantic segmentation and instance segmentation models.
    Parameters: window_size (default 128), overlap (default 64), batch_size (default 8), 
    confidence_threshold (only for instance segmentation, default 0.95)"""
    args_schema: type[BaseModel] = RSModelInferToolSchema

    def _run(
        self,
        input_image_path: str,
        output_path: str,
        model_name: str,  
        window_size: Optional[int] = None,
        overlap: Optional[int] = None,
        batch_size: Optional[int] = None,
        confidence_threshold: Optional[float] = None,
        extra_params: Optional[Dict] = None
    ) -> dict:
        try:
            if not os.path.exists(input_image_path):
                return {"error": f"影像路径不存在: {input_image_path}"}

            # 读取影像信息
            with rasterio.open(input_image_path) as src:
                width, height = src.width, src.height
                num_channels = src.count
                crs = str(src.crs) if src.crs else None

            # 选择模型
            registry = ModelRegistry()
            models = registry.get_model_info()
            if not models or model_name not in models:
                return {"error": f"未找到模型: {model_name}"}

            model_info = models[model_name]
            task_type = model_info.get("task")
            
            # 构建基础参数
            params = {
                "input_path": input_image_path,
                "output_path": output_path,
                "width": width,
                "height": height,
                "num_channels": num_channels,
                "crs": crs,
                "window_size": window_size or 128,  # 默认值128
                "overlap": overlap or 64,           # 默认值64
                "batch_size": batch_size or 8       # 默认值8
            }
            
            # 只有实例分割模型才添加置信度阈值参数
            if task_type == "instance segmentation" and confidence_threshold is not None:
                params["confidence_threshold"] = confidence_threshold
            elif task_type == "instance segmentation":
                params["confidence_threshold"] = 0.95  # 实例分割的默认阈值
                
            # 添加额外参数
            if extra_params:
                params.update(extra_params)

            # 处理模型路径 - 确保路径是绝对路径
            model_path = model_info.get("path")
            if not os.path.isabs(model_path):
                # 查找项目根目录
                current_dir = os.path.dirname(os.path.abspath(__file__))
                project_root = os.path.dirname(current_dir)
                model_path = os.path.join(project_root, model_path)
            
            # 确保模型文件存在
            if not os.path.exists(model_path):
                return {"error": f"模型文件不存在: {model_path}"}
            
            print(f"DEBUG: 使用模型路径: {model_path}")

            params.update({
                "model_path": model_path,
                "architecture": model_info.get("architecture"),
                "encoder_name": model_info.get("encoder_name")
            })
            
            print(f"DEBUG: 传递参数: {params}")

            # 执行推理
            if task_type == "semantic segmentation":
                geoai.semantic_segmentation(**params)
            elif task_type == "instance segmentation":
                geoai.instance_segmentation(**params)
            else:
                raise ValueError(f"不支持的任务类型: {task_type}")

            return {
                "model_name": model_name,
                "model_info": model_info,
                "status": "推理完成",
                "output_path": output_path,
                "used_params": params
            }

        except Exception as e:
            return {"error": str(e)}