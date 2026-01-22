from crewai.tools import BaseTool
from typing import Optional, Dict, List
from pydantic import BaseModel, Field
import os


class SaveResultToolSchema(BaseModel):
    """Schema for SaveResultTool input"""
    temp_file_paths: List[str] = Field(description="List of temporary file paths to save")
    output_directory: Optional[str] = Field(default="results", description="Target directory for permanent storage")


class SaveResultTool(BaseTool):
    name: str = "Save Result Tool"
    description: str = "Save analysis results from temporary paths to permanent storage locations"
    args_schema: type[BaseModel] = SaveResultToolSchema

    def _run(self, temp_file_paths: List[str], output_directory: str = "results") -> dict:
        """
        Save temporary result files to permanent storage
        
        Args:
            temp_file_paths: List of temporary file paths to save
            output_directory: Target directory for permanent storage (default: "results")
        
        Returns:
            dict: Status and saved file information
        """
        try:
            import shutil
            from datetime import datetime
            
            # Ensure output directory exists
            if not os.path.exists(output_directory):
                os.makedirs(output_directory, exist_ok=True)
            
            saved_files = []
            missing_files = []
            
            print(f"💾 开始保存 {len(temp_file_paths)} 个结果文件...")
            
            for i, temp_path in enumerate(temp_file_paths):
                if not os.path.exists(temp_path):
                    print(f"❌ 文件不存在: {temp_path}")
                    missing_files.append(temp_path)
                    continue
                
                # Generate permanent filename with timestamp
                filename = os.path.basename(temp_path)
                name, ext = os.path.splitext(filename)
                permanent_filename = f"{name}{ext}"
                permanent_path = os.path.join(output_directory, permanent_filename)
                
                # 检查是否已经保存过，避免重复保存
                if os.path.exists(permanent_path):
                    print(f"⚠️ 文件已存在，跳过: {permanent_path}")
                    saved_files.append({
                        "original_path": temp_path,
                        "saved_path": permanent_path,
                        "filename": permanent_filename,
                        "status": "已存在"
                    })
                    continue
                
                # Copy file to permanent location
                print(f"   保存 {i+1}/{len(temp_file_paths)}: {filename}")
                shutil.copy2(temp_path, permanent_path)
                
                saved_files.append({
                    "original_path": temp_path,
                    "saved_path": permanent_path,
                    "filename": permanent_filename,
                    "status": "已保存"
                })
            
            # Check if any files were actually saved or existed
            if len(saved_files) == 0:
                if len(missing_files) > 0:
                    error_msg = f"❌ 保存失败: {len(missing_files)} 个文件不存在"
                    print(error_msg)
                    return {
                        "error": error_msg,
                        "missing_files": missing_files,
                        "output_directory": output_directory
                    }
                else:
                    return {
                        "error": "没有可保存的文件",
                        "output_directory": output_directory
                    }
            
            print(f"✅ 保存完成，共处理 {len(saved_files)} 个文件")
            
            result = {
                "status": "保存完成",
                "saved_files": saved_files,
                "output_directory": output_directory,
                "total_files": len(saved_files)
            }
            
            # Add warning if some files were missing
            if len(missing_files) > 0:
                result["warning"] = f"{len(missing_files)} 个文件不存在，已跳过"
                result["missing_files"] = missing_files
                print(f"⚠️ 警告: {len(missing_files)} 个文件不存在")
            
            return result
            
        except Exception as e:
            return {"error": f"保存失败: {str(e)}"}