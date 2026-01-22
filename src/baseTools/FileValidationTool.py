from crewai.tools import BaseTool
from typing import List, Dict, Optional
from pydantic import BaseModel, Field
import os
import glob


class FileValidationToolSchema(BaseModel):
    """Schema for FileValidationTool input"""
    file_paths: List[str] = Field(description="List of file paths to validate")
    check_patterns: Optional[List[str]] = Field(default=None, description="Optional glob patterns to check for additional files")
    base_directory: Optional[str] = Field(default=None, description="Base directory to search for files")


class FileValidationTool(BaseTool):
    name: str = "FileValidationTool"
    description: str = (
        "MANDATORY tool to validate that output files actually exist on the filesystem.\n"
        "You MUST use this tool to verify ALL claimed output files before marking task as complete.\n"
        "\n"
        "Usage:\n"
        "1. Extract ALL file paths from execution results\n"
        "2. Call this tool with: file_paths=[list of ALL file paths]\n"
        "3. Review the results:\n"
        "   - existing_files: files that exist\n"
        "   - missing_files: files that DON'T exist\n"
        "   - all_files_exist: True if ALL files exist\n"
        "\n"
        "Critical: If ANY files are in missing_files, the task is INCOMPLETE!\n"
        "\n"
        "Parameters:\n"
        "- file_paths: REQUIRED - list of file paths to validate\n"
        "- check_patterns: optional glob patterns for additional files\n"
        "- base_directory: optional base directory to search"
    )
    args_schema: type[BaseModel] = FileValidationToolSchema

    def _run(
        self,
        file_paths: List[str],
        check_patterns: List[str] = None,
        base_directory: str = None
    ) -> Dict:
        """
        Validate that specified files exist on the filesystem.
        
        Args:
            file_paths: List of file paths to check for existence
            check_patterns: Optional list of glob patterns to search for additional files
            base_directory: Optional base directory to search in
            
        Returns:
            dict: Validation results with existing files, missing files, and statistics
        """
        try:
            print(f"🔍 Validating {len(file_paths)} file paths...")
            
            existing_files = []
            missing_files = []
            
            # Check each specified file path
            for file_path in file_paths:
                if os.path.exists(file_path) and os.path.isfile(file_path):
                    existing_files.append(file_path)
                    print(f"✅ Found: {file_path}")
                else:
                    missing_files.append(file_path)
                    print(f"❌ Missing: {file_path}")
            
            # Check for additional files using patterns if provided
            additional_files = []
            if check_patterns:
                print(f"🔍 Checking patterns: {check_patterns}")
                search_dir = base_directory or os.getcwd()
                
                for pattern in check_patterns:
                    # Create full pattern path
                    if base_directory:
                        full_pattern = os.path.join(base_directory, pattern)
                    else:
                        full_pattern = pattern
                    
                    # Find matching files
                    matches = glob.glob(full_pattern, recursive=True)
                    for match in matches:
                        if os.path.isfile(match) and match not in existing_files:
                            additional_files.append(match)
                            print(f"➕ Additional: {match}")
            
            # Calculate statistics
            total_checked = len(file_paths)
            total_existing = len(existing_files)
            total_missing = len(missing_files)
            total_additional = len(additional_files)
            existence_rate = (total_existing / total_checked * 100) if total_checked > 0 else 0
            
            print(f"📊 Validation complete: {total_existing}/{total_checked} files exist ({existence_rate:.1f}%)")
            
            result = {
                "status": "success",
                "validation_summary": {
                    "total_checked": total_checked,
                    "existing_files": total_existing,
                    "missing_files": total_missing,
                    "additional_files": total_additional,
                    "existence_rate": round(existence_rate, 1)
                },
                "existing_files": existing_files,
                "missing_files": missing_files,
                "additional_files": additional_files,
                "all_files_exist": len(missing_files) == 0
            }
            
            # Add warning if files are missing
            if missing_files:
                result["warning"] = f"{len(missing_files)} files are missing or inaccessible"
            
            return result
            
        except Exception as e:
            import traceback
            error_msg = f"File validation failed: {str(e)}"
            print(f"❌ {error_msg}")
            return {
                "status": "error",
                "error": error_msg,
                "traceback": traceback.format_exc(),
                "all_files_exist": False
            }
