from crewai.tools import BaseTool
from typing import Optional, Dict, List
from pydantic import BaseModel, Field
import json
import os

class RSToolsDocumentationTool(BaseTool):
    """
    Tool for querying remote sensing tools documentation.
    
    This tool reads from rs_tools_des.json and returns information about all available
    remote sensing processing tools, including their names and descriptions.
    
    The tool automatically returns a comprehensive list of all available tools without
    requiring any parameters.
    """
    
    name: str = "RS Tools Documentation Tool"
    description: str = """Query the remote sensing tools documentation library to get information about all available tools.

    This tool returns a complete list of all available remote sensing processing tools with
    their names and descriptions. No parameters are required - simply call the tool to get
    the full documentation.

    Useful for planning agents to understand available remote sensing processing tools and
    their capabilities before creating execution plans.
    
    Example usage: Simply call RSToolsDocumentationTool() without any parameters to retrieve
    all tools information.
    """
    


    def _load_documentation(self) -> Dict:
        """
        Load the tools documentation JSON file.
        
        Returns:
            Dict: Parsed JSON content or error dictionary
        """
        # Get the project root directory (two levels up from baseTools)
        current_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(os.path.dirname(current_dir))
        config_path = os.path.join(project_root, "config", "rs_tools_des.json")
        
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except FileNotFoundError:
            return {"error": f"Documentation file not found: {config_path}"}
        except json.JSONDecodeError as e:
            return {"error": f"JSON parsing error: {str(e)}"}

    def _run(self) -> dict:
        """
        Query remote sensing tools documentation.

        Returns all available tools with their names and descriptions from rs_tools_des.json.

        Returns:
            dict: Dictionary containing:
                - total_tools: Number of available tools
                - tools: Dictionary mapping tool keys to their name and description
        """
        try:
            doc = self._load_documentation()
            if "error" in doc:
                return doc

            # Return summary of all tools
            tools_summary = {}
            for tool_key, tool_info in doc.items():
                tools_summary[tool_key] = {
                    "name": tool_info.get("name", ""),
                    "description": tool_info.get("description", ""),
                    "skill": tool_info.get("skill", "")
                }

            return {
                "total_tools": len(tools_summary),
                "tools": tools_summary
            }

        except Exception as e:
            return {"error": f"Query failed: {str(e)}"}
