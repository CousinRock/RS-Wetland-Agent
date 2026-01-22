from crewai.tools import BaseTool
from typing import Optional, Dict, List
from pydantic import BaseModel, Field
import json
import os


class RSToolSkillQuerySchema(BaseModel):
    tool_keys: Optional[List[str]] = Field(
        default=None,
        description=(
            "Optional list of tool keys to query. "
            "If None, return skills for all tools."
        )
    )


class RSToolSkillQueryTool(BaseTool):
    """
    Tool for loading and reading skill documentation (.md files)
    associated with remote sensing tools.
    """

    name: str = "RS Tool Skill Query Tool"
    description: str = (
        "Loads and returns detailed skill documentation for remote sensing tools. "
        "Each tool has an associated markdown skill file describing its capability, "
        "use cases, constraints, and recommended scenarios. "
        "Use this tool to understand how and when a specific tool should be applied."
    )

    args_schema: type[BaseModel] = RSToolSkillQuerySchema

    # ---------- internal helpers ----------

    def _project_root(self) -> str:
        current_dir = os.path.dirname(os.path.abspath(__file__))
        return os.path.dirname(os.path.dirname(current_dir))

    def _load_tools_config(self) -> Dict:
        config_path = os.path.join(
            self._project_root(), "config", "rs_tools_des.json"
        )
        with open(config_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _read_skill_file(self, skill_path: str) -> str:
        abs_path = os.path.join(self._project_root(), "src", skill_path)

        if not os.path.exists(abs_path):
            return f"[ERROR] Skill file not found: {abs_path}"

        with open(abs_path, "r", encoding="utf-8") as f:
            return f.read()

    # ---------- main entry ----------

    def _run(self, tool_keys: Optional[List[str]] = None) -> dict:
        """
        Query skill documentation for one or more tools.

        Returns:
            dict:
              - total_tools
              - skills: {
                    tool_key: {
                        name,
                        description,
                        skill_path,
                        skill_content
                    }
                }
        """
        try:
            print("📕📕📕读取skill文档，工具列表参数：", tool_keys)
            tools_config = self._load_tools_config()

            # Decide which tools to load
            if tool_keys is None:
                selected_tools = tools_config
            else:
                selected_tools = {
                    k: v for k, v in tools_config.items() if k in tool_keys
                }
            print("🚀🚀🚀Selected tools for skill query:", list(selected_tools.keys()))
            skills = {}
            for tool_key, tool_info in selected_tools.items():
                skill_path = tool_info.get("skill")
                skill_content = (
                    self._read_skill_file(skill_path) if skill_path else ""
                )

                skills[tool_key] = {
                    "name": tool_info.get("name", ""),
                    "description": tool_info.get("description", ""),
                    "skill_path": skill_path,
                    "skill_content": skill_content
                }

            return {
                "total_tools": len(skills),
                "skills": skills
            }

        except Exception as e:
            return {
                "error": f"Skill query failed: {str(e)}"
            }
