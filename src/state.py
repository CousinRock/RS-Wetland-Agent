from typing import TypedDict, List

class State(TypedDict):
    user_task: str = ""
    files: List[str] = []  # 待处理的原始影像文件
    chat_mode:str = "" # 处理模式
    processed_files: List[str]  # 已处理的原始影像文件
    unprocessed_origin_files: List[str]  # 未成功处理的原始影像文件
    results: List[str]  # 存储处理结果（后续需确保是字典，避免之前的类型错误）
    prompt: str = ""
    is_all_processed: bool = False  # 标记是否全部处理完成
    summary_text: str = ""
    task_plan: str = "" #智能体执行计划
    is_memory_initialized: bool = False # 标记记忆是否已初始化
    prompt_tokens: int = 0  # 使用的 prompt tokens 数量
    completion_tokens: int = 0  # 使用的 completion tokens 数量