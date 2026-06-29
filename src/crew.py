import os
import asyncio
import tiktoken
from crewai import Agent, LLM, Task, Crew, Process,BaseLLM
from crewai.flow.flow import Flow, listen, start
from crewai.project import CrewBase, agent, crew, task
from crewai.utilities.paths import db_storage_path
from crewai.hooks import before_llm_call, after_llm_call
from dotenv import load_dotenv
from pydantic import BaseModel
from typing import Optional, List,Any, Dict,Union
from pathlib import Path

# 统一导入所有工具
from rsTools import (
    BandStackTool,
    ChangeDetectionTool,
    CloudDetectionTool,
    ConvLSTMPredictionTool,
    EdgeDetectionTool,
    ImageEnhancementTool,
    KMeansClusteringTool,
    LangSAMTool,
    MultiCleanTool,
    ResultMergeTool,
    RSModelInferTool,
    ModelListTool,
    SaveResultTool,
    SpatialInterpolationTool,
    SpectralIndexTool,
    SuperResolutionTool,
    ClipImageTool
)
from baseTools import (
    FileValidationTool,
    RSToolsDocumentationTool,
    RSToolSkillQueryTool
    
)
# from rag import knowledge_sources

# Load environment variables
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_API_BASE = os.getenv("OPENAI_API_BASE")
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
DEEPSEEK_API_BASE = os.getenv("DEEPSEEK_API_BASE")
OLLAMA_API_BASE = os.getenv("OLLAMA_API_BASE")

# LLM Model Configuration
MANAGER_MODEL = os.getenv("MANAGER_MODEL", "openai/gpt-4o-mini")
AGENT_MODEL = os.getenv("AGENT_MODEL", "ollama/gemma3")
PROMPT_MODEL = os.getenv("PROMPT_MODEL", "openai/gpt-4o-mini")
FUNCTION_CALLING_MODEL = os.getenv("FUNCTION_CALLING_MODEL", "ollama/gemma3")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
print('========================================')   
print('EMBEDDING_MODEL:',EMBEDDING_MODEL)
print('MANAGER_MODEL:',MANAGER_MODEL)
print('AGENT_MODEL:',AGENT_MODEL)
print('PROMPT_MODEL:',PROMPT_MODEL)
print('FUNCTION_CALLING_MODEL:',FUNCTION_CALLING_MODEL)
print('========================================')   

# 获取项目根目录
project_root = Path(__file__).parent
storage_dir = project_root / "memory_storage"
os.environ["CREWAI_STORAGE_DIR"] = str(storage_dir)

# ========================
# 🔥 钩子函数 + Token 统计
# ========================
# 定义付费模型列表
PAID_MODELS = ["gpt-4o-mini", "gpt-4.1-mini","gpt-4.1-mini-2025-04-14", "deepseek-chat","text-embedding-3-small"]

# Token 统计（改为全局可重置的字典，避免多次运行累计）
def reset_token_stats():
    """重置 Token 统计（每次运行 Crew 前调用）"""
    global token_stats
    token_stats = {"prompt_tokens": 0, "completion_tokens": 0}

# 初始化 Token 统计
reset_token_stats()

@before_llm_call
def track_paid_input_tokens(context):
    """只监控付费模型的输入 token"""
    model_name = getattr(context.llm, 'model', '') or ''
    
    if any(paid in model_name for paid in PAID_MODELS):
        encoding = tiktoken.get_encoding("cl100k_base")
        total_tokens = sum(
            len(encoding.encode(msg.get("content", "")))
            for msg in context.messages
        )
        token_stats["prompt_tokens"] += total_tokens
        print(f"📊 付费模型 {model_name} 输入 tokens: ~{total_tokens}")
    return None

@after_llm_call
def track_paid_output_tokens(context):
    """只监控付费模型的输出 token"""
    model_name = getattr(context.llm, 'model', '') or ''
    
    if any(paid in model_name for paid in PAID_MODELS) and context.response:
        encoding = tiktoken.get_encoding("cl100k_base")
        tokens = len(encoding.encode(context.response))
        token_stats["completion_tokens"] += tokens
        print(f"📊 付费模型 {model_name} 输出 tokens: ~{tokens}")
    return None
# =====================================================================


class SupportPrompt(BaseModel):
    user_task: str = ""
    files: list = []
    prompt: str = ""
    mode: str = "noProcess"
    chat_mode: str = ""
    is_memory_initialized: bool = False
    prompt_tokens: int = 0
    completion_tokens: int = 0

class SummarizationOutput(BaseModel):
    """
    总结任务的结构化输出，包含影像处理完成状态判断
    需要使用能结构化输出的模型
    """
    # 核心判断字段：是否全部处理完成
    is_all_processed: bool
    # 输入影像总数
    total_process_files: int
    # 已处理的影像列表
    processed_files: List[str]
    # 未处理的影像列表（若全部处理完成则为空）
    # 注意：unprocessed_files 只能包含真实的文件路径，不能包含错误信息
    unprocessed_files: List[str]
    # 原始总结文本（保留用户友好的描述）
    summary_text: str
    # 输出文件列表（用于验证结果完整性）
    output_files: Optional[List[str]] = None

    taskPlan: str = ""


class RSCrewFlow(Flow[SupportPrompt]):
    @start()
    def initializa_project(self):

        prompt = f"""
You are an expert AI workflow planner specialized in geospatial image processing and remote sensing knowledge expert.

Your task is to **restructure and format** the following user-provided task specification 
into a precise, structured, and executable workflow plan for an AI agent.  
The output should be formatted clearly in English, maintaining EXACTLY the same logic and 
steps as the original user request, but expressed in a standardized prompt-engineering style.
---

### 🧩 User Task Description
{self.state.user_task}

##Important:
If the user has not uploaded an image or is merely asking a question, simply return a step that only includes the user's question. 
Do not add any other steps or processes.

---

### 🎯 Your Objective
- **STRICTLY follow the user's original task** - do NOT add any steps, processes, or operations that are not explicitly mentioned in the user's request.
- Keep all technical details (file paths, process steps, update logic, filenames, etc.) exactly as provided by the user.
- Translate and reformat ONLY the logic that exists in the original task into clear, ordered steps suitable for automated execution.
- Use imperative tone ("Do this", "Check that") for each operation.
- Express each step with **purpose**, **action**, and **expected output** based on what the user actually requested.
- Include monitoring or status record instructions ONLY if the user explicitly mentioned them.

---

### 🚨 CRITICAL CONSTRAINTS
- **DO NOT add any steps that are not in the user's original request.**
- **DO NOT "enhance" or "improve" the workflow by adding preprocessing, validation, or other operations unless explicitly requested.**
- **DO NOT assume additional requirements or best practices** - stick strictly to what the user asked for.
- If the user's request is incomplete or unclear, format it as-is rather than adding missing pieces.

---

### 🧱 Output Format

Return the formatted workflow as a **Markdown-formatted structured task plan**, starting with:

**Refined Task Plan:**

Then, follow this structure:

1. **Output**
   - List only the output products that the user explicitly requested.

2. **Overall Objective**
   - Summarize exactly what the user wants to accomplish (from their original request).

3. **Execution Logic**
   - Break down ONLY the steps that the user described in their request.
   - Each step should include:
     - Step number and title (based on user's description)
     - Description of action (from user's request)
     - Output result (as specified by user)
     - Log/update requirement (only if user mentioned it)

4. **Completion Check**
   - Describe how to verify completion based on what the user requested.

5. **Finalization**
   - Instructions for final summary based on user's requirements.

---

### 🧠 Additional Rules
- Do not omit any user-provided content.
- Do not add any content that was not provided by the user.
- Use professional, technical English terminology while preserving the original meaning.
- Preserve the folder paths and file naming conventions exactly as provided.
- Format, restructure, and clarify - but do NOT expand or enhance the original request.

Now, format the user's task following the structure above, ensuring you include ONLY what the user actually requested.
"""

        prompt_llm = LLM(
            base_url=DEEPSEEK_API_BASE,
            api_key=DEEPSEEK_API_KEY,
            model=PROMPT_MODEL,
            temperature=0.1,
            timeout=120,
            max_retries=3
        )
        if self.state.mode == "noProcess":
            self.state.prompt = prompt_llm.call(prompt)
        print("prompt:",self.state.prompt)
        
        return "Project initialized"

    
    @listen(initializa_project)
    async def execute_project(self):
        if self.state.mode == "noProcess":
            crew = RSCrew()
            res = await crew.run_async(self.state.prompt, self.state.files,self.state.chat_mode,self.state.is_memory_initialized)
            prompt_tokens = crew.prompt_tokens
            completion_tokens = crew.completion_tokens
            self.state.prompt_tokens = prompt_tokens
            self.state.completion_tokens = completion_tokens
            
        else:   
            print('reProcess mode activated:',self.state.user_task)
            reCrew = ReRSCrew()
            res = await reCrew.run_async(self.state.user_task, self.state.files,self.state.chat_mode)
            # 获取 tokens 并存储到 state
            prompt_tokens = reCrew.prompt_tokens
            completion_tokens = reCrew.completion_tokens
            self.state.prompt_tokens = prompt_tokens
            self.state.completion_tokens = completion_tokens

        return res


@CrewBase
class RSCrew:
  
    agents_config = '../config/agents.yaml'
    tasks_config = '../config/tasks.yaml'

    def __init__(self):  
        # Initialize LLM
        self.llm = LLM(
            base_url=DEEPSEEK_API_BASE,
            api_key=DEEPSEEK_API_KEY,
            model=MANAGER_MODEL,
            temperature=0.1,
            timeout=300,
            max_retries=3
        )

        self.llm2 = LLM(
            base_url=OPENAI_API_BASE,
            api_key=OPENAI_API_KEY,
            model=AGENT_MODEL,
            temperature=0.1,
            timeout=120,
            max_retries=3
        )

    def manager(self) -> Agent:
        """Manager Agent - Workflow orchestration coordinator
        
        Coordinates the sequential workflow: planner → executor → summarizer
        """
        return Agent(
            config=self.agents_config['manager'],
            llm=self.llm,
            verbose=True,
            allow_delegation=True,       
        )

    @agent
    def planner_agent(self) -> Agent:
        """Planning Agent - Creates detailed execution plans from user requests
        
        Analyzes user requests, discovers resources, and creates actionable plans
        """
        return Agent(
            config=self.agents_config['planner_agent'],
            tools=[
                RSToolsDocumentationTool(),
                RSToolSkillQueryTool()
            ],
            llm=self.llm2,
            allow_delegation=False,
            verbose=True,
            memory=False,
            
        )

    @agent
    def rs_executor_agent(self) -> Agent:
        """Execution Agent - Executes remote sensing operations based on plans
        
        Equipped with all remote sensing tools to execute the planned workflow
        """
        return Agent(
            config=self.agents_config['rs_executor_agent'],
            tools=[
                FileValidationTool(),
                # Classification/Segmentation tools
                ModelListTool(),
                RSModelInferTool(),
                KMeansClusteringTool(),
                # LangSAMTool(),
                # Image processing tools
                EdgeDetectionTool(),
                ImageEnhancementTool(),
                SpectralIndexTool(),
                ChangeDetectionTool(),
                SpatialInterpolationTool(),
                MultiCleanTool(),
                SuperResolutionTool(),
                CloudDetectionTool(),
                # ConvLSTM prediction tool
                ConvLSTMPredictionTool(),
                # Post-processing tools
                ResultMergeTool(),
                SaveResultTool(),
                BandStackTool(),
                ClipImageTool()
            ],
            llm=self.llm2,
            allow_delegation=False,
            verbose=True,
            
        )

    @agent
    def summarizer_agent(self) -> Agent:
        """Summarization Agent - Analyzes results and creates user-friendly summaries
        
        Translates technical outputs into clear, actionable summaries for users
        """
        return Agent(
            config=self.agents_config['summarizer_agent'],
            tools=[
                FileValidationTool()
            ],
            llm=self.llm2,
            allow_delegation=False,
            verbose=True,
            
        )

    @task
    def planning_task(self) -> Task:
        """Planning task - Creates execution plan from user request"""
        return Task(
            config=self.tasks_config['planning_task'],
            agent=self.planner_agent(),
        )

    @task
    def execution_task(self) -> Task:
        """Execution task - Executes the planned operations"""
        return Task(
            config=self.tasks_config['execution_task'],
            agent=self.rs_executor_agent(),
            context = [self.planning_task()],
        )

    @task
    def summarization_task(self) -> Task:
        """Summarization task - Creates user-friendly summary"""
        return Task(
            config=self.tasks_config['summarization_task'],
            agent=self.summarizer_agent(),
            context = [self.planning_task(),self.execution_task()],
            output_pydantic = SummarizationOutput,
        )

    @crew
    def crew(self) -> Crew:
        """Create the crew with sequential workflow: planner → executor → summarizer → reviewer"""
        
        # Configure function calling LLM - 使用强模型确保工具调用准确
        # 这样可以防止智能体在处理大量图像时选错工具或遗漏文件
        function_calling_llm = LLM(
            # base_url=OPENAI_API_BASE,
            # api_key=OPENAI_API_KEY,
            model=FUNCTION_CALLING_MODEL, 
            temperature=0.1,  
            timeout=120
        )
        
        # Configure embedder (optional, for knowledge sources)
        embedder_config = {
            "provider": "openai",
            # "provider": "ollama",
            "config": {
                "model": EMBEDDING_MODEL,
                "api_key": OPENAI_API_KEY,
                "api_base": OPENAI_API_BASE
            }
        }
        
        return Crew(
            agents = self.agents,
            tasks = self.tasks,
            process = Process.hierarchical,
            manager_agent = self.manager(),
            function_calling_llm = function_calling_llm, 
            verbose = True,
            # Optional: enable for knowledge base features
            memory=True,
            embedder=embedder_config,
            # knowledge_sources=knowledge_sources 
            output_log_file="./evaluation/ProLog.txt",
            # tracing = True
            
        )

    async def run_async(self, user_task: str, file_path: list[str], mode:str, is_memory_initialized:bool):
        """
        执行多影像任务（逐文件处理）- 异步执行
        
        使用 kickoff_for_each_async 为每个文件创建独立任务
        每个文件都会单独处理一遍完整的流程
        """
         # 🔑 每次运行前重置 Token 统计（避免多次调用累计）
        reset_token_stats()

        print(f'🔄 Processing {len(file_path)} file(s) individually')
        print(f'📁 Files: {file_path}')

        storage_path = db_storage_path()
        print(f"CrewAI storage location: {storage_path}")
        
        # 使用异步的 kickoff_for_each 逐文件处理
        crew = self.crew()
        print('is_memory_initialized:',is_memory_initialized)
        if not is_memory_initialized:
            # Reset specific memory types
            crew.reset_memories(command_type='short')     # Short-term memory
            crew.reset_memories(command_type='long')      # Long-term memory
            crew.reset_memories(command_type='entity')    # Entity memory
        
        if mode == "single-chat":
            # 为每个文件创建独立的输入
            inputs_array = [
                {
                    "user_task": user_task,
                    "file_path": [file]  # 每个文件单独作为输入
                }
                for file in file_path
            ]
        else:
            inputs_array = [
                {
                    "user_task": user_task,
                    "file_path": file_path 
                }
            ]
        
        print(f'📋 Created {len(inputs_array)} input tasks')
        
        # 使用 kickoff_for_each_async 并行处理所有文件
        results = await crew.kickoff_for_each_async(inputs=inputs_array)
        
        print('RSCrew 付费模型 Token 消耗:', token_stats)
        print(f'📊 总计输入 Token: {token_stats["prompt_tokens"]}')
        print(f'📊 总计输出 Token: {token_stats["completion_tokens"]}')
        print(f'📊 总计 Token: {token_stats["prompt_tokens"] + token_stats["completion_tokens"]}')
        
        # 赋值给实例变量（保持原有逻辑）
        self.prompt_tokens = token_stats["prompt_tokens"]
        self.completion_tokens = token_stats["completion_tokens"]
        
        return results
    
    def run(self, user_task: str, file_path: list[str]):
        """
        同步包装器，调用异步方法
        """
        return asyncio.run(self.run_async(user_task, file_path))

@CrewBase
class ReRSCrew:
    agents_config = '../config/agents.yaml'
    tasks_config = '../config/tasks.yaml'

    def __init__(self):  
        # Initialize LLM
        self.llm = LLM(
            base_url=OPENAI_API_BASE,
            api_key=OPENAI_API_KEY,
            model=MANAGER_MODEL,
            # model="ollama/gemma3",
            temperature=0.1,
            timeout=120,
            max_retries=3
        )

        self.llm2 = LLM(
            # base_url=OPENAI_API_BASE,
            # api_key=OPENAI_API_KEY,
            model=AGENT_MODEL,
            temperature=0.1,
            timeout=120,
            max_retries=3
        )

    def manager(self) -> Agent:
        """Manager Agent - Workflow orchestration coordinator
        
        Coordinates the sequential workflow: planner → executor → summarizer
        """
        return Agent(
            config=self.agents_config['manager'],
            llm=self.llm,
            verbose=True,
            allow_delegation=True,
            
            
        )

    @agent
    def rs_executor_agent(self) -> Agent:
        """Execution Agent - Executes remote sensing operations based on plans
        
        Equipped with all remote sensing tools to execute the planned workflow
        """
        return Agent(
            config=self.agents_config['rs_executor_agent'],
            tools=[
                FileValidationTool(),
                # Classification/Segmentation tools
                ModelListTool(),
                RSModelInferTool(),
                KMeansClusteringTool(),
                # LangSAMTool(),
                # Image processing tools
                EdgeDetectionTool(),
                ImageEnhancementTool(),
                SpectralIndexTool(),
                ChangeDetectionTool(),
                SpatialInterpolationTool(),
                MultiCleanTool(),
                CloudDetectionTool(),
                SuperResolutionTool(),
                # ConvLSTM prediction tool
                ConvLSTMPredictionTool(),
                # Post-processing tools
                ResultMergeTool(),
                SaveResultTool(),
                BandStackTool(),
                ClipImageTool()
            ],
            llm=self.llm2,
            allow_delegation=False,
            verbose=True,
            
        )

    @agent
    def summarizer_agent(self) -> Agent:
        """Summarization Agent - Analyzes results and creates user-friendly summaries
        
        Translates technical outputs into clear, actionable summaries for users
        """
        return Agent(
            config=self.agents_config['summarizer_agent'],
            tools=[
                FileValidationTool()
            ],
            llm=self.llm2,
            allow_delegation=False,
            verbose=True,
            
        )

    @task
    def execution_task(self) -> Task:
        """Execution task - Executes the planned operations"""
        return Task(
            config=self.tasks_config['execution_task'],
            agent=self.rs_executor_agent(),
        )

    @task
    def summarization_task(self) -> Task:
        """Summarization task - Creates user-friendly summary"""
        return Task(
            config=self.tasks_config['summarization_task'],
            agent=self.summarizer_agent(),
            context=[self.execution_task()],
            # output_pydantic = SummarizationOutput         
        )

    @crew
    def crew(self) -> Crew:
        """Create the crew with sequential workflow: planner → executor → summarizer → reviewer"""
        
        # Configure function calling LLM - 使用强模型确保工具调用准确
        # 这样可以防止智能体在处理大量图像时选错工具或遗漏文件
        function_calling_llm = LLM(
            # base_url=OPENAI_API_BASE,
            # api_key=OPENAI_API_KEY,
            model=FUNCTION_CALLING_MODEL, 
            temperature=0.1,  
            timeout=120
        )
        
        # Configure embedder (optional, for knowledge sources)
        embedder_config = {
            "provider": "openai",
            # "provider": "ollama",
            "config": {
                "model": EMBEDDING_MODEL,
                "api_key": OPENAI_API_KEY,
                "api_base": OPENAI_API_BASE
            }
        }
        
        return Crew(
            agents = self.agents,
            tasks = self.tasks,
            process = Process.hierarchical,
            manager_agent = self.manager(),
            function_calling_llm = function_calling_llm, 
            verbose = True,
            # Optional: enable for knowledge base features
            memory=True,
            embedder=embedder_config,
            # knowledge_sources=knowledge_sources 
            output_log_file="./evaluation/reProLog.txt",
            # tracing = True
            
        )
    
    async def run_async(self, user_task: str, file_path: list[str], mode:str):
        """
        执行多影像任务（逐文件处理）- 异步执行
        
        使用 kickoff_for_each_async 为每个文件创建独立任务
        每个文件都会单独处理一遍完整的流程
        """
        
        print(f'🔄 Processing {len(file_path)} file(s) individually')
        print(f'📁 Files: {file_path}')
        
        crew = self.crew()
        
        if mode == "single-chat":
            # 为每个文件创建独立的输入
            inputs_array = [
                {
                    "user_task": user_task,
                    "file_path": [file]  # 每个文件单独作为输入
                }
                for file in file_path
            ]
        else:
            inputs_array = [
                {
                    "user_task": user_task,
                    "file_path": file_path 
                }
            ]
        
        print(f'📋 Created {len(inputs_array)} input tasks')
        
        # 使用 kickoff_for_each_async 并行处理所有文件
        results = await crew.kickoff_for_each_async(inputs=inputs_array)
        
        print('ReRSCrew 付费模型 Token 消耗:', token_stats)
        print(f'📊 总计输入 Token: {token_stats["prompt_tokens"]}')
        print(f'📊 总计输出 Token: {token_stats["completion_tokens"]}')
        print(f'📊 总计 Token: {token_stats["prompt_tokens"] + token_stats["completion_tokens"]}')
        
        self.prompt_tokens = token_stats["prompt_tokens"]
        self.completion_tokens = token_stats["completion_tokens"]

        # # 合并所有结果，返回最后一批的任务输出
        # return results[-1] if results else None
        return results
    
    def run(self, user_task: str, file_path: list[str]):
        """
        同步包装器，调用异步方法
        """
        return asyncio.run(self.run_async(user_task, file_path))


def run(user_task,file_path):
    flow = RSCrewFlow(tracing=True)
    res = flow.kickoff(inputs = {
        "user_task": user_task,
        "files": file_path
    })
    return res


if __name__ == "__main__":
    # asyncio.run(main())
    flow = RSCrewFlow()
    res = flow.kickoff(inputs = {
        "user_task": "对输入影像进行变化检测"
    })
    print('2222222222222',res)