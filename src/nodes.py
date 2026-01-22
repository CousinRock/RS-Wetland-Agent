from state import State
from langgraph.graph import END
import asyncio
import json
import re
from crew import RSCrewFlow

class Nodes:
    def process_image(self, state: State) -> State:
        print("=== 开始初始影像处理 ===")
        # 初始化安全默认值
        summary_text = ""
        all_output_files = []  # 所有输出文件
        all_summaries = []  # 所有摘要
        successfully_processed_origin_files = []  # 成功处理的原始文件
        failed_origin_files = []  # 处理失败的原始文件
        is_all_processed = False  # 默认为未完成
        
        # 调用CrewAI流程，获取TaskOutput列表（异步处理）
        flow = RSCrewFlow()
        res = asyncio.run(flow.kickoff_async(inputs={
            "user_task": state["user_task"],
            "files": state["files"],
            "chat_mode":state["chat_mode"],
            "is_memory_initialized":state["is_memory_initialized"]
        }))
        # 获取 tokens（从 Flow 的 state 中）
        prompt_tokens = getattr(flow.state, "prompt_tokens", 0)
        completion_tokens = getattr(flow.state, "completion_tokens", 0)
        state["prompt_tokens"] = prompt_tokens
        state["completion_tokens"] = completion_tokens
        print('prompt_tokens:', prompt_tokens,'completion_tokens:', completion_tokens)
        print(f"✅ 输出类型: {type(res)}, 包含 {len(res)} 个文件的结果")
        
        
        try:
            # 遍历所有文件的结果，追踪每个原始文件的处理状态
            for idx, crew_output in enumerate(res):
                print(f"\n📁 处理第 {idx+1}/{len(res)} 个文件的结果...")
                
                # 获取对应的原始输入文件
                origin_file = state["files"][idx] if idx < len(state["files"]) else f"Unknown_{idx}"
                
                # 获取每个CrewOutput中的tasks_output
                if hasattr(crew_output, 'tasks_output') and crew_output.tasks_output:
                    task_outputs = crew_output.tasks_output
                elif isinstance(crew_output, list):
                    task_outputs = crew_output
                else:
                    raise TypeError(f"未知的返回类型: {type(crew_output)}")
                
                # 获取最后一个任务（summarization_task）的输出
                last_task_output = task_outputs[-1] if task_outputs else None
                if not last_task_output:
                    print(f"⚠️ 第 {idx+1} 个文件的任务输出为空")
                    failed_origin_files.append(origin_file)
                    continue
                
                # 提取raw字段的JSON字符串
                raw = last_task_output.raw
                if not isinstance(raw, str):
                    raise TypeError(f"raw字段不是字符串，类型为{type(raw)}")
                
                # 尝试直接解析整个 raw 字符串作为 JSON
                summary_result = None
                try:
                    summary_result = json.loads(raw)
                    print(f"✅ 直接解析整个raw为JSON成功")
                except json.JSONDecodeError:
                    # 如果直接解析失败，尝试提取 JSON 对象
                    # 使用更智能的方法：找到第一个 { 和最后一个 }
                    first_brace = raw.find('{')
                    last_brace = raw.rfind('}')
                    
                    if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
                        raw_json_str = raw[first_brace:last_brace+1]
                        try:
                            summary_result = json.loads(raw_json_str)
                            print(f"✅ 提取JSON片段解析成功")
                        except json.JSONDecodeError as e:
                            print(f"⚠️ 第 {idx+1} 个文件JSON解析失败: {e}")
                            print(f"尝试解析的字符串: {raw_json_str[:200]}...")
                            failed_origin_files.append(origin_file)
                            continue
                    else:
                        print(f"⚠️ 第 {idx+1} 个文件未找到有效的JSON内容")
                        failed_origin_files.append(origin_file)
                        continue
                
                if not summary_result:
                    print(f"⚠️ 第 {idx+1} 个文件JSON解析结果为空")
                    failed_origin_files.append(origin_file)
                    continue
                
                print(f"✅ 成功解析第 {idx+1} 个文件的JSON数据")
                print("summary_result:", summary_result)
                
                # 检查该文件是否成功处理
                file_is_processed = summary_result.get("is_all_processed", False)
                file_processed_files = summary_result.get("processed_files", [])
                file_summary = summary_result.get("summary_text", "")
                output_files = summary_result.get("output_files",[])
                if file_is_processed:
                    # 成功处理
                    successfully_processed_origin_files.append(origin_file)
                    # 添加输出文件
                    all_output_files.extend(file_processed_files)
                    all_output_files.extend(output_files)

                    all_summaries.append(f"✅ {origin_file}: {file_summary}")
                    print(f"✅ 文件 {origin_file} 处理成功")
                else:
                    # 处理失败
                    failed_origin_files.append(origin_file)
                    all_summaries.append(f"❌ {origin_file}: Processing failed")
                    print(f"❌ 文件 {origin_file} 处理失败")
                
                # 保存最后一个文件的task_plan
                if idx == len(res) - 1:
                    state["task_plan"] = summary_result.get("taskPlan","")
            
            # 判断是否全部处理完成
            is_all_processed = len(failed_origin_files) == 0
            summary_text = f"Processed {len(state['files'])} files:\n" + "\n".join(all_summaries)
            
            print(f"\n📊 处理结果统计:")
            print(f"   ✅ 成功: {len(successfully_processed_origin_files)} 个文件")
            print(f"   ❌ 失败: {len(failed_origin_files)} 个文件")
            print(f"   📁 总共: {len(state['files'])} 个原始文件")
        
        except Exception as e:
            print(f"解析处理结果失败: {str(e)}")
            import traceback
            traceback.print_exc()
            # 所有文件都标记为失败，并初始化所有必需变量
            failed_origin_files = state["files"]
            is_all_processed = False
            summary_text = f"处理失败: {str(e)}"
        
        return {
            **state,
            "results": all_output_files,
            "processed_files": successfully_processed_origin_files,  # 成功处理的原始文件
            "unprocessed_origin_files": failed_origin_files,  # 处理失败的原始文件
            "is_all_processed": is_all_processed,  # 更新全量处理状态
            "summary_text": summary_text,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens
        }

    def check_completion(self, state: State) -> dict:
        print("\n=== 检查处理完成度 ===")
        print(f"✅ 已处理原始影像: {len(state.get('processed_files', []))} 个")
        print(f"❌ 未处理原始影像: {len(state.get('unprocessed_origin_files', []))} 个")
        print(f"📁 总共原始影像: {len(state['files'])} 个")

        # 全部完成，直接结束
        if state["is_all_processed"]:
            print("✅ 所有原始影像处理完成")
            return {"next": END, "state": state}

        # 仍有未处理影像
        if len(state.get('unprocessed_origin_files', [])) > 0:
            while True:
                user_input = input(
                    f"\n🔄 还有 {len(state['unprocessed_origin_files'])} 个影像未处理，是否继续处理？(y/n): "
                ).strip().lower()

                if user_input in ["y", "yes"]:
                    print("➡️ 用户选择继续处理未完成影像")
                    return {"next": "process_remaining", "state": state}

                elif user_input in ["n", "no"]:
                    print("⛔ 用户选择终止流程")
                    return {"next": END, "state": state}

                else:
                    print("⚠️ 输入无效，请输入 y 或 n")

        print("⚠️ 状态异常，结束流程")
        return {"next": END, "state": state}

    def process_remaining(self, state: State) -> State:
        print("\n=== 处理未成功完成的原始影像 ===")
        # 获取未处理的原始文件
        unprocessed_files = state.get('unprocessed_origin_files', [])
        print(f"🔄 重新处理 {len(unprocessed_files)} 个文件: {unprocessed_files}")
        
        # 初始化安全默认值
        summary_text = ""
        all_output_files = []  # 所有输出文件
        all_summaries = []  # 所有摘要
        newly_processed_origin_files = []  # 本轮成功处理的原始文件
        still_failed_origin_files = []  # 仍然失败的原始文件
        is_all_processed = False  # 默认为未完成
        
        # 调用CrewAI处理剩余影像，只传入未处理的文件
        flow = RSCrewFlow()
        task_plan = state.get("task_plan", "")  # 安全获取 task_plan，如果不存在则使用空字符串
        res = asyncio.run(flow.kickoff_async(inputs={
            "user_task": "Please reprocess only the files that failed in the previous attempt. \
                Original plan: " + task_plan + "Original user tasks: " + state["user_task"],
            "files": unprocessed_files,  # 只传入未处理的文件
            "chat_mode": state["chat_mode"],
            "mode": "reProcess" 
        }))
        # 获取重处理的 tokens 并累加
        reprocess_prompt_tokens = getattr(flow.state, "prompt_tokens", 0)
        reprocess_completion_tokens = getattr(flow.state, "completion_tokens", 0)
        state["prompt_tokens"] = state.get("prompt_tokens", 0) + reprocess_prompt_tokens
        state["completion_tokens"] = state.get("completion_tokens", 0) + reprocess_completion_tokens
        prompt_tokens = state.get("prompt_tokens", 0)
        completion_tokens = state.get("completion_tokens", 0)

        try:
            # 遍历所有重处理文件的结果
            for idx, crew_output in enumerate(res):
                print(f"\n📁 处理第 {idx+1}/{len(res)} 个重处理文件的结果...")
                
                # 获取对应的原始输入文件
                origin_file = unprocessed_files[idx] if idx < len(unprocessed_files) else f"Unknown_{idx}"
                
                # 获取每个CrewOutput中的tasks_output
                if hasattr(crew_output, 'tasks_output') and crew_output.tasks_output:
                    task_outputs = crew_output.tasks_output
                elif isinstance(crew_output, list):
                    task_outputs = crew_output
                else:
                    raise TypeError(f"未知的返回类型: {type(crew_output)}")
                
                # 获取最后一个任务（summarization_task）的输出
                last_task_output = task_outputs[-1] if task_outputs else None
                if not last_task_output:
                    print(f"⚠️ 第 {idx+1} 个文件的任务输出为空")
                    still_failed_origin_files.append(origin_file)
                    continue
                
                # 提取raw字段的JSON字符串
                raw = last_task_output.raw
                print(raw)
                if not isinstance(raw, str):
                    raise TypeError(f"raw字段不是字符串，类型为{type(raw)}")
                
                # 尝试直接解析整个 raw 字符串作为 JSON
                summary_result = None
                try:
                    summary_result = json.loads(raw)
                    print(f"✅ 直接解析整个raw为JSON成功")
                except json.JSONDecodeError:
                    # 如果直接解析失败，尝试提取 JSON 对象
                    # 使用更智能的方法：找到第一个 { 和最后一个 }
                    first_brace = raw.find('{')
                    last_brace = raw.rfind('}')
                    
                    if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
                        raw_json_str = raw[first_brace:last_brace+1]
                        try:
                            summary_result = json.loads(raw_json_str)
                            print(f"✅ 提取JSON片段解析成功")
                        except json.JSONDecodeError as e:
                            print(f"⚠️ 第 {idx+1} 个文件JSON解析失败: {e}")
                            print(f"尝试解析的字符串: {raw_json_str[:200]}...")
                            still_failed_origin_files.append(origin_file)
                            continue
                    else:
                        print(f"⚠️ 第 {idx+1} 个文件未找到有效的JSON内容")
                        still_failed_origin_files.append(origin_file)
                        continue
                
                if not summary_result:
                    print(f"⚠️ 第 {idx+1} 个文件JSON解析结果为空")
                    still_failed_origin_files.append(origin_file)
                    continue
                
                print(f"✅ 成功解析第 {idx+1} 个重处理文件的JSON数据")
                
                # 检查该文件是否成功处理
                file_is_processed = summary_result.get("is_all_processed", False)
                file_processed_files = summary_result.get("processed_files", [])
                file_summary = summary_result.get("summary_text", "")
                output_files = summary_result.get("output_files",[])
                
                if file_is_processed:
                    # 重处理成功
                    newly_processed_origin_files.append(origin_file)
                    # 添加输出文件
                    all_output_files.extend(file_processed_files)
                    all_output_files.extend(output_files)

                    all_summaries.append(f"✅ {origin_file}: {file_summary}")
                    print(f"✅ 文件 {origin_file} 重处理成功")
                else:
                    # 仍然失败
                    still_failed_origin_files.append(origin_file)
                    all_summaries.append(f"❌ {origin_file}: Retry failed")
                    print(f"❌ 文件 {origin_file} 重处理仍然失败")
            
            # 合并新成功处理的文件和之前的成功文件
            all_processed_origin_files = state.get("processed_files", []) + newly_processed_origin_files
            
            # 判断是否全部处理完成
            is_all_processed = len(still_failed_origin_files) == 0
            summary_text = f"Reprocessed {len(unprocessed_files)} files:\n" + "\n".join(all_summaries)
            
            print(f"\n📊 重处理结果统计:")
            print(f"   ✅ 重处理成功: {len(newly_processed_origin_files)} 个文件")
            print(f"   ❌ 仍然失败: {len(still_failed_origin_files)} 个文件")
            print(f"   📁 累计成功处理: {len(all_processed_origin_files)} 个原始文件")
        
        except Exception as e:
            print(f"解析剩余影像处理结果失败: {str(e)}")
            import traceback
            traceback.print_exc()
            # 所有文件都标记为仍然失败，并初始化所有必需变量
            still_failed_origin_files = unprocessed_files
            is_all_processed = False
            summary_text = f"重处理失败: {str(e)}"
        
        return {
            **state,
            "results": state.get("results", []) + all_output_files,  # 合并所有输出文件
            "processed_files": state.get("processed_files", []) + newly_processed_origin_files,  # 合并成功处理的原始文件
            "unprocessed_origin_files": still_failed_origin_files,  # 更新仍然失败的原始文件
            "is_all_processed": is_all_processed,  # 更新全量处理状态
            "summary_text": state.get("summary_text", "") + "\n\n" + summary_text,  # 追加摘要
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens
        }