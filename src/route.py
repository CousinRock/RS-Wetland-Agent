import uuid
import os
import io
import base64
import tempfile
import rasterio
import numpy as np
import re
import asyncio
from flask import Blueprint, request, jsonify

from util import *
from graph import WorkFlow

# 创建蓝图
api_bp = Blueprint('api', __name__)
app = WorkFlow().app

tasks = {}        # 临时存储任务结果，可以换成数据库或 Redis
files = []  # 存储用户上传的文件路径列表
is_memory_initialized = False
# 全局变量存储临时文件
temp_files = {}

ALLOWED_EXTENSIONS = {'.tif', '.tiff', '.png', '.jpg', '.jpeg'}

def allowed_file(filename):
    ext = os.path.splitext(filename)[1].lower()
    return ext in ALLOWED_EXTENSIONS

def cleanup_temp_files():
    """清理所有临时文件"""
    # 清理用户上传的临时文件
    for file_id, temp_path in temp_files.items():
        if os.path.exists(temp_path):
            try:
                os.unlink(temp_path)
                print(f"清理临时文件: {temp_path}")
            except Exception as e:
                print(f"清理临时文件失败: {temp_path}, 错误: {e}")
    temp_files.clear()
    
    # 清理 /tmp 目录中的所有图像文件
    try:
        import time
        temp_dir = "/tmp"
        cleaned_count = 0
        
        for filename in os.listdir(temp_dir):
            file_path = os.path.join(temp_dir, filename)
            if os.path.isfile(file_path) and filename.endswith(('.tif', '.tiff', '.png', '.jpg', '.jpeg', '.bmp', '.gif', '.webp')):
                try:
                    os.unlink(file_path)
                    cleaned_count += 1
                    print(f"清理图像文件: {filename}")
                except Exception as e:
                    print(f"清理图像文件失败 {filename}: {e}")
        
        if cleaned_count > 0:
            print(f"✅ 程序结束，清理了 {cleaned_count} 个图像文件")
        
    except Exception as e:
        print(f"清理 /tmp 目录时出错: {e}")


@api_bp.route("/chat", methods=["POST"])
def chat():
    """
    多影像处理接口 - 所有影像作为一个整体处理（同步执行）
    
    用于需要多个影像一起处理的任务，如：
    - 对比多张影像
    - 合并多张影像
    - 计算影像之间的差异
    """
    global is_memory_initialized  # 声明使用全局变量
    try:
        data = request.get_json()
        message = data.get("message")
        user_id = data.get("user_id", "anonymous")
        mode = data.get("mode", "")
        print("mode",mode)

        if not message:
            return jsonify({"success": False, "error": "缺少 message"}), 400

        task_id = str(uuid.uuid4())

        # 🔄 调用智能体（同步执行，所有影像一起处理）
        print('🔄 输入影像:', files)
        file_input = files if files else []
        
        # if not file_input:
        #     return jsonify({"success": False, "error": "没有上传文件"}), 400
        
        # 使用 multi_run 方法，所有影像作为一个整体处理
        # results = run(message, file_input)
        results = app.invoke({
                "user_task": message,
                "files": file_input,
                "processed_files": [],
                "unprocessed_origin_files": [],
                "results": [],
                "chat_mode": mode,
                "is_memory_initialized":is_memory_initialized
            })
        is_memory_initialized = True  # 标记记忆已初始化
        # 提取最后一个任务的 raw 内容（summarization_task 的输出）
        # final_result = results[-1].raw
        print('results:', results)
        is_all_processed = results.get("is_all_processed", False)#判断是否全部完成
        summary_text = results.get("summary_text", "")
        output_files_list = results.get("results", [])
        prompt_tokens = results.get("prompt_tokens", 0)
        completion_tokens = results.get("completion_tokens", 0)
        print('prompt_tokens:', prompt_tokens)
        print('completion_tokens:', completion_tokens)
        print("output_files:",output_files_list)

        ##处理智能体返回的结果
        if isinstance(output_files_list, list):
            if isinstance(output_files_list, list):
                # 统一处理列表中的元素：提取文件路径字符串
                file_paths = []
                for item in output_files_list:
                    if isinstance(item, str):
                        # 如果是字符串，直接使用
                        file_paths.append(item)
                    elif isinstance(item, dict) and 'file_path' in item:
                        # 如果是字典且包含file_path字段，提取路径
                        file_paths.append(item['file_path'])
            # 列表转文本：每个文件占一行，开头加“- ”符号更清晰
            print('file_paths:',file_paths)
            output_files_text = "\n- ".join(file_paths)
            # 给文件列表加标题（可选，提升可读性）
            output_files_text = f"\n\noutput_path：\n- {output_files_text}" if output_files_text else ""
        else:
            # 若不是列表（异常情况），直接转为字符串
            output_files_text = f"\n\noutput_path：{str(output_files_list)}"

        final_result = summary_text+output_files_text
        
        # 转换成 JSON 可序列化
        results_dict = [{"raw": str(final_result)}]
        print('results_dict', results_dict)

        # 🔍 检查智能体结果是否包含输出图像文件
        output_images = []
        try:
            result_text = str(final_result)
            print(f"检查结果输出: {result_text}")
            
            # 1. 直接解析输出的output_path (JSON格式)
            found_paths = []
            # output_match = re.search(r'"output_path":\s*"([^"]+)"', result_text)
            # print('output_match',output_match)
            # if output_match:
            #     found_paths.append(output_match.group(1))
            
            # path_patterns = r'[-\s]*([/\w\-. ]+?\.(?:tif|tiff|png|jpg|jpeg))'

            # file_matches = re.findall(path_patterns, output_files_list, re.IGNORECASE)
            # print('file_matches',file_matches)
            # found_paths.extend(file_matches)

            # 3. 检查路径并处理
            for potential_path in file_paths:
                full_path = potential_path
                print(f"检查生成的路径: {full_path}")
                if os.path.exists(full_path) and os.path.isfile(full_path):
                    try:
                        # 生成图像预览（类似上传文件的处理方式）
                        image_data = generate_result_preview(full_path)
                        
                        if image_data:
                            output_images.append({
                                "filename": os.path.basename(full_path),
                                "path": full_path,
                                "preview": f"data:image/jpeg;base64,{image_data}"
                            })
                            print(f"✅ 找到结果图像: {full_path}")
                    except Exception as e:
                        print(f"❌ 生成结果预览失败 {full_path}: {e}")
                        continue
        except Exception as e:
            print(f"❌ 处理输出图像时出错: {e}")
        
        # 如果有输出图像，附加到结果中
        if output_images:
            results_dict[-1]["output_images"] = output_images
            print(f"📷 返回 {len(output_images)} 个结果图像给前端")

        # 存任务结果
        tasks[task_id] = {"status": "completed", "result": results_dict}

        return jsonify({
            "success": True,
            "task_id": task_id,
            "message": message,
            "user_id": user_id,
            "results": results_dict,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens
        })
    except Exception as e:
        import traceback
        print("后端报错：", traceback.format_exc())
        return jsonify({"success": False, "error": str(e)}), 500

@api_bp.route("/upload", methods=["POST"])
def upload_file():
    if 'file' not in request.files:
        return jsonify({"success": False, "error": "未找到上传文件"}), 400

    file = request.files['file']

    if file.filename == '':
        return jsonify({"success": False, "error": "未选择文件"}), 400

    if not allowed_file(file.filename):
        return jsonify({"success": False, "error": "不支持的文件类型"}), 400

    # 使用临时文件而不是保存在本地，保持原始文件名但避免冲突
    temp_dir = tempfile.gettempdir()
    # 如果文件名已存在，添加时间戳避免冲突
    base_name, ext = os.path.splitext(file.filename)
    temp_filename = f"{base_name}_{uuid.uuid4().hex[:8]}{ext}"
    temp_path = os.path.join(temp_dir, temp_filename)
    file.save(temp_path)
    
    # 生成唯一标识符来跟踪这个临时文件
    file_id = str(uuid.uuid4())
    temp_files[file_id] = temp_path
    
    files.append(temp_path)  # 将文件路径添加到列表中
    print('files',files)
    
    image_data = None
    
    # 如果是tif文件，生成RGB预览并返回
    file_ext = os.path.splitext(file.filename)[1].lower()
    print('file_ext',file_ext)
    if file_ext in ['.tif', '.tiff']:
        try:
            with rasterio.open(temp_path) as src:
                image_data = generate_result_preview(temp_path)
                
                print('图像预览生成成功')
            
        except Exception as e:
            print(f"生成图像预览失败: {str(e)}")
            image_data = None
    
    response_data = {
        "success": True,
        "filename": file.filename,
        "original_name": file.filename,
        "file_id": file_id,  # 提供文件ID而不是路径
        "file_info": {"temp_path": temp_path},
        "upload_time": str(uuid.uuid1())
    }
    
    # 如果有生成的图像数据，添加到响应中
    if image_data:
        response_data["image_preview"] = f"data:image/png;base64,{image_data}"

    return jsonify(response_data)

@api_bp.route("/delete-file/<filename>", methods=["DELETE"])
def delete_file(filename):
    """删除上传的文件"""
    try:
        print(f'尝试删除文件: {filename}')
        print(f'当前temp_files: {temp_files}')
        print(f'当前files列表: {files}')
        
        # 查找匹配的文件
        found_file_id = None
        found_temp_path = None
        
        # 在temp_files中查找匹配的文件
        # 需要检查原始文件名，因为临时文件名可能包含UUID后缀
        for file_id, temp_path in temp_files.items():
            temp_filename = os.path.basename(temp_path)
            # 提取原始文件名（去掉UUID后缀）
            # 临时文件名格式: originalname_uuid.ext
            if '_' in temp_filename:
                # 找到最后一个下划线和扩展名分隔符的位置
                name_part, ext_part = os.path.splitext(temp_filename)
                # 找到最后一个下划线的位置
                last_underscore = name_part.rfind('_')
                if last_underscore != -1:
                    original_name = name_part[:last_underscore] + ext_part
                else:
                    original_name = temp_filename
            else:
                original_name = temp_filename
            
            print(f'检查文件: 临时名={temp_filename}, 原始名={original_name}, 目标={filename}')
            
            if original_name == filename or temp_filename == filename:
                found_file_id = file_id
                found_temp_path = temp_path
                break
        
        if not found_file_id:
            print(f'未找到文件 {filename}，当前所有文件: {[os.path.basename(path) for path in temp_files.values()]}')
            return jsonify({"success": False, "error": f"未找到文件: {filename}"}), 404
        
        # 删除物理文件
        if os.path.exists(found_temp_path):
            os.unlink(found_temp_path)
            print(f"成功删除文件: {found_temp_path}")
        
        # 清理临时文件记录
        del temp_files[found_file_id]
        
        # 从全局文件列表中移除
        if found_temp_path in files:
            files.remove(found_temp_path)
            print(f"从文件列表中移除: {found_temp_path}")
        
        return jsonify({
            "success": True, 
            "message": "文件删除成功",
            "filename": filename
        })
        
    except Exception as e:
        print(f"删除文件失败: {e}")
        return jsonify({"success": False, "error": f"删除文件失败: {str(e)}"}), 500

@api_bp.route("/task/<task_id>", methods=["GET"])
def get_task_status(task_id):
    task = tasks.get(task_id)
    if not task:
        return jsonify({"success": False, "error": "任务不存在"}), 404
    return jsonify({"success": True, "task": task})
