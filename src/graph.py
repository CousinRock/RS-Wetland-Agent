from langgraph.graph import StateGraph, START, END
from state import State
from nodes import Nodes

class WorkFlow:
    def __init__(self):
        nodes = Nodes()
        workflow = StateGraph(State)

        workflow.add_node("process_image", nodes.process_image)
        workflow.add_node("check_completion", nodes.check_completion)
        workflow.add_node("process_remaining", nodes.process_remaining)

        workflow.add_edge(START, "process_image")
        workflow.add_conditional_edges(
            "check_completion",
            lambda state: nodes.check_completion(state)["next"],
            {
                END: END,
                "process_remaining": "process_remaining"
            }
        )
        workflow.add_edge("process_image", "check_completion")
        workflow.add_edge("process_remaining", "check_completion")

        self.app = workflow.compile()

        # data = self.app.get_graph().draw_mermaid_png()
        # with open("stategraph.png", "wb") as f:
        #     f.write(data)

if __name__ == "__main__":
    user_task = "识别并提取两幅影像中的潮滩和盐沼区域"
    file_path = ["/tmp/image_2002_4ee90199.tif", "/tmp/image_2003_58479eed.tif"]
    
    initial_state = {
        "user_task": user_task,
        "files": file_path,
        "processed_files": [],
        "unprocessed_origin_files": [],
        "results": [],
        "chat_mode": ""
    }
    
    # final_state = app.invoke(initial_state)
    # print("\n=== 工作流结束 ===")
    # print(f"所有原始影像处理结果: {final_state['results']}")
    # print(f"全量处理完成状态: {final_state['is_all_processed']}")
    # print(f"未处理原始影像: {final_state['files']}")