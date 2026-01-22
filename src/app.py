from flask import Flask
from flask_cors import CORS
import atexit
import os

# 导入蓝图
from route import api_bp

def create_app():
    """创建Flask应用实例"""
    app = Flask(__name__)
    
    # 配置CORS
    CORS(app)
    
    # 注册蓝图
    app.register_blueprint(api_bp, url_prefix='/api')
    
    # 注册清理函数
    from route import cleanup_temp_files
    atexit.register(cleanup_temp_files)
    
    return app

if __name__ == "__main__":
    app = create_app()
    app.run(host="0.0.0.0", port=5000, debug=False)