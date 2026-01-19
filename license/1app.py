# -*- coding: UTF-8 -*-
import argparse
import time
import os
import cv2
import torch
import torch.backends.cudnn as cudnn
import numpy as np
from pathlib import Path
from flask import Flask, request, jsonify, render_template, send_from_directory
import logging
from datetime import datetime
from werkzeug.utils import secure_filename
import json
import requests
import base64
from urllib.parse import urlencode
TARGET_SERVER_URL = "http://8.137.168.204:8080"  # 替换为您的目标服务器地址
PLATE_API_ENDPOINT = f"{TARGET_SERVER_URL}/esp32/api/carNum"
# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s %(levelname)s %(message)s',
    handlers=[
        logging.FileHandler('app.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# 初始化Flask应用
app = Flask(__name__)
app.config['SECRET_KEY'] = 'rX75yaFIx6IGIuoUhNc2sR6tjYxzq2OH'
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB限制
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg', 'gif', 'bmp'}

# 百度API配置 - 请替换为您的实际凭证
BAIDU_API_URL = "https://aip.baidubce.com/rest/2.0/ocr/v1/license_plate"
BAIDU_API_KEY = "KiaaBBdwsvLbbsGkn7OxhQXP"  # 替换为实际的API Key
BAIDU_SECRET_KEY = "rX75yaFIx6IGIuoUhNc2sR6tjYxzq2OH"  # 替换为实际的Secret Key
BAIDU_ACCESS_TOKEN = None  # 动态获取

# 创建上传目录
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

def allowed_file(filename):
    """检查文件扩展名是否允许"""
    return '.' in filename and \
        filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

def get_baidu_access_token():
    """获取百度API访问令牌"""
    global BAIDU_ACCESS_TOKEN

    # 如果已经有有效的token，直接返回
    if BAIDU_ACCESS_TOKEN:
        return BAIDU_ACCESS_TOKEN

    # 检查是否配置了API Key和Secret Key
    if BAIDU_API_KEY == "您的API_KEY" or BAIDU_SECRET_KEY == "您的SECRET_KEY":
        logger.error("❌ 请先配置百度API的API_KEY和SECRET_KEY")
        return None

    try:
        token_url = "https://aip.baidubce.com/oauth/2.0/token"
        params = {
            'grant_type': 'client_credentials',
            'client_id': BAIDU_API_KEY,
            'client_secret': BAIDU_SECRET_KEY
        }

        logger.info("🔄 正在获取百度API访问令牌...")
        response = requests.post(token_url, params=params, timeout=10)

        if response.status_code == 200:
            result = response.json()
            if 'access_token' in result:
                BAIDU_ACCESS_TOKEN = result['access_token']
                expires_in = result.get('expires_in', 2592000)  # 默认30天
                logger.info(f"✅ 成功获取百度API访问令牌，有效期: {expires_in}秒")
                return BAIDU_ACCESS_TOKEN
            else:
                error_msg = result.get('error_description', '未知错误')
                logger.error(f"❌ 获取token失败: {error_msg}")
        else:
            logger.error(f"❌ Token请求失败，HTTP状态码: {response.status_code}")

    except Exception as e:
        logger.error(f"❌ 获取token时发生错误: {str(e)}")

    return None

def call_baidu_api(image_data):
    """调用百度车牌识别API"""
    # 首先获取有效的access_token
    access_token = get_baidu_access_token()
    if not access_token:
        return {
            'success': False,
            'error': '无法获取百度API访问令牌，请检查API_KEY和SECRET_KEY配置'
        }

    try:
        # 将图像数据转换为base64
        image_base64 = base64.b64encode(image_data).decode('utf-8')

        # 构建请求参数
        params = {
            "image": image_base64,
            "multi_detect": "true"  # 开启多车牌检测
        }

        # 构建请求头
        headers = {
            'Content-Type': 'application/x-www-form-urlencoded',
            'Accept': 'application/json'
        }

        # 构建完整URL
        url = f"{BAIDU_API_URL}?access_token={access_token}"

        logger.info(f"📤 发送请求到百度API，图像大小: {len(image_data)} 字节")

        # 发送请求到百度API
        start_time = time.time()
        response = requests.post(url, data=params, headers=headers, timeout=30)
        api_time = time.time() - start_time

        logger.info(f"⏱️  百度API响应时间: {api_time:.2f}秒")
        logger.info(f"📄 API原始响应: {response.text}")

        if response.status_code == 200:
            result = response.json()

            # 检查百度API返回的错误
            if 'error_code' in result:
                error_msg = result.get('error_msg', '未知错误')
                error_code = result.get('error_code')
                logger.error(f"❌ 百度API错误: {error_code} - {error_msg}")

                # 如果是token相关错误，清除token以便重新获取
                if error_code in [110, 111]:  # access_token无效或过期
                    global BAIDU_ACCESS_TOKEN
                    BAIDU_ACCESS_TOKEN = None
                    logger.info("🔄 已清除无效token，将尝试重新获取")

                return {
                    'success': False,
                    'error': f'百度API错误 {error_code}: {error_msg}',
                    'baidu_error_code': error_code,
                    'baidu_error_msg': error_msg,
                    'api_processing_time': api_time
                }

            # 处理成功的响应
            if 'words_result' in result:
                plates = []
                for word_result in result.get('words_result', []):
                    plate_info = {
                        'plate_no': word_result.get('number', ''),
                        'color': word_result.get('color', ''),
                        'probability': word_result.get('probability', 0),
                        'vertexes_location': word_result.get('vertexes_location', [])
                    }
                    plates.append(plate_info)

                logger.info(f"✅ 识别成功: 找到 {len(plates)} 个车牌")
                return {
                    'success': True,
                    'plates': plates,
                    'plates_count': len(plates),
                    'api_processing_time': api_time
                }
            else:
                logger.info("ℹ️  未识别到车牌")
                return {
                    'success': True,
                    'plates': [],
                    'plates_count': 0,
                    'message': '未识别到车牌',
                    'api_processing_time': api_time
                }
        else:
            logger.error(f"❌ 百度API HTTP错误: {response.status_code}")
            return {
                'success': False,
                'error': f'百度API HTTP错误: {response.status_code}',
                'api_processing_time': api_time
            }

    except requests.exceptions.Timeout:
        logger.error("⏰ 百度API请求超时")
        return {
            'success': False,
            'error': '百度API请求超时'
        }
    except requests.exceptions.RequestException as e:
        logger.error(f"🌐 百度API网络错误: {str(e)}")
        return {
            'success': False,
            'error': f'网络错误: {str(e)}'
        }
    except Exception as e:
        logger.error(f"💥 调用百度API时发生错误: {str(e)}")
        return {
            'success': False,
            'error': f'处理错误: {str(e)}'
        }
def send_plate_number(plate_number):
    """
    只发送车牌号码到目标服务器

    参数:
        plate_number: 车牌号码字符串

    返回:
        bool: 发送是否成功
        str: 响应信息或错误信息
    """

    try:
        import json

        # 构建payload
        payload = {
            'plate_number': str(plate_number)  # 确保是字符串
        }

        # 手动序列化JSON，禁用ASCII转义
        # json_data = json.dumps(payload, ensure_ascii=False, indent=None)
        json_data = json.dumps(payload, ensure_ascii=False)
        headers = {
            'Content-Type': 'application/json; charset=utf-8',
            'User-Agent': 'PlateRecognition/1.0'
        }

        logger.info(f"🔧 发送调试信息:")
        logger.info(f"   目标URL: {PLATE_API_ENDPOINT}")
        logger.info(f"   车牌号码: {plate_number}")
        logger.info(f"   JSON数据: {json_data}")
        logger.info(f"   字节数据: {json_data.encode('utf-8')}")

        # 发送请求
        start_time = time.time()
        response = requests.post(
            PLATE_API_ENDPOINT,
            data=json_data.encode('utf-8'),  # 手动编码
            headers=headers,
            timeout=10
        )
        response_time = time.time() - start_time

        logger.info(f"   响应时间: {response_time:.2f}秒")
        logger.info(f"   状态码: {response.status_code}")
        logger.info(f"   响应内容: {response.text}")

        if response.status_code == 200:
            logger.info(f"✅ 发送成功")
            return True, "发送成功"
        else:
            error_msg = f"服务器返回错误: {response.status_code}"
            logger.error(f"❌ {error_msg}")
            return False, error_msg

    except requests.exceptions.Timeout:
        error_msg = "请求超时"
        logger.error(f"❌ {error_msg}")
        return False, error_msg

    except requests.exceptions.ConnectionError:
        error_msg = "无法连接到服务器"
        logger.error(f"❌ {error_msg}")
        return False, error_msg

    except Exception as e:
        error_msg = f"发送错误: {str(e)}"
        logger.error(f"❌ {error_msg}")
        return False, error_msg

@app.route('/')
def index():
    """主页"""
    return '''
    <!DOCTYPE html>
    <html lang="zh-CN">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>车牌识别系统</title>
        <style>
            body {
                font-family: Arial, sans-serif;
                max-width: 800px;
                margin: 0 auto;
                padding: 20px;
                background-color: #f5f5f5;
            }
            .container {
                background: white;
                padding: 30px;
                border-radius: 10px;
                box-shadow: 0 2px 10px rgba(0,0,0,0.1);
            }
            h1 {
                color: #333;
                text-align: center;
                margin-bottom: 30px;
            }
            .upload-area {
                border: 2px dashed #ccc;
                padding: 40px;
                text-align: center;
                margin: 20px 0;
                border-radius: 5px;
                cursor: pointer;
                transition: border-color 0.3s;
            }
            .upload-area:hover {
                border-color: #007bff;
            }
            .upload-icon {
                font-size: 48px;
                color: #007bff;
                margin-bottom: 15px;
            }
            .btn {
                background: #007bff;
                color: white;
                border: none;
                padding: 10px 20px;
                border-radius: 5px;
                cursor: pointer;
                font-size: 16px;
            }
            .btn:disabled {
                background: #6c757d;
                cursor: not-allowed;
            }
            .result {
                margin-top: 30px;
                padding: 20px;
                background: #f8f9fa;
                border-radius: 5px;
                display: none;
            }
            .plate-result {
                font-size: 24px;
                font-weight: bold;
                color: #28a745;
                margin: 10px 0;
            }
            .loading {
                text-align: center;
                padding: 20px;
                display: none;
            }
            .spinner {
                border: 4px solid #f3f3f3;
                border-top: 4px solid #007bff;
                border-radius: 50%;
                width: 40px;
                height: 40px;
                animation: spin 1s linear infinite;
                margin: 0 auto 15px;
            }
            @keyframes spin {
                0% { transform: rotate(0deg); }
                100% { transform: rotate(360deg); }
            }
            .alert {
                padding: 15px;
                border-radius: 5px;
                margin: 15px 0;
                display: none;
            }
            .alert-error {
                background: #f8d7da;
                color: #721c24;
                border: 1px solid #f5c6cb;
            }
            .alert-success {
                background: #d4edda;
                color: #155724;
                border: 1px solid #c3e6cb;
            }
            img {
                max-width: 100%;
                height: auto;
                border: 1px solid #ddd;
                border-radius: 5px;
            }
            .device-status {
                background: #e9ecef;
                padding: 15px;
                border-radius: 5px;
                margin: 15px 0;
            }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>🚗 智能车牌识别系统</h1>
            <p style="text-align: center; color: #666;">ESP32摄像头实时识别 + 百度AI车牌识别</p>

            <div class="device-status">
                <h3>📱 设备状态</h3>
                <p>ESP32摄像头状态: <span id="esp32Status">等待连接...</span></p>
                <p>最后识别时间: <span id="lastRecognition">暂无</span></p>
            </div>

            <div class="upload-area" id="uploadArea">
                <div class="upload-icon">📁</div>
                <h3>点击选择图片或拖拽到此处</h3>
                <p>支持 JPG, PNG, BMP 格式，最大 16MB</p>
                <button class="btn" onclick="document.getElementById('fileInput').click()">
                    选择图片
                </button>
                <input type="file" id="fileInput" class="file-input" accept="image/*" style="display: none;">
            </div>

            <div class="alert alert-error" id="errorAlert"></div>
            <div class="alert alert-success" id="successAlert"></div>

            <div id="imagePreview" style="text-align: center; margin: 20px 0;"></div>

            <div class="loading" id="loadingIndicator">
                <div class="spinner"></div>
                <p>正在识别车牌，请稍候...</p>
            </div>

            <button class="btn" id="recognizeBtn" style="width:100%;" disabled>开始识别车牌</button>

            <div class="result" id="resultDiv">
                <h3>识别结果</h3>
                <div id="resultContent"></div>
            </div>
        </div>

        <script>
            // 现有的JavaScript代码保持不变，添加设备状态更新
            function updateDeviceStatus() {
                fetch('/api/status')
                    .then(response => response.json())
                    .then(data => {
                        document.getElementById('esp32Status').textContent =
                            data.esp32_connected ? '✅ 已连接' : '❌ 未连接';
                        document.getElementById('lastRecognition').textContent =
                            data.last_recognition || '暂无';
                    });
            }

            // 每10秒更新一次状态
            setInterval(updateDeviceStatus, 10000);
            updateDeviceStatus(); // 页面加载时立即更新
        </script>
    </body>
    </html>
    '''
@app.route('/recognize', methods=['POST'])
def recognize_plate():
    """车牌识别API接口 - 支持multipart和base64两种格式"""
    try:
        start_time = time.time()
        image_data = None

        # 方式1：检查multipart/form-data文件上传
        if 'image' in request.files:
            file = request.files['image']
            if file and file.filename != '' and allowed_file(file.filename):
                image_data = file.read()
                logger.info(f"收到文件上传，大小: {len(image_data)} 字节")

        # 方式2：检查base64编码的图像数据
        elif 'image' in request.form:
            image_base64 = request.form['image']
            try:
                # 处理可能的URL编码
                if '%' in image_base64:
                    import urllib.parse
                    image_base64 = urllib.parse.unquote(image_base64)

                # Base64解码
                image_data = base64.b64decode(image_base64)
                logger.info(f"收到Base64图像，解码后大小: {len(image_data)} 字节")
            except Exception as e:
                logger.error(f"Base64解码错误: {str(e)}")
                return jsonify({
                    'success': False,
                    'error': 'Base64数据格式错误'
                }), 400

        # 方式3：检查JSON格式的base64数据
        elif request.is_json and 'image' in request.json:
            image_base64 = request.json['image']
            try:
                image_data = base64.b64decode(image_base64)
                logger.info(f"收到JSON Base64图像，解码后大小: {len(image_data)} 字节")
            except Exception as e:
                logger.error(f"JSON Base64解码错误: {str(e)}")
                return jsonify({
                    'success': False,
                    'error': 'JSON Base64数据格式错误'
                }), 400

        if image_data is None:
            logger.error("未收到有效的图像数据")
            # 调试信息：打印请求的详细信息
            logger.info(f"请求方法: {request.method}")
            logger.info(f"Content-Type: {request.content_type}")
            logger.info(f"请求表单keys: {list(request.form.keys())}")
            logger.info(f"请求文件keys: {list(request.files.keys())}")

            return jsonify({
                'success': False,
                'error': '没有获取到图片数据，请使用multipart/form-data文件上传或base64编码',
                'received_form_keys': list(request.form.keys()),
                'received_files_keys': list(request.files.keys()),
                'content_type': request.content_type
            }), 400

        if len(image_data) == 0:
            return jsonify({
                'success': False,
                'error': '图片数据为空'
            }), 400

        logger.info(f"开始调用百度API，图像大小: {len(image_data)} 字节")

        # 调用百度API
        baidu_result = call_baidu_api(image_data)

        processing_time = time.time() - start_time

        if baidu_result.get('success'):
            baidu_result['processing_time'] = processing_time
            baidu_result['timestamp'] = datetime.now().isoformat()
            logger.info(f"识别成功，处理时间: {processing_time:.2f}秒")
        else:
            baidu_result['processing_time'] = processing_time
            logger.error(f"识别失败，处理时间: {processing_time:.2f}秒")

        # 提取车牌号码并发送

        # 提取车牌号码并发送
        plate_numbers = []

        if baidu_result.get('success'):
            baidu_result['processing_time'] = processing_time
            baidu_result['timestamp'] = datetime.now().isoformat()
            logger.info(f"识别成功，处理时间: {processing_time:.2f}秒")

            # 正确的提取逻辑 - 从 'plates' 字段提取
            if 'plates' in baidu_result and baidu_result['plates']:
                plates = baidu_result['plates']
                logger.info(f"百度API返回的车牌数据: {plates}")

                # 提取所有车牌号码
                for plate in plates:
                    if 'plate_no' in plate and plate['plate_no']:  # 检查键名是 'plate_no'
                        plate_numbers.append(plate['plate_no'])

                logger.info(f"提取到的车牌号码: {plate_numbers}")
        else:
            baidu_result['processing_time'] = processing_time
            logger.error(f"识别失败，处理时间: {processing_time:.2f}秒")

        # 发送逻辑
        if plate_numbers:
            # 取最后一个（最近识别到的）
            latest_plate = plate_numbers[-1] if plate_numbers else plate_numbers[0]
            logger.info(f"准备发送车牌号码: {latest_plate}")

            # 发送到目标服务器
            send_success, send_message = send_plate_number(latest_plate)

            # 记录发送结果
            baidu_result['send_result'] = {
                'success': send_success,
                'message': send_message,
                'plate_sent': latest_plate,
                'send_timestamp': datetime.now().isoformat()
            }

            if send_success:
                logger.info(f"✅ 车牌号码发送成功: {latest_plate}")
            else:
                logger.error(f"❌ 车牌号码发送失败: {send_message}")
        else:
            logger.info("未提取到有效车牌号码，跳过发送")
            baidu_result['send_result'] = {
                'success': False,
                'message': '未提取到有效车牌号码',
                'plate_sent': None
            }


        return jsonify(baidu_result)

    except Exception as e:
        logger.error(f"处理请求时发生错误: {str(e)}")
        return jsonify({
            'success': False,
            'error': f'服务器内部错误: {str(e)}'
        }), 500

@app.route('/api/health')
def health_check():
    """健康检查端点"""
    return jsonify({
        'status': 'healthy',
        'baidu_api_configured': bool(BAIDU_ACCESS_TOKEN and BAIDU_ACCESS_TOKEN != "您的百度ACCESS_TOKEN"),
        'timestamp': datetime.now().isoformat()
    })

@app.route('/api/status')
def system_status():
    """系统状态检查"""
    return jsonify({
        'status': 'running',
        'esp32_connected': True,  # 这里可以添加实际的连接状态检查
        'last_recognition': datetime.now().isoformat(),
        'baidu_api_available': True
    })

@app.errorhandler(413)
def too_large(e):
    """文件过大错误处理"""
    return jsonify({'success': False, 'error': '文件大小超过限制(16MB)'}), 413

@app.errorhandler(500)
def internal_error(error):
    """内部错误处理"""
    logger.error(f"服务器内部错误: {str(error)}")
    return jsonify({'success': False, 'error': '服务器内部错误'}), 500

# 测试接口
@app.route('/esp32/api/carNum', methods=['POST'])
def send_test_plate():
    """测试发送车牌号码接口"""
    try:
        test_plate = "测试A12345"
        success, message = send_plate_number(test_plate)

        return jsonify({
            'success': success,
            'message': message,
            'test_plate': test_plate
        })

    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'测试发送失败: {str(e)}'
        }), 500


@app.route('/api/debug_encoding', methods=['GET'])
def debug_encoding():
    """调试接口：检查Unicode编码问题"""
    test_plate = "豫CMY568"  # 使用实际识别到的车牌

    # 测试不同的编码方式
    results = {}

    # 方法1：默认JSON序列化
    import json
    payload = {'plate_number': test_plate}

    # 默认序列化（会有Unicode转义）
    default_json = json.dumps(payload)
    results['default_encoding'] = {
        'json': default_json,
        'description': '默认编码（会有Unicode转义）',
        'is_ascii': True
    }

    # 禁用ASCII转义
    utf8_json = json.dumps(payload, ensure_ascii=False)
    results['utf8_encoding'] = {
        'json': utf8_json,
        'description': 'UTF-8编码（中文正常）',
        'is_ascii': False
    }

    # 测试实际发送
    try:
        headers = {'Content-Type': 'application/json; charset=utf-8'}
        response = requests.post(
            PLATE_API_ENDPOINT,
            data=utf8_json.encode('utf-8'),
            headers=headers,
            timeout=5
        )

        results['actual_send'] = {
            'status_code': response.status_code,
            'response_text': response.text,
            'response_headers': dict(response.headers),
            'success': response.status_code == 200
        }
    except Exception as e:
        results['actual_send'] = {'error': str(e)}

    return jsonify(results)
if __name__ == '__main__':
    # 检查百度API配置
    if BAIDU_ACCESS_TOKEN == "您的百度ACCESS_TOKEN":
        logger.warning("⚠️  请先配置百度API的ACCESS_TOKEN")

    logger.info("🚀 启动车牌识别系统（百度API版）...")

    # 启动Flask应用
    # 在创建Flask应用后添加

    app.run(host='0.0.0.0', port=5000, debug=False, use_reloader=False)
