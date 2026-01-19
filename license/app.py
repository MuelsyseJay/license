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
TARGET_SERVER_URL = "http://101.200.186.216:5000"  # 替换为您的目标服务器地址
PLATE_API_ENDPOINT = f"{TARGET_SERVER_URL}/api/plate"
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
app.config['SECRET_KEY'] = 'your-secret-key-here'
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB限制
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg', 'gif', 'bmp'}

# 创建上传目录
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)


def allowed_file(filename):
    """检查文件扩展名是否允许"""
    return '.' in filename and \
        filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']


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
        # 只发送车牌号码
        payload = {
            plate_number
        }

        headers = {
            'Content-Type': 'application/json'
        }

        logger.info(f"发送车牌号码: {plate_number} 到服务器: {PLATE_API_ENDPOINT}")

        # 发送POST请求
        response = requests.post(
            PLATE_API_ENDPOINT,
            json=payload,
            headers=headers,
            timeout=5  # 5秒超时
        )

        if response.status_code == 200:
            logger.info(f"✅ 车牌号码发送成功: {plate_number}")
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


# 车牌识别器类
class LicensePlateRecognizer:
    """车牌识别器封装类"""

    def __init__(self, detect_model_path='weights/plate_detect.pt',
                 rec_model_path='weights/plate_rec_color.pth',
                 img_size=640, is_color=True, device=None):
        """
        初始化车牌识别器

        参数:
            detect_model_path: 检测模型路径
            rec_model_path: 识别模型路径
            img_size: 图像尺寸
            is_color: 是否识别颜色
            device: 计算设备 (cuda/cpu)
        """
        self.detect_model_path = detect_model_path
        self.rec_model_path = rec_model_path
        self.img_size = img_size
        self.is_color = is_color
        self.device = device if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 初始化模型
        self.detect_model = None
        self.plate_rec_model = None
        self.is_initialized = False

        logger.info(f"初始化车牌识别器，设备: {self.device}")

    def initialize_models(self):
        """初始化模型"""
        try:
            logger.info("正在加载检测模型...")
            from models.experimental import attempt_load
            self.detect_model = attempt_load(self.detect_model_path, map_location=self.device)

            logger.info("正在加载识别模型...")
            from plate_recognition.plate_rec import init_model
            self.plate_rec_model = init_model(self.device, self.rec_model_path, is_color=self.is_color)

            # 计算参数量
            total_detect = sum(p.numel() for p in self.detect_model.parameters())
            total_rec = sum(p.numel() for p in self.plate_rec_model.parameters())
            logger.info(f"检测模型参数: {total_detect / 1e6:.2f}M, 识别模型参数: {total_rec / 1e6:.2f}M")

            self.is_initialized = True
            logger.info("模型初始化完成!")
            return True

        except Exception as e:
            logger.error(f"模型初始化失败: {e}")
            return False

    def detect_recognition_plate(self, img):
        """检测并识别车牌主函数"""
        if not self.is_initialized:
            if not self.initialize_models():
                return {"error": "模型初始化失败"}

        try:
            from utils.general import check_img_size, non_max_suppression_face, scale_coords
            from utils.datasets import letterbox
            import copy

            dict_list = []
            conf_thres = 0.3
            iou_thres = 0.5

            # 图像预处理
            img0 = img.copy()
            h0, w0 = img0.shape[:2]
            r = self.img_size / max(h0, w0)

            if r != 1:
                interp = cv2.INTER_AREA if r < 1 else cv2.INTER_LINEAR
                img0 = cv2.resize(img0, (int(w0 * r), int(h0 * r)), interpolation=interp)

            # 图像尺寸调整
            imgsz = check_img_size(self.img_size, s=self.detect_model.stride.max())
            img = letterbox(img0, new_shape=imgsz)[0]
            img = img[:, :, ::-1].transpose(2, 0, 1).copy()
            img = torch.from_numpy(img).to(self.device)
            img = img.float() / 255.0

            if img.ndimension() == 3:
                img = img.unsqueeze(0)

            # 推理
            with torch.no_grad():
                pred = self.detect_model(img)[0]
                pred = non_max_suppression_face(pred, conf_thres, iou_thres)

            # 处理检测结果
            for i, det in enumerate(pred):
                if len(det):
                    # 缩放坐标到原图尺寸
                    det[:, :4] = scale_coords(img.shape[2:], det[:, :4], img0.shape).round()

                    for j in range(det.size()[0]):
                        xyxy = det[j, :4].view(-1).tolist()
                        conf = det[j, 4].cpu().numpy()
                        landmarks = det[j, 5:13].view(-1).tolist()
                        class_num = det[j, 13].cpu().numpy()

                        # 获取车牌识别结果
                        result_dict = self.get_plate_rec_landmark(img0, xyxy, conf, landmarks, class_num)
                        if result_dict:
                            dict_list.append(result_dict)

            return dict_list

        except Exception as e:
            logger.error(f"检测识别过程错误: {str(e)}")
            return []

    def get_plate_rec_landmark(self, img, xyxy, conf, landmarks, class_num):
        """获取车牌识别结果"""
        try:
            from plate_recognition.plate_rec import get_plate_result
            from plate_recognition.double_plate_split_merge import get_split_merge

            h, w, c = img.shape
            result_dict = {}

            # 提取坐标
            x1, y1, x2, y2 = int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3])
            landmarks_np = np.zeros((4, 2))

            # 处理关键点
            for i in range(4):
                point_x = int(landmarks[2 * i])
                point_y = int(landmarks[2 * i + 1])
                landmarks_np[i] = np.array([point_x, point_y])

            # 透视变换获取车牌区域
            roi_img = self.four_point_transform(img, landmarks_np)

            # 处理双层车牌
            class_label = int(class_num)
            if class_label:
                roi_img = get_split_merge(roi_img)

            # 车牌识别
            if not self.is_color:
                plate_number, rec_prob = get_plate_result(roi_img, self.device, self.plate_rec_model,
                                                          is_color=self.is_color)
            else:
                plate_number, rec_prob, plate_color, color_conf = get_plate_result(roi_img, self.device,
                                                                                   self.plate_rec_model,
                                                                                   is_color=self.is_color)

            # 构建结果字典
            result_dict['rect'] = [x1, y1, x2, y2]
            result_dict['detect_conf'] = float(conf)
            result_dict['landmarks'] = landmarks_np.tolist()
            result_dict['plate_no'] = plate_number
            result_dict['rec_conf'] = float(rec_prob)
            result_dict['roi_height'] = roi_img.shape[0]
            result_dict['plate_type'] = class_label

            if self.is_color:
                result_dict['plate_color'] = plate_color
                result_dict['color_conf'] = float(color_conf)
            else:
                result_dict['plate_color'] = ""

            return result_dict

        except Exception as e:
            logger.error(f"车牌识别错误: {str(e)}")
            return None

    def four_point_transform(self, image, pts):
        """透视变换得到车牌小图"""
        try:
            rect = pts.astype('float32')
            (tl, tr, br, bl) = rect

            widthA = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
            widthB = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
            maxWidth = max(int(widthA), int(widthB))

            heightA = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
            heightB = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
            maxHeight = max(int(heightA), int(heightB))

            dst = np.array([
                [0, 0],
                [maxWidth - 1, 0],
                [maxWidth - 1, maxHeight - 1],
                [0, maxHeight - 1]], dtype="float32")

            M = cv2.getPerspectiveTransform(rect, dst)
            warped = cv2.warpPerspective(image, M, (maxWidth, maxHeight))
            return warped

        except Exception as e:
            logger.error(f"透视变换错误: {str(e)}")
            return image

    def draw_result(self, img, dict_list):
        """在图像上绘制识别结果"""
        try:
            result_str = ""
            colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)]

            for result in dict_list:
                rect_area = result['rect']
                landmarks = result['landmarks']
                result_p = result['plate_no']

                # 添加车牌颜色信息
                if result['plate_type'] == 0:
                    result_p += " " + result.get('plate_color', '')
                else:
                    result_p += " " + result.get('plate_color', '') + "双层"

                result_str += result_p + " "

                # 绘制关键点
                for i in range(4):
                    cv2.circle(img, (int(landmarks[i][0]), int(landmarks[i][1])), 5, colors[i], -1)

                # 绘制边界框
                cv2.rectangle(img, (rect_area[0], rect_area[1]), (rect_area[2], rect_area[3]), (0, 0, 255), 2)

                # 添加文本
                label_size = cv2.getTextSize(result_p, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]

                # 文本背景
                cv2.rectangle(img,
                              (rect_area[0], int(rect_area[1] - round(1.6 * label_size[1]))),
                              (int(rect_area[0] + round(1.2 * label_size[0])), rect_area[1] + label_size[1]),
                              (255, 255, 255), cv2.FILLED)

                # 添加文本
                cv2.putText(img, result_p, (rect_area[0], int(rect_area[1] - round(0.6 * label_size[1]))),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

            logger.info(f"识别结果: {result_str}")
            return img

        except Exception as e:
            logger.error(f"绘制结果错误: {str(e)}")
            return img


# 初始化识别器
recognizer = LicensePlateRecognizer()


# Flask路由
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
        </style>
    </head>
    <body>
        <div class="container">
            <h1>🚗 智能车牌识别系统</h1>
            <p style="text-align: center; color: #666;">上传车辆图片，自动识别车牌号码</p>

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
            // DOM元素
            const fileInput = document.getElementById('fileInput');
            const uploadArea = document.getElementById('uploadArea');
            const recognizeBtn = document.getElementById('recognizeBtn');
            const loadingIndicator = document.getElementById('loadingIndicator');
            const errorAlert = document.getElementById('errorAlert');
            const successAlert = document.getElementById('successAlert');
            const imagePreview = document.getElementById('imagePreview');
            const resultDiv = document.getElementById('resultDiv');
            const resultContent = document.getElementById('resultContent');

            let currentFile = null;

            // 拖拽功能
            uploadArea.addEventListener('dragover', (e) => {
                e.preventDefault();
                uploadArea.style.borderColor = '#007bff';
                uploadArea.style.backgroundColor = '#f0f8ff';
            });

            uploadArea.addEventListener('dragleave', () => {
                uploadArea.style.borderColor = '#ccc';
                uploadArea.style.backgroundColor = 'white';
            });

            uploadArea.addEventListener('drop', (e) => {
                e.preventDefault();
                uploadArea.style.borderColor = '#ccc';
                uploadArea.style.backgroundColor = 'white';

                if (e.dataTransfer.files.length) {
                    fileInput.files = e.dataTransfer.files;
                    handleFileSelect(e.dataTransfer.files[0]);
                }
            });

            // 文件选择处理
            fileInput.addEventListener('change', (e) => {
                if (e.target.files.length) {
                    handleFileSelect(e.target.files[0]);
                }
            });

            function handleFileSelect(file) {
                // 验证文件类型和大小
                if (!file.type.match('image.*')) {
                    showError('请选择图片文件！');
                    return;
                }

                if (file.size > 16 * 1024 * 1024) {
                    showError('图片大小不能超过 16MB！');
                    return;
                }

                currentFile = file;

                // 显示预览
                const reader = new FileReader();
                reader.onload = (e) => {
                    imagePreview.innerHTML = `<img src="${e.target.result}" alt="图片预览">`;

                    // 启用识别按钮
                    recognizeBtn.disabled = false;

                    // 隐藏之前的错误信息和结果
                    hideAlerts();
                    resultDiv.style.display = 'none';
                };
                reader.readAsDataURL(file);
            }

            // 识别按钮点击事件
            recognizeBtn.addEventListener('click', () => {
                if (!currentFile) {
                    showError('请先选择图片！');
                    return;
                }

                recognizePlate(currentFile);
            });

            function recognizePlate(file) {
                // 显示加载指示器
                loadingIndicator.style.display = 'block';
                recognizeBtn.disabled = true;
                hideAlerts();
                resultDiv.style.display = 'none';

                // 创建FormData
                const formData = new FormData();
                formData.append('image', file);

                // 发送请求
                fetch('/recognize', {
                    method: 'POST',
                    body: formData
                })
                .then(response => response.json())
                .then(data => {
                    loadingIndicator.style.display = 'none';
                    recognizeBtn.disabled = false;

                    if (data.success) {
                        // 显示结果
                        let resultHtml = `
                            <div style="text-align: center;">
                                <img src="${data.image_url}" alt="识别结果" style="max-width: 100%; margin-bottom: 20px;">
                        `;

                        if (data.plates && data.plates.length > 0) {
                            data.plates.forEach((plate, index) => {
                                resultHtml += `
                                    <div class="plate-result">车牌号码: ${plate.plate_no}</div>
                                    <p><strong>检测置信度:</strong> ${(plate.detect_conf * 100).toFixed(2)}%</p>
                                    <p><strong>识别置信度:</strong> ${(plate.rec_conf * 100).toFixed(2)}%</p>
                                    <p><strong>车牌颜色:</strong> ${plate.plate_color || '未知'}</p>
                                    <p><strong>处理时间:</strong> ${data.processing_time.toFixed(2)}秒</p>
                                `;
                            });
                        } else {
                            resultHtml += `<p>未识别到车牌</p>`;
                        }

                        resultHtml += `</div>`;
                        resultContent.innerHTML = resultHtml;
                        resultDiv.style.display = 'block';

                        showSuccess('车牌识别成功！');
                    } else {
                        showError(data.error || '识别失败，请重试！');
                    }
                })
                .catch(error => {
                    loadingIndicator.style.display = 'none';
                    recognizeBtn.disabled = false;
                    showError('网络错误，请检查连接后重试！');
                    console.error('Error:', error);
                });
            }

            // 提示信息函数
            function showError(message) {
                errorAlert.textContent = message;
                errorAlert.style.display = 'block';
                successAlert.style.display = 'none';
            }

            function showSuccess(message) {
                successAlert.textContent = message;
                successAlert.style.display = 'block';
                errorAlert.style.display = 'none';
            }

            function hideAlerts() {
                errorAlert.style.display = 'none';
                successAlert.style.display = 'none';
            }

            // 点击上传区域触发文件选择
            uploadArea.addEventListener('click', () => {
                fileInput.click();
            });
        </script>
    </body>
    </html>
    '''


@app.route('/recognize', methods=['POST'])
def recognize_plate():
    """车牌识别API接口 - 简化版（只发送车牌号）"""
    if 'image' not in request.files:
        return jsonify({'success': False, 'error': '没有上传图片'}), 400

    file = request.files['image']
    if file.filename == '':
        return jsonify({'success': False, 'error': '没有选择文件'}), 400

    if file and allowed_file(file.filename):
        try:
            # 保存上传的文件
            filename = secure_filename(file.filename)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            unique_filename = f"{timestamp}_{filename}"
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
            file.save(filepath)

            # 读取图片
            img = cv2.imread(filepath)
            if img is None:
                return jsonify({'success': False, 'error': '无法读取图片'}), 400

            # 处理RGBA图片
            if img.shape[-1] == 4:
                img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

            # 执行车牌识别
            start_time = time.time()
            dict_list = recognizer.detect_recognition_plate(img)
            processing_time = time.time() - start_time

            # 绘制结果
            result_img = recognizer.draw_result(img.copy(), dict_list)

            # 保存结果图片
            result_filename = f"result_{unique_filename}"
            result_path = os.path.join(app.config['UPLOAD_FOLDER'], result_filename)
            cv2.imwrite(result_path, result_img)

            # 提取车牌号码并发送
            plate_numbers = []
            send_results = None

            if dict_list and len(dict_list) > 0:
                # 提取所有识别到的车牌号码
                plate_numbers = [plate['plate_no'] for plate in dict_list if plate.get('plate_no')]
                logger.info(f"识别到车牌号码: {plate_numbers}")

                # 只发送最近识别到的一个车牌号码
                if plate_numbers:
                    # 取最后一个识别到的车牌（最近识别到的）
                    latest_plate = plate_numbers[-1]
                    logger.info(f"发送最近识别的车牌号码: {latest_plate}")

                    # 只发送一个车牌号码
                    send_results = send_plate_number(latest_plate)
                else:
                    logger.info("未提取到有效车牌号码")
            else:
                logger.info("未识别到车牌")

            # 构建响应数据
            response_data = {
                'success': True,
                'plates': dict_list,
                'plates_count': len(dict_list),
                'plate_numbers': plate_numbers,  # 单独列出车牌号码
                'image_url': f'/static/uploads/{result_filename}',
                'processing_time': processing_time,
                'timestamp': datetime.now().isoformat(),
                'data_sent': send_results is not None,
                'send_results': send_results
            }

            return jsonify(response_data)

        except Exception as e:
            logger.error(f"处理错误: {str(e)}")
            return jsonify({'success': False, 'error': f'处理过程中发生错误: {str(e)}'}), 500

    return jsonify({'success': False, 'error': '不支持的文件格式'}), 400



@app.route('/static/uploads/<filename>')
def uploaded_file(filename):
    """访问上传的文件"""
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)


@app.route('/api/health')
def health_check():
    """健康检查端点"""
    return jsonify({
        'status': 'healthy',
        'models_initialized': recognizer.is_initialized,
        'timestamp': datetime.now().isoformat()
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

if __name__ == '__main__':
    # 初始化模型
    logger.info("启动车牌识别系统...")
    if recognizer.initialize_models():
        logger.info("模型初始化成功，启动Flask应用...")
        # 启动Flask应用
        app.run(host='0.0.0.0', port=5000, debug=False, use_reloader=False)
    else:
        logger.error("模型初始化失败，应用启动中止")