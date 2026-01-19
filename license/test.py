#!/usr/bin/env python3
"""
Simple local recognition server WITHOUT Flask.

- GET  / or /recognize   返回一个测试 HTML 页面（可在浏览器上传图片并 POST）
- POST /recognize        接收原始 image/jpeg（body = jpeg bytes），返回 JSON 结果
- 支持 CORS（Access-Control-Allow-Origin: *），并处理 OPTIONS 预检
- 可选参数 esp_callback（query 或 X-ESP-Callback header）: 识别完成后把 JSON 回调到 ESP 的 URL（异步）
- 可选 HTTPS：使用 --certfile 和 --keyfile 指定证书与私钥（PEM 格式）
"""

import argparse
import json
import logging
import os
import ssl
import tempfile
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
from concurrent.futures import ThreadPoolExecutor
import requests

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("recognize_server")

# 线程池用于异步回调
executor = ThreadPoolExecutor(max_workers=4)


def detect_plate(jpeg_bytes: bytes):
    """
    占位识别函数：把 bytes 写到临时文件并返回模拟结果。
    替换此函数以调用你自己的识别逻辑（接收 bytes 或临时文件路径）。
    返回 dict（可 JSON 序列化）。
    """
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as f:
        f.write(jpeg_bytes)
        tmp_path = f.name
    logger.info("Saved temp image for recognition: %s (%d bytes)", tmp_path, len(jpeg_bytes))

    # TODO: 在这里调用真实识别器，例如:
    # plate, conf, bbox = your_recognizer(tmp_path)
    # result = {'plate': plate, 'confidence': conf, 'bbox': bbox}
    # 下面返回模拟结果
    result = {
        "plate": "TEST123",
        "confidence": 0.91,
        "bbox": [100, 50, 300, 120],
        "tmp_file": os.path.basename(tmp_path),
    }

    # 删除临时文件（若需要调试可注释掉）
    try:
        os.unlink(tmp_path)
    except Exception:
        pass

    return result


def post_back_to_esp(esp_url: str, payload: dict, token: str = None, verify_tls: bool = True):
    """
    将识别结果以 JSON POST 回 ESP。
    - esp_url: 回调地址（例如 https://192.168.1.50:443/recognize_result）
    - payload: dict
    - token: 可选认证 token，会放到 X-ESP-Token header
    - verify_tls: 是否验证 TLS（若 ESP 自签名可设为 False）
    返回 requests.Response（或抛出异常）
    """
    headers = {"Content-Type": "application/json"}
    if token:
        headers["X-ESP-Token"] = token
    logger.info("Calling back ESP %s (verify=%s)", esp_url, verify_tls)
    r = requests.post(esp_url, json=payload, headers=headers, timeout=5, verify=verify_tls)
    logger.info("ESP callback status: %s %s", r.status_code, r.text[:200])
    return r


class RecognizeHandler(BaseHTTPRequestHandler):
    server_version = "RecognizeServer/0.2"

    def _set_cors_headers(self):
        # 允许任意来源（开发时使用），如果部署可改为具体域名
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, X-ESP-Callback, X-ESP-Token, X-ESP-Verify-TLS")

    def do_OPTIONS(self):
        # 处理预检请求
        self.send_response(204)
        self._set_cors_headers()
        self.end_headers()

    def do_GET(self):
        # 提供一个简单的测试页面，方便在浏览器里直接上传并 POST image/jpeg
        parsed = urlparse(self.path)
        path = parsed.path
        if path not in ("/", "/recognize"):
            self.send_response(404)
            self.end_headers()
            self.wfile.write(b"Not found")
            return

        html = """<!doctype html>
<html>
<head><meta charset="utf-8"><title>Recognition Test</title></head>
<body>
  <h3>Upload JPEG to /recognize</h3>
  <input type="file" id="f" accept="image/jpeg"/><br/><br/>
  ESP callback URL (optional): <input type="text" id="cb" placeholder="https://ESP_IP:443/recognize_result" size="50"/><br/><br/>
  <button id="send">Send</button>
  <pre id="out"></pre>
<script>
document.getElementById('send').addEventListener('click', async function(){
  const file = document.getElementById('f').files[0];
  if(!file){ alert('请选择 JPEG 文件'); return; }
  const cb = document.getElementById('cb').value.trim();
  let url = '/recognize';
  if(cb) url += '?esp_callback=' + encodeURIComponent(cb);
  try{
    const r = await fetch(url, { method: 'POST', headers: {'Content-Type':'image/jpeg'}, body: file });
    const text = await r.text();
    document.getElementById('out').textContent = r.status + "\\n" + text;
  }catch(e){
    document.getElementById('out').textContent = 'Error: ' + e.message;
  }
});
</script>
</body>
</html>
"""
        html_bytes = html.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(html_bytes)))
        self.end_headers()
        self.wfile.write(html_bytes)

    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path
        if path != "/recognize":
            self.send_response(404)
            self._set_cors_headers()
            self.end_headers()
            self.wfile.write(b"Not found")
            return

        # 检查 Content-Type
        ctype = self.headers.get("Content-Type", "")
        if ctype.split(";")[0].strip().lower() != "image/jpeg":
            # 如果需要，你也可以扩展支持 multipart/form-data，这里先简单明了
            self.send_response(400)
            self._set_cors_headers()
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            resp = {"error": "Content-Type must be image/jpeg"}
            self.wfile.write(json.dumps(resp).encode("utf-8"))
            return

        # 读取 body
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except Exception:
            length = 0
        if length <= 0:
            self.send_response(400)
            self._set_cors_headers()
            self.end_headers()
            self.wfile.write(b"Empty body")
            return

        body = self.rfile.read(length)
        logger.info("Received image POST (%d bytes) from %s", len(body), self.client_address[0])

        # 可选：从 query 或 header 读取 esp callback 与 token
        qs = parse_qs(parsed.query)
        esp_callback = qs.get("esp_callback", [None])[0] or self.headers.get("X-ESP-Callback")
        esp_token = self.headers.get("X-ESP-Token")
        esp_verify_hdr = self.headers.get("X-ESP-Verify-TLS", "true")
        esp_verify = not (esp_verify_hdr.lower() in ("0", "false", "no"))

        # 调用识别器
        try:
            result = detect_plate(body)
        except Exception as e:
            logger.exception("Recognition failed")
            self.send_response(500)
            self._set_cors_headers()
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"error": "recognition_failed", "detail": str(e)}).encode("utf-8"))
            return

        payload = {"status": "ok", "result": result}

        # 若提供 esp_callback，则异步回调（不阻塞当前请求）
        if esp_callback:
            # 发到后台线程并记录 future（可以扩展收集状态）
            def _callback():
                try:
                    post_back_to_esp(esp_callback, payload, token=esp_token, verify_tls=esp_verify)
                except Exception:
                    logger.exception("ESP callback failed")

            executor.submit(_callback)

        # 返回 JSON 给原始请求方
        resp_bytes = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self._set_cors_headers()
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(resp_bytes)))
        self.end_headers()
        self.wfile.write(resp_bytes)

    # 简化日志输出
    def log_message(self, format, *args):
        logger.info("%s - - [%s] %s", self.client_address[0], self.log_date_time_string(), format % args)


def run_server(host: str, port: int, certfile: str = None, keyfile: str = None):
    httpd = ThreadingHTTPServer((host, port), RecognizeHandler)
    if certfile and keyfile:
        # Wrap socket with SSL
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(certfile=certfile, keyfile=keyfile)
        httpd.socket = context.wrap_socket(httpd.socket, server_side=True)
        logger.info("Running HTTPS server on https://%s:%d", host, port)
    else:
        logger.info("Running HTTP server on http://%s:%d", host, port)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        logger.info("Shutting down server")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1", help="Host to bind (default 127.0.0.1)")
    p.add_argument("--port", type=int, default=5000, help="Port (default 5000)")
    p.add_argument("--certfile", default=None, help="TLS cert file (PEM) to enable HTTPS")
    p.add_argument("--keyfile", default=None, help="TLS key file (PEM) to enable HTTPS")
    args = p.parse_args()
    run_server(args.host, args.port, certfile=args.certfile, keyfile=args.keyfile)