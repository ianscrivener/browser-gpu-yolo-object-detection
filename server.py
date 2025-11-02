#!/usr/bin/env python3
"""
Simple HTTP server for serving the YOLO web app.
Run with: python3 server.py
"""

import http.server
import socketserver
import os
import urllib.request
import sys

PORT = 3333
MODEL_FILE = "yolo11n_640.onnx"
MODEL_URL = "https://huggingface.co/giangndm/yolo11-onnx/resolve/main/yolo11n_640.onnx"

class MyHTTPRequestHandler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        # Add CORS headers for WebGPU and ONNX Runtime
        self.send_header('Cross-Origin-Embedder-Policy', 'require-corp')
        self.send_header('Cross-Origin-Opener-Policy', 'same-origin')
        self.send_header('Cache-Control', 'no-cache')
        super().end_headers()

    def log_message(self, format, *args):
        # Custom logging format
        print(f"[{self.log_date_time_string()}] {format % args}")


def download_model():
    """Download YOLO model if it doesn't exist"""
    if os.path.exists(MODEL_FILE):
        print(f"✓ Model file found: {MODEL_FILE}")
        return True

    print(f"Model file not found. Downloading from HuggingFace...")
    print(f"URL: {MODEL_URL}")
    print(f"This may take a few minutes (model is ~10MB)...\n")

    try:
        def show_progress(block_num, block_size, total_size):
            downloaded = block_num * block_size
            percent = min(100, downloaded * 100 / total_size)
            bar_length = 50
            filled = int(bar_length * percent / 100)
            bar = '█' * filled + '░' * (bar_length - filled)
            sys.stdout.write(f'\r[{bar}] {percent:.1f}% ({downloaded / 1024 / 1024:.1f}MB / {total_size / 1024 / 1024:.1f}MB)')
            sys.stdout.flush()

        urllib.request.urlretrieve(MODEL_URL, MODEL_FILE, show_progress)
        print(f"\n✓ Model downloaded successfully: {MODEL_FILE}\n")
        return True

    except Exception as e:
        print(f"\n✗ Error downloading model: {e}")
        print(f"Please manually download the model from:")
        print(f"{MODEL_URL}")
        print(f"and save it as: {MODEL_FILE}")
        return False


def run_server():
    """Start the HTTP server"""
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    # Download model if needed
    if not download_model():
        print("\n✗ Cannot start server without model file.")
        sys.exit(1)

    with socketserver.TCPServer(("", PORT), MyHTTPRequestHandler) as httpd:
        print("=" * 60)
        print(f"WebGPU YOLO Object Detection Server")
        print("=" * 60)
        print(f"Server running at: http://localhost:{PORT}")
        print(f"Serving directory: {os.getcwd()}")
        print("\nPress Ctrl+C to stop the server")
        print("=" * 60)

        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\n\nShutting down server...")
            httpd.shutdown()
            print("Server stopped.")


if __name__ == "__main__":
    run_server()
