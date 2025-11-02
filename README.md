# WebGPU YOLO Object Detection

A simple web application that runs YOLO11n object detection in the browser using WebGPU acceleration via ONNX Runtime Web.

## Features

- **Browser-based object detection** - No server-side processing required
- **WebGPU acceleration** - Fast inference using your GPU
- **Drag & drop interface** - Easy image upload with double-click support
- **Aspect ratio preservation** - Images display in their native aspect ratio (no distortion)
- **Object type filtering** - Select specific object types to detect (person, car, bird, dog, cat, or all)
- **Real-time visualization** - Color-coded bounding boxes with labels and confidence scores
- **Object counting** - Automatic counting by object type
- **Clear controls** - Separate buttons to clear results or reset the entire image

## Requirements

- Modern browser with WebGPU support (Chrome 113+, Edge 113+)
- Python 3.x (for running the local server)
- Node.js packages already installed

## Quick Start

1. **Start the server:**
   ```bash
   python3 server.py
   ```

2. **Open your browser:**
   Navigate to `http://localhost:3333`

3. **Use the app:**
   - **Upload Image**: Double-click the left panel or drag & drop an image
   - **Select Object Type**: Choose which objects to detect from the dropdown (All Objects, People, Cars, Birds, Dogs, or Cats)
   - **Process**: Click "Process Image" to run detection
   - **View Results**: See detected objects with bounding boxes on the right panel and counts below
   - **Clear Results**: Click "Clear Results" (red button) to remove detection results while keeping the image
   - **Clear Image**: Click "Clear Image" (orange button) to remove the image and start over

## How It Works

1. **Image Upload**: User uploads an image via double-click or drag & drop
2. **Display**: Image is displayed maintaining its native aspect ratio (max 640px on longest side)
3. **Preprocessing**: Image is resized to 640x640 and normalized for YOLO processing
4. **Inference**: YOLO11n model processes the image using WebGPU acceleration
5. **Post-processing**: Non-maximum suppression (NMS) removes overlapping duplicate detections
6. **Filtering**: Results are filtered by selected object type (if not "All Objects")
7. **Visualization**: Bounding boxes scaled back to original aspect ratio and drawn with color-coded labels and confidence scores
8. **Results**: Object counts grouped by type and displayed in the textarea

## UI Controls

**Left Panel:**
- **Image Canvas**: Displays uploaded image (double-click or drag & drop to upload)
- **Object Type Dropdown**: Select which objects to detect
- **Process Image Button** (Green): Runs YOLO detection on the image
- **Clear Results Button** (Red): Clears detection results but keeps the image
- **Clear Image Button** (Orange): Removes image and resets everything

**Right Panel:**
- **Output Canvas**: Displays image with bounding boxes and labels
- **Results Textarea**: Shows object counts grouped by type

## Technical Details

- **Model**: YOLO11n (640x640) ONNX format
- **Framework**: ONNX Runtime Web with WebGPU execution provider
- **Object Classes**: 80 COCO dataset classes (person, car, bicycle, dog, cat, bird, etc.)
- **Selectable Types**: All Objects, People (person), Cars (car), Birds (bird), Dogs (dog), Cats (cat)
- **Confidence Threshold**: 0.25
- **IoU Threshold**: 0.45 (for NMS)
- **Aspect Ratio**: Preserved - images maintain original proportions up to 640px max dimension

## Project Structure

```
browser-webgpu-yolo/
├── index.html          # Main HTML structure
├── style.css           # Styling
├── script.js           # YOLO inference logic
├── server.py           # Simple Python HTTP server
├── yolo11n_640.onnx    # YOLO model file
├── package.json        # Node dependencies
└── node_modules/       # ONNX Runtime Web
```

## Troubleshooting

**WebGPU not available:**
- Ensure you're using a compatible browser (Chrome/Edge 113+)
- Check if WebGPU is enabled in `chrome://flags`

**Model loading fails:**
- Verify `yolo11n_640.onnx` is in the project root
- Check browser console for detailed error messages
- Ensure the server is running on the correct port (3333)

**Slow performance:**
- WebGPU should provide GPU acceleration
- Falls back to WebAssembly if WebGPU unavailable
- Check browser console for "Unknown CPU vendor" warning (harmless on Apple Silicon)

**Duplicate detections:**
- The app uses Non-Maximum Suppression (NMS) to filter overlapping bounding boxes
- If you see duplicates, try refreshing the browser

**Image distorted:**
- Images should maintain their original aspect ratio
- If distorted, clear the image and reload

## License

ISC
