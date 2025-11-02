// COCO dataset class names (simplified subset)
const COCO_CLASSES = [
    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
    'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat',
    'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack',
    'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
    'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
    'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
    'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair',
    'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse',
    'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator',
    'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
];

// Global variables
let session = null;
let currentImage = null;
let inputCanvas, outputCanvas, inputCtx, outputCtx;
let dropzone, fileInput, processBtn, clearBtn, clearImageBtn, statusDiv, resultsText;

// Color palette for bounding boxes
const COLORS = [
    '#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A', '#98D8C8',
    '#F7DC6F', '#BB8FCE', '#85C1E2', '#F8B88B', '#AAB7B8'
];

// Initialize the application
async function init() {
    // Get DOM elements
    inputCanvas = document.getElementById('inputCanvas');
    outputCanvas = document.getElementById('outputCanvas');
    inputCtx = inputCanvas.getContext('2d');
    outputCtx = outputCanvas.getContext('2d');
    dropzone = document.getElementById('dropzone');
    fileInput = document.getElementById('fileInput');
    processBtn = document.getElementById('processBtn');
    clearBtn = document.getElementById('clearBtn');
    clearImageBtn = document.getElementById('clearImageBtn');
    statusDiv = document.getElementById('status');
    resultsText = document.getElementById('resultsText');

    // Set up event listeners
    setupEventListeners();

    // Load ONNX model
    await loadModel();
}

// Set up event listeners
function setupEventListeners() {
    // Double-click to select file
    dropzone.addEventListener('dblclick', () => {
        fileInput.click();
    });

    // File input change
    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            loadImage(e.target.files[0]);
        }
    });

    // Drag and drop
    dropzone.addEventListener('dragover', (e) => {
        e.preventDefault();
        dropzone.classList.add('dragover');
    });

    dropzone.addEventListener('dragleave', () => {
        dropzone.classList.remove('dragover');
    });

    dropzone.addEventListener('drop', (e) => {
        e.preventDefault();
        dropzone.classList.remove('dragover');
        if (e.dataTransfer.files.length > 0) {
            loadImage(e.dataTransfer.files[0]);
        }
    });

    // Process button
    processBtn.addEventListener('click', processImage);

    // Clear button
    clearBtn.addEventListener('click', clearResults);

    // Clear image button
    clearImageBtn.addEventListener('click', clearImage);
}

// Load ONNX model
async function loadModel() {
    try {
        updateStatus('Loading YOLO model...', 'loading');

        // Set WASM paths for ONNX Runtime
        ort.env.wasm.wasmPaths = {
            'ort-wasm-simd-threaded.jsep.mjs': 'https://cdn.jsdelivr.net/npm/onnxruntime-web/dist/ort-wasm-simd-threaded.jsep.mjs',
            'ort-wasm-simd-threaded.jsep.wasm': 'https://cdn.jsdelivr.net/npm/onnxruntime-web/dist/ort-wasm-simd-threaded.jsep.wasm'
        };

        // Create inference session with WebGPU
        session = await ort.InferenceSession.create('./yolo11n_640.onnx', {
            executionProviders: ['webgpu', 'wasm']
        });

        updateStatus('Model loaded successfully. Please upload an image.', 'success');
    } catch (error) {
        console.error('Error loading model:', error);
        updateStatus('Error loading model: ' + error.message, 'error');
    }
}

// Load and display image
function loadImage(file) {
    const reader = new FileReader();
    reader.onload = (e) => {
        const img = new Image();
        img.onload = () => {
            currentImage = img;

            // Resize canvas to match image aspect ratio (max 640px on longest side)
            const maxSize = 640;
            let width = img.width;
            let height = img.height;

            if (width > height) {
                if (width > maxSize) {
                    height = (height * maxSize) / width;
                    width = maxSize;
                }
            } else {
                if (height > maxSize) {
                    width = (width * maxSize) / height;
                    height = maxSize;
                }
            }

            inputCanvas.width = width;
            inputCanvas.height = height;

            // Draw image on input canvas maintaining aspect ratio
            inputCtx.clearRect(0, 0, inputCanvas.width, inputCanvas.height);
            inputCtx.drawImage(img, 0, 0, width, height);

            // Hide dropzone
            dropzone.classList.add('hidden');

            // Enable process and clear image buttons
            processBtn.disabled = false;
            clearImageBtn.disabled = false;

            updateStatus('Image loaded. Click "Process Image" to detect objects.', 'success');
        };
        img.src = e.target.result;
    };
    reader.readAsDataURL(file);
}

// Preprocess image for YOLO
function preprocessImage(img) {
    const canvas = document.createElement('canvas');
    canvas.width = 640;
    canvas.height = 640;
    const ctx = canvas.getContext('2d');

    // Draw and resize image
    ctx.drawImage(img, 0, 0, 640, 640);

    // Get image data
    const imageData = ctx.getImageData(0, 0, 640, 640);
    const pixels = imageData.data;

    // Convert to RGB float array and normalize [0, 255] -> [0, 1]
    const red = [];
    const green = [];
    const blue = [];

    for (let i = 0; i < pixels.length; i += 4) {
        red.push(pixels[i] / 255.0);
        green.push(pixels[i + 1] / 255.0);
        blue.push(pixels[i + 2] / 255.0);
    }

    // Combine into [1, 3, 640, 640] tensor
    const input = Float32Array.from([...red, ...green, ...blue]);

    return input;
}

// Non-Maximum Suppression
function nms(boxes, scores, iouThreshold = 0.45) {
    const selected = [];
    const indices = scores.map((_, i) => i).sort((a, b) => scores[b] - scores[a]);

    while (indices.length > 0) {
        const i = indices.shift();
        selected.push(i);

        // Filter out overlapping boxes (don't modify array during iteration)
        const remaining = [];
        for (let j = 0; j < indices.length; j++) {
            const iou = calculateIoU(boxes[i], boxes[indices[j]]);
            if (iou <= iouThreshold) {
                remaining.push(indices[j]);
            }
        }
        indices.length = 0;
        indices.push(...remaining);
    }

    return selected;
}

// Calculate Intersection over Union
function calculateIoU(box1, box2) {
    const x1 = Math.max(box1[0], box2[0]);
    const y1 = Math.max(box1[1], box2[1]);
    const x2 = Math.min(box1[2], box2[2]);
    const y2 = Math.min(box1[3], box2[3]);

    const intersection = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
    const area1 = (box1[2] - box1[0]) * (box1[3] - box1[1]);
    const area2 = (box2[2] - box2[0]) * (box2[3] - box2[1]);
    const union = area1 + area2 - intersection;

    return intersection / union;
}

// Process image with YOLO
async function processImage() {
    if (!currentImage || !session) {
        updateStatus('Please load an image and model first.', 'error');
        return;
    }

    try {
        updateStatus('Processing image...', 'loading');
        processBtn.disabled = true;

        // Preprocess image
        const input = preprocessImage(currentImage);
        const tensor = new ort.Tensor('float32', input, [1, 3, 640, 640]);

        // Run inference
        const feeds = { images: tensor };
        const results = await session.run(feeds);

        // Get output tensor
        const output = results[Object.keys(results)[0]];
        const outputData = output.data;

        // Process detections
        const detections = postProcess(outputData, output.dims);

        // Filter by selected object type
        const selectedType = document.getElementById('objectType').value;
        let filteredDetections = detections;

        if (selectedType !== 'all') {
            filteredDetections = detections.filter(det => det.label === selectedType);
        }

        // Draw results (filtered)
        drawDetections(filteredDetections);

        // Display results (filtered)
        displayResults(filteredDetections);

        updateStatus(`Detection complete! Found ${filteredDetections.length} ${selectedType === 'all' ? '' : selectedType} object${filteredDetections.length !== 1 ? 's' : ''}.`, 'success');
        processBtn.disabled = false;
    } catch (error) {
        console.error('Error processing image:', error);
        updateStatus('Error processing image: ' + error.message, 'error');
        processBtn.disabled = false;
    }
}

// Post-process YOLO output
function postProcess(data, dims) {
    const [batch, channels, numDetections] = dims;
    const confThreshold = 0.25;
    const iouThreshold = 0.45;

    const boxes = [];
    const scores = [];
    const classIds = [];

    // Parse detections
    for (let i = 0; i < numDetections; i++) {
        // Get class scores (skip first 4 values which are bbox coords)
        let maxScore = 0;
        let maxClass = 0;

        for (let j = 4; j < channels; j++) {
            const score = data[j * numDetections + i];
            if (score > maxScore) {
                maxScore = score;
                maxClass = j - 4;
            }
        }

        // Filter by confidence threshold
        if (maxScore > confThreshold) {
            // Get bbox coordinates (center_x, center_y, width, height)
            const cx = data[0 * numDetections + i];
            const cy = data[1 * numDetections + i];
            const w = data[2 * numDetections + i];
            const h = data[3 * numDetections + i];

            // Convert to (x1, y1, x2, y2)
            const x1 = cx - w / 2;
            const y1 = cy - h / 2;
            const x2 = cx + w / 2;
            const y2 = cy + h / 2;

            boxes.push([x1, y1, x2, y2]);
            scores.push(maxScore);
            classIds.push(maxClass);
        }
    }

    // Apply NMS
    const selected = nms(boxes, scores, iouThreshold);

    // Build final detections
    const detections = [];
    selected.forEach(i => {
        detections.push({
            box: boxes[i],
            score: scores[i],
            class: classIds[i],
            label: COCO_CLASSES[classIds[i]] || 'unknown'
        });
    });

    return detections;
}

// Draw detections on output canvas
function drawDetections(detections) {
    // Match output canvas size to input canvas (maintains aspect ratio)
    outputCanvas.width = inputCanvas.width;
    outputCanvas.height = inputCanvas.height;

    // Copy input canvas to output canvas
    outputCtx.clearRect(0, 0, outputCanvas.width, outputCanvas.height);
    outputCtx.drawImage(inputCanvas, 0, 0);

    // Calculate scale factor (YOLO processes at 640x640, but we display at native aspect ratio)
    const scaleX = inputCanvas.width / 640;
    const scaleY = inputCanvas.height / 640;

    // Draw bounding boxes
    detections.forEach((det, idx) => {
        const [x1, y1, x2, y2] = det.box;
        const color = COLORS[det.class % COLORS.length];

        // Scale coordinates to match display size
        const scaledX1 = x1 * scaleX;
        const scaledY1 = y1 * scaleY;
        const scaledX2 = x2 * scaleX;
        const scaledY2 = y2 * scaleY;

        // Draw box
        outputCtx.strokeStyle = color;
        outputCtx.lineWidth = 3;
        outputCtx.strokeRect(scaledX1, scaledY1, scaledX2 - scaledX1, scaledY2 - scaledY1);

        // Draw label background
        const label = `${det.label} ${(det.score * 100).toFixed(1)}%`;
        outputCtx.font = 'bold 16px Arial';
        const textWidth = outputCtx.measureText(label).width;
        outputCtx.fillStyle = color;
        outputCtx.fillRect(scaledX1, scaledY1 - 25, textWidth + 10, 25);

        // Draw label text
        outputCtx.fillStyle = 'white';
        outputCtx.fillText(label, scaledX1 + 5, scaledY1 - 7);
    });

    // Enable clear button
    clearBtn.disabled = false;
}

// Display detection results
function displayResults(detections) {
    // Count objects by class
    const counts = {};
    detections.forEach(det => {
        counts[det.label] = (counts[det.label] || 0) + 1;
    });

    // Format results
    let results = `Total objects detected: ${detections.length}\n\n`;
    results += 'Object counts:\n';
    results += '─'.repeat(40) + '\n';

    Object.entries(counts)
        .sort((a, b) => b[1] - a[1])
        .forEach(([label, count]) => {
            results += `${label.padEnd(20)} : ${count}\n`;
        });

    resultsText.value = results;
}

// Clear results
function clearResults() {
    // Clear output canvas
    outputCtx.clearRect(0, 0, outputCanvas.width, outputCanvas.height);

    // Clear results textarea
    resultsText.value = '';

    // Disable clear button
    clearBtn.disabled = true;

    updateStatus('Results cleared. Ready to process again.', 'success');
}

// Clear input image
function clearImage() {
    // Clear current image
    currentImage = null;

    // Clear input canvas
    inputCtx.clearRect(0, 0, inputCanvas.width, inputCanvas.height);

    // Clear output canvas
    outputCtx.clearRect(0, 0, outputCanvas.width, outputCanvas.height);

    // Clear results textarea
    resultsText.value = '';

    // Show dropzone again
    dropzone.classList.remove('hidden');

    // Disable all buttons except process (which will re-enable when new image is loaded)
    processBtn.disabled = true;
    clearBtn.disabled = true;
    clearImageBtn.disabled = true;

    // Reset file input
    fileInput.value = '';

    updateStatus('Image cleared. Please upload a new image.', 'success');
}

// Update status message
function updateStatus(message, type = '') {
    statusDiv.textContent = message;
    statusDiv.className = type;
}

// Initialize on page load
window.addEventListener('DOMContentLoaded', init);
