#!/usr/bin/env python3
"""
COLMAP Unified Viewer
Handles both sparse point clouds and dense meshes with auto-detection
"""
import argparse
import os
from flask import Flask, send_file, render_template_string, jsonify
from pathlib import Path
import json
import struct

app = Flask(__name__)

# ============================================================
# CONFIGURE YOUR COLMAP WORKSPACE
# ============================================================
# Point this at a COLMAP workspace directory (it is searched for sparse/, dense/,
# and root-level .ply files). Override with the COLMAP_WORKSPACE environment
# variable or the --workspace command-line argument.
COLMAP_WORKSPACE = Path(os.environ.get('COLMAP_WORKSPACE', 'colmap_workspace'))

# Optional: serve an animated PLY frame SEQUENCE (frame_*.ply) from a directory,
# for remote data that a browser file-picker can't reach. Set via --sequence DIR.
# When set, the viewer runs in sequence-playback mode instead of workspace mode.
SEQUENCE_DIR = None
# ============================================================


def discover_sequence(seq_dir):
    """Return a sorted list of PLY frame filenames in a sequence directory."""
    seq_dir = Path(seq_dir)
    for pattern in ('frame_*.ply', 'mesh_*.ply', '*.ply'):
        files = sorted(seq_dir.glob(pattern),
                       key=lambda p: (len(p.name), p.name))  # natural-ish order
        if files:
            return [f.name for f in files]
    return []

def detect_ply_type(filepath):
    """
    Detect if PLY is a point cloud or mesh by checking for face elements.
    Returns 'mesh' if faces exist, 'points' otherwise.
    """
    try:
        with open(filepath, 'rb') as f:
            header = b''
            while b'end_header' not in header:
                header += f.read(1)
                if len(header) > 10000:  # Safety limit
                    break
            
            header_str = header.decode('ascii', errors='ignore').lower()
            
            # Check for face element
            if 'element face' in header_str:
                # Extract face count
                for line in header_str.split('\n'):
                    if 'element face' in line:
                        parts = line.strip().split()
                        if len(parts) >= 3:
                            face_count = int(parts[2])
                            if face_count > 0:
                                return 'mesh'
            return 'points'
    except Exception as e:
        print(f"Error detecting PLY type for {filepath}: {e}")
        return 'points'  # Default to points

def get_ply_vertex_count(filepath):
    """Get vertex count from PLY header"""
    try:
        with open(filepath, 'rb') as f:
            header = b''
            while b'end_header' not in header:
                header += f.read(1)
                if len(header) > 10000:
                    break
            
            header_str = header.decode('ascii', errors='ignore')
            for line in header_str.split('\n'):
                if 'element vertex' in line.lower():
                    parts = line.strip().split()
                    if len(parts) >= 3:
                        return int(parts[2])
    except:
        pass
    return 0

def discover_files():
    """
    Auto-discover PLY files in COLMAP workspace structure.
    Looks in sparse/*, dense/, and root directory.
    """
    files = []
    seen = set()
    
    # Common COLMAP output locations
    search_paths = [
        (COLMAP_WORKSPACE / 'sparse', 'Sparse'),
        (COLMAP_WORKSPACE / 'dense', 'Dense'),
        (COLMAP_WORKSPACE, 'Root'),
    ]
    
    # Check for numbered sparse directories (sparse/0, sparse/1, etc.)
    sparse_dir = COLMAP_WORKSPACE / 'sparse'
    if sparse_dir.exists():
        for subdir in sorted(sparse_dir.iterdir()):
            if subdir.is_dir() and subdir.name.isdigit():
                search_paths.insert(0, (subdir, f'Sparse/{subdir.name}'))
    
    for search_path, prefix in search_paths:
        if not search_path.exists():
            continue
            
        for ply_file in sorted(search_path.glob('*.ply')):
            if ply_file.name in seen:
                continue
            seen.add(ply_file.name)
            
            ply_type = detect_ply_type(ply_file)
            vertex_count = get_ply_vertex_count(ply_file)
            
            # Determine display name
            name = ply_file.stem
            if prefix != 'Root':
                name = f"{prefix}: {name}"
            
            files.append({
                'name': name,
                'file': str(ply_file.relative_to(COLMAP_WORKSPACE)),
                'type': ply_type,
                'vertices': vertex_count,
                'size_mb': round(ply_file.stat().st_size / (1024 * 1024), 1)
            })
    
    return files

HTML = """
<!DOCTYPE html>
<html>
<head>
    <title>COLMAP Viewer</title>
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <style>
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body { 
            background: #0d0d0d; 
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; 
            color: #e0e0e0; 
            overflow: hidden; 
        }
        #container { width: 100vw; height: 100vh; }
        
        .panel {
            position: fixed;
            background: rgba(18, 18, 22, 0.95);
            padding: 14px;
            border-radius: 10px;
            border: 1px solid rgba(255,255,255,0.08);
            backdrop-filter: blur(12px);
            font-size: 12px;
            z-index: 100;
        }
        
        #controls { top: 12px; right: 12px; width: 260px; max-height: calc(100vh - 24px); overflow-y: auto; }
        #stats { top: 12px; left: 12px; min-width: 200px; }
        #help { bottom: 12px; left: 12px; }
        
        #controls::-webkit-scrollbar { width: 5px; }
        #controls::-webkit-scrollbar-thumb { background: #333; border-radius: 3px; }
        
        h3 { 
            color: #7af; 
            font-size: 11px; 
            text-transform: uppercase; 
            letter-spacing: 1.2px;
            margin-bottom: 12px;
            padding-bottom: 8px;
            border-bottom: 1px solid rgba(255,255,255,0.08);
            display: flex;
            align-items: center;
            gap: 6px;
        }
        
        .stat-row {
            display: flex;
            justify-content: space-between;
            padding: 5px 0;
            border-bottom: 1px solid rgba(255,255,255,0.04);
        }
        .stat-label { color: #666; font-size: 11px; }
        .stat-value { color: #fff; font-weight: 500; font-size: 11px; }
        .stat-value.points { color: #4ecdc4; }
        .stat-value.mesh { color: #ff6b6b; }
        
        .section { margin-bottom: 16px; }
        .section-title {
            font-size: 10px;
            color: #555;
            text-transform: uppercase;
            letter-spacing: 0.8px;
            margin-bottom: 8px;
        }
        
        button {
            background: linear-gradient(180deg, #252530, #1a1a22);
            border: 1px solid rgba(255,255,255,0.08);
            color: #ccc;
            padding: 9px 12px;
            border-radius: 6px;
            cursor: pointer;
            font-size: 11px;
            transition: all 0.15s ease;
            width: 100%;
            margin: 3px 0;
            text-align: left;
        }
        button:hover { 
            background: linear-gradient(180deg, #303040, #252530);
            border-color: rgba(255,255,255,0.15);
            color: #fff;
        }
        button:active { transform: scale(0.98); }
        
        button.primary { 
            background: linear-gradient(180deg, #2a5a7a, #1a4a6a);
            border-color: rgba(100,180,255,0.3);
            color: #fff;
            text-align: center;
        }
        button.primary:hover { 
            background: linear-gradient(180deg, #3a6a8a, #2a5a7a);
        }
        
        .file-btn {
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        .file-btn .meta {
            font-size: 9px;
            color: #555;
            display: flex;
            gap: 8px;
        }
        .file-btn .type-badge {
            padding: 2px 6px;
            border-radius: 3px;
            font-size: 9px;
            font-weight: 600;
        }
        .file-btn .type-badge.points { background: rgba(78,205,196,0.2); color: #4ecdc4; }
        .file-btn .type-badge.mesh { background: rgba(255,107,107,0.2); color: #ff6b6b; }
        
        .file-btn.loaded {
            background: linear-gradient(180deg, #1a3a2a, #152520);
            border-color: rgba(100,200,150,0.3);
        }
        .file-btn.loaded .name::before { content: '✓ '; color: #4a8; }
        
        .btn-grid {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 4px;
        }
        .btn-grid button { 
            padding: 10px 4px; 
            text-align: center;
        }
        
        .slider-row {
            display: flex;
            align-items: center;
            gap: 10px;
            margin: 8px 0;
        }
        .slider-row label { 
            font-size: 10px; 
            color: #666; 
            min-width: 70px;
        }
        .slider-row input[type="range"] {
            flex: 1;
            height: 4px;
            -webkit-appearance: none;
            background: #2a2a2a;
            border-radius: 2px;
            outline: none;
        }
        .slider-row input[type="range"]::-webkit-slider-thumb {
            -webkit-appearance: none;
            width: 14px;
            height: 14px;
            background: #7af;
            border-radius: 50%;
            cursor: pointer;
        }
        .slider-row .value {
            font-size: 10px;
            color: #7af;
            min-width: 30px;
            text-align: right;
            font-weight: 500;
        }
        
        #file-list { margin-top: 8px; }
        
        .key {
            display: inline-block;
            background: #222;
            border: 1px solid #444;
            border-radius: 4px;
            padding: 3px 7px;
            font-family: monospace;
            font-size: 10px;
            min-width: 22px;
            text-align: center;
        }
        .shortcut { 
            display: flex; 
            align-items: center; 
            gap: 10px; 
            padding: 4px 0;
            font-size: 11px;
        }
        .shortcut span:last-child { color: #666; }
        
        #toggle-ui {
            position: fixed;
            top: 12px;
            left: 50%;
            transform: translateX(-50%);
            background: rgba(18,18,22,0.9);
            border: 1px solid rgba(255,255,255,0.1);
            color: #666;
            padding: 7px 16px;
            border-radius: 20px;
            font-size: 11px;
            cursor: pointer;
            z-index: 200;
            transition: all 0.2s;
        }
        #toggle-ui:hover { color: #fff; border-color: rgba(255,255,255,0.3); }
        
        body.ui-hidden .panel { opacity: 0; pointer-events: none; transition: opacity 0.2s; }
        body.ui-hidden #toggle-ui { opacity: 0.4; }
        
        #loading {
            position: fixed;
            top: 50%;
            left: 50%;
            transform: translate(-50%, -50%);
            background: rgba(0,0,0,0.85);
            padding: 24px 48px;
            border-radius: 10px;
            display: none;
            z-index: 300;
            text-align: center;
        }
        #loading.active { display: block; }
        #loading .spinner {
            width: 30px;
            height: 30px;
            border: 3px solid #333;
            border-top-color: #7af;
            border-radius: 50%;
            animation: spin 1s linear infinite;
            margin: 0 auto 12px;
        }
        @keyframes spin { to { transform: rotate(360deg); } }
        
        .color-swatch {
            width: 28px !important;
            height: 28px;
            padding: 0 !important;
            border-radius: 5px;
            border-width: 2px !important;
        }
        .color-swatch.active { border-color: #7af !important; }
        
        .toggle-row {
            display: flex;
            gap: 6px;
            margin: 4px 0;
        }
        .toggle-row button {
            flex: 1;
            text-align: center;
            padding: 8px;
        }
        .toggle-row button.active {
            background: linear-gradient(180deg, #2a4a5a, #1a3a4a);
            border-color: rgba(100,180,255,0.4);
            color: #7af;
        }
        
        .divider {
            height: 1px;
            background: rgba(255,255,255,0.06);
            margin: 14px 0;
        }
    </style>
</head>
<body>
    <div id="container"></div>
    <div id="loading"><div class="spinner"></div><span>Loading...</span></div>
    
    <button id="toggle-ui" onclick="document.body.classList.toggle('ui-hidden')">
        Toggle UI [H]
    </button>
    
    <div id="stats" class="panel">
        <h3>📊 Scene Info</h3>
        <div class="stat-row">
            <span class="stat-label">Type</span>
            <span class="stat-value" id="obj-type">-</span>
        </div>
        <div class="stat-row">
            <span class="stat-label">Vertices</span>
            <span class="stat-value" id="vertex-count">-</span>
        </div>
        <div class="stat-row">
            <span class="stat-label">Faces</span>
            <span class="stat-value" id="face-count">-</span>
        </div>
        <div class="stat-row">
            <span class="stat-label">Size</span>
            <span class="stat-value" id="bounds-size">-</span>
        </div>
        <div class="stat-row">
            <span class="stat-label">Center</span>
            <span class="stat-value" id="center">-</span>
        </div>
        <div class="stat-row">
            <span class="stat-label">Objects</span>
            <span class="stat-value" id="obj-count">0</span>
        </div>
    </div>
    
    <div id="controls" class="panel">
        <h3>🎮 COLMAP Viewer</h3>
        
        <div class="section">
            <div class="section-title">Files ({{ file_count }} found)</div>
            <button class="primary" onclick="loadAllFiles()">📂 Load All</button>
            <div id="file-list"></div>
        </div>
        
        <div class="divider"></div>
        
        <div class="section">
            <div class="section-title">Camera</div>
            <div class="btn-grid">
                <button onclick="setView('top')">Top</button>
                <button onclick="setView('front')">Front</button>
                <button onclick="setView('side')">Side</button>
                <button onclick="setView('iso')">Iso</button>
                <button onclick="fitToView()">Fit</button>
                <button onclick="resetCamera()">Reset</button>
            </div>
        </div>
        
        <div class="section">
            <div class="section-title">Point Cloud</div>
            <div class="slider-row">
                <label>Point Size</label>
                    <input type="range" id="point-size" min="0.0001" max="0.01" step="0.0001" value="0.001" oninput="updatePointSize(this.value)">
                    <span class="value" id="size-value">0.001</span>
            </div>
        </div>
        
        <div class="section">
            <div class="section-title">Mesh Display</div>
            <div class="toggle-row">
                <button id="btn-solid" class="active" onclick="setMeshMode('solid')">Solid</button>
                <button id="btn-wire" onclick="setMeshMode('wireframe')">Wire</button>
                <button id="btn-points" onclick="setMeshMode('points')">Points</button>
            </div>
            <div class="slider-row" style="margin-top: 10px;">
                <label>Opacity</label>
                <input type="range" id="mesh-opacity" min="0.1" max="1" step="0.1" value="1" oninput="updateMeshOpacity(this.value)">
                <span class="value" id="opacity-value">1.0</span>
            </div>
        </div>
        
        <div class="divider"></div>
        
        <div class="section">
            <div class="section-title">Scene</div>
            <div class="toggle-row">
                <button id="btn-grid" class="active" onclick="toggleGrid()">Grid</button>
                <button id="btn-axes" class="active" onclick="toggleAxes()">Axes</button>
                <button id="btn-box" onclick="toggleBoundingBox()">BBox</button>
            </div>
        </div>
        
        <div class="section">
            <div class="section-title">Background</div>
            <div class="btn-grid" style="grid-template-columns: repeat(6, 1fr);">
                <button class="color-swatch active" style="background:#0d0d0d" onclick="setBg(0x0d0d0d, this)"></button>
                <button class="color-swatch" style="background:#1a1a2e" onclick="setBg(0x1a1a2e, this)"></button>
                <button class="color-swatch" style="background:#2d2d2d" onclick="setBg(0x2d2d2d, this)"></button>
                <button class="color-swatch" style="background:#f0f0f0" onclick="setBg(0xf0f0f0, this)"></button>
                <button class="color-swatch" style="background:#001825" onclick="setBg(0x001825, this)"></button>
                <button class="color-swatch" style="background:#000" onclick="setBg(0x000000, this)"></button>
            </div>
        </div>
        
        <div class="divider"></div>
        
        <div class="section">
            <button onclick="screenshot()">📷 Screenshot (PNG)</button>
            <button onclick="clearScene()" style="margin-top: 6px; border-color: rgba(255,100,100,0.3);">🗑️ Clear Scene</button>
        </div>
    </div>

    <div id="help" class="panel">
        <h3>⌨️ Keys</h3>
        <div class="shortcut"><span class="key">H</span><span>Toggle UI</span></div>
        <div class="shortcut"><span class="key">F</span><span>Fit to view</span></div>
        <div class="shortcut"><span class="key">G</span><span>Grid</span></div>
        <div class="shortcut"><span class="key">W</span><span>Wireframe</span></div>
        <div class="shortcut"><span class="key">+/-</span><span>Point size</span></div>
        <div class="shortcut"><span class="key">1-4</span><span>Views</span></div>
    </div>

    <script type="importmap">
    {
        "imports": {
            "three": "https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js",
            "three/addons/": "https://cdn.jsdelivr.net/npm/three@0.160.0/examples/jsm/"
        }
    }
    </script>

    <script type="module">
        import * as THREE from 'three';
        import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
        import { PLYLoader } from 'three/addons/loaders/PLYLoader.js';

        let scene, camera, renderer, controls;
        let gridHelper, axesHelper, boundingBoxHelper;
        let showGrid = true, showAxes = true, showBBox = false;
        let meshMode = 'solid';
        
        const files = {{ files_json | safe }};
        const loadedObjects = [];
        const loadedFiles = new Set();

        function init() {
            scene = new THREE.Scene();
            scene.background = new THREE.Color(0x0d0d0d);

            camera = new THREE.PerspectiveCamera(60, window.innerWidth / window.innerHeight, 0.001, 10000);
            camera.position.set(5, 5, -5);

            renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
            renderer.setSize(window.innerWidth, window.innerHeight);
            renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
            document.getElementById('container').appendChild(renderer.domElement);

            controls = new OrbitControls(camera, renderer.domElement);
            controls.enableDamping = true;
            controls.dampingFactor = 0.05;
            controls.screenSpacePanning = true;
            controls.minDistance = 0.01;
            controls.maxDistance = 5000;

            // Grid
            gridHelper = new THREE.GridHelper(20, 40, 0x444444, 0x222222);
            scene.add(gridHelper);

            // Axes (RGB = XYZ)
            axesHelper = new THREE.AxesHelper(3);
            scene.add(axesHelper);

            // Lights
            const ambient = new THREE.AmbientLight(0xffffff, 0.6);
            scene.add(ambient);
            
            const dirLight1 = new THREE.DirectionalLight(0xffffff, 0.8);
            dirLight1.position.set(10, 10, 10);
            scene.add(dirLight1);
            
            const dirLight2 = new THREE.DirectionalLight(0xffffff, 0.3);
            dirLight2.position.set(-10, -5, -10);
            scene.add(dirLight2);

            window.addEventListener('resize', onResize);
            window.addEventListener('keydown', onKeyDown);

            createFileButtons();
            animate();
        }

        function createFileButtons() {
            const container = document.getElementById('file-list');
            files.forEach((file, idx) => {
                const btn = document.createElement('button');
                btn.className = 'file-btn';
                btn.id = 'file_' + idx;
                btn.innerHTML = `
                    <span class="name">${file.name}</span>
                    <span class="meta">
                        <span class="type-badge ${file.type}">${file.type === 'mesh' ? '▲' : '●'}</span>
                        <span>${file.size_mb}MB</span>
                    </span>
                `;
                btn.onclick = () => loadFile(idx);
                container.appendChild(btn);
            });
        }

        function loadFile(idx) {
            const file = files[idx];
            const btn = document.getElementById('file_' + idx);
            
            if (loadedFiles.has(idx)) {
                // Toggle visibility if already loaded
                const obj = loadedObjects.find(o => o.userData.fileIndex === idx);
                if (obj) {
                    obj.visible = !obj.visible;
                    btn.classList.toggle('loaded', obj.visible);
                }
                return;
            }
            
            document.getElementById('loading').classList.add('active');

            const loader = new PLYLoader();
            loader.load('/api/ply/' + encodeURIComponent(file.file), 
                (geometry) => {
                    geometry.computeBoundingBox();
                    geometry.computeBoundingSphere();
                    geometry.computeVertexNormals();
                    // In loadFile(), after geometry.computeVertexNormals():
                    geometry.rotateX(Math.PI);  // Flip 180° around X axis
                    let object;
                    
                    if (file.type === 'mesh' && geometry.index) {
                        // It's a mesh with faces
                        const material = new THREE.MeshStandardMaterial({
                            vertexColors: geometry.attributes.color ? true : false,
                            color: geometry.attributes.color ? 0xffffff : 0x888888,
                            flatShading: false,
                            side: THREE.DoubleSide,
                            metalness: 0.1,
                            roughness: 0.7,
                        });
                        
                        object = new THREE.Mesh(geometry, material);
                        object.userData.isMesh = true;
                    } else {
                        // It's a point cloud
                        const material = new THREE.PointsMaterial({
                            size: parseFloat(document.getElementById('point-size').value),
                            vertexColors: geometry.attributes.color ? true : false,
                            color: geometry.attributes.color ? 0xffffff : 0x4ecdc4,
                            sizeAttenuation: true
                        });
                        
                        object = new THREE.Points(geometry, material);
                        object.userData.isMesh = false;
                    }
                    
                    object.userData.fileIndex = idx;
                    object.userData.fileName = file.name;
                    
                    scene.add(object);
                    loadedObjects.push(object);
                    loadedFiles.add(idx);
                    
                    btn.classList.add('loaded');
                    
                    updateStats();
                    fitToView();
                    
                    document.getElementById('loading').classList.remove('active');
                },
                (progress) => {
                    if (progress.total) {
                        const pct = Math.round((progress.loaded / progress.total) * 100);
                        document.querySelector('#loading span').textContent = `Loading ${pct}%`;
                    }
                },
                (error) => {
                    console.error('Error loading:', error);
                    document.getElementById('loading').classList.remove('active');
                    alert(`Failed to load ${file.name}`);
                }
            );
        }

        function updateStats() {
            let totalVertices = 0;
            let totalFaces = 0;
            let lastType = '-';
            let combinedBox = new THREE.Box3();
            
            loadedObjects.forEach(obj => {
                if (!obj.visible) return;
                
                const geo = obj.geometry;
                if (geo.attributes.position) {
                    totalVertices += geo.attributes.position.count;
                }
                if (geo.index) {
                    totalFaces += geo.index.count / 3;
                }
                
                const box = new THREE.Box3().setFromObject(obj);
                combinedBox.union(box);
                
                lastType = obj.userData.isMesh ? 'Mesh' : 'Points';
            });
            
            document.getElementById('obj-type').textContent = lastType;
            document.getElementById('obj-type').className = 'stat-value ' + (lastType === 'Mesh' ? 'mesh' : 'points');
            document.getElementById('vertex-count').textContent = totalVertices.toLocaleString();
            document.getElementById('face-count').textContent = totalFaces > 0 ? totalFaces.toLocaleString() : '-';
            document.getElementById('obj-count').textContent = loadedObjects.filter(o => o.visible).length;
            
            if (loadedObjects.some(o => o.visible)) {
                const size = new THREE.Vector3();
                const center = new THREE.Vector3();
                combinedBox.getSize(size);
                combinedBox.getCenter(center);
                
                document.getElementById('bounds-size').textContent = 
                    `${size.x.toFixed(2)} × ${size.y.toFixed(2)} × ${size.z.toFixed(2)}`;
                document.getElementById('center').textContent = 
                    `${center.x.toFixed(1)}, ${center.y.toFixed(1)}, ${center.z.toFixed(1)}`;
            } else {
                document.getElementById('bounds-size').textContent = '-';
                document.getElementById('center').textContent = '-';
            }
        }

        window.loadAllFiles = async function() {
            for (let i = 0; i < files.length; i++) {
                if (!loadedFiles.has(i)) {
                    loadFile(i);
                    await new Promise(r => setTimeout(r, 300));
                }
            }
        };

        window.updatePointSize = function(value) {
            document.getElementById('size-value').textContent = value;
            loadedObjects.forEach(obj => {
                if (!obj.userData.isMesh && obj.material.size !== undefined) {
                    obj.material.size = parseFloat(value);
                }
            });
        };

        window.updateMeshOpacity = function(value) {
            document.getElementById('opacity-value').textContent = parseFloat(value).toFixed(1);
            loadedObjects.forEach(obj => {
                if (obj.userData.isMesh) {
                    obj.material.opacity = parseFloat(value);
                    obj.material.transparent = value < 1;
                }
            });
        };

        window.setMeshMode = function(mode) {
            meshMode = mode;
            document.querySelectorAll('.toggle-row button').forEach(b => b.classList.remove('active'));
            document.getElementById('btn-' + (mode === 'wireframe' ? 'wire' : mode)).classList.add('active');
            
            loadedObjects.forEach(obj => {
                if (obj.userData.isMesh) {
                    obj.material.wireframe = (mode === 'wireframe');
                    // For points mode, we'd need to swap the object - keeping simple for now
                }
            });
        };

        window.fitToView = function() {
            const visibleObjects = loadedObjects.filter(o => o.visible);
            if (visibleObjects.length === 0) return;
            
            const box = new THREE.Box3();
            visibleObjects.forEach(obj => box.expandByObject(obj));
            
            const center = new THREE.Vector3();
            const size = new THREE.Vector3();
            box.getCenter(center);
            box.getSize(size);
            
            const maxDim = Math.max(size.x, size.y, size.z);
            const fov = camera.fov * (Math.PI / 180);
            let distance = maxDim / (2 * Math.tan(fov / 2));
            distance *= 1.6;
            
            controls.target.copy(center);
            // -Z offset places the camera in front of the subject (its front faces -Z
            // in this data); +Y keeps the standard Y-up orientation.
            camera.up.set(0, 1, 0);
            camera.position.copy(center).add(new THREE.Vector3(distance * 0.5, distance * 0.5, -distance));
            controls.update();

            // Adjust grid
            gridHelper.position.y = box.min.y - 0.01;
            const gridScale = Math.max(1, Math.ceil(maxDim / 10) * 10 / 20);
            gridHelper.scale.setScalar(gridScale);
            
            // Update bounding box helper
            if (boundingBoxHelper) scene.remove(boundingBoxHelper);
            boundingBoxHelper = new THREE.Box3Helper(box, 0x888888);
            boundingBoxHelper.visible = showBBox;
            scene.add(boundingBoxHelper);
        };

        window.setView = function(view) {
            const visibleObjects = loadedObjects.filter(o => o.visible);
            if (visibleObjects.length === 0) return;
            
            const box = new THREE.Box3();
            visibleObjects.forEach(obj => box.expandByObject(obj));
            
            const center = new THREE.Vector3();
            const size = new THREE.Vector3();
            box.getCenter(center);
            box.getSize(size);
            
            const maxDim = Math.max(size.x, size.y, size.z);
            const distance = maxDim * 2;
            
            controls.target.copy(center);

            // The data is Y-up, but the subject's FRONT faces -Z (a generic Three.js
            // "front" preset at +Z lands behind the subject). So the front-facing
            // presets sit on the -Z side; "up" stays +Y.
            switch(view) {
                case 'top':
                    camera.position.set(center.x, center.y + distance, center.z);
                    camera.up.set(0, 0, 1);
                    break;
                case 'front':
                    // In front of the subject = on the -Z side, looking toward +Z.
                    camera.position.set(center.x, center.y, center.z - distance);
                    camera.up.set(0, 1, 0);
                    break;
                case 'side':
                    camera.position.set(center.x + distance, center.y, center.z);
                    camera.up.set(0, 1, 0);
                    break;
                case 'iso':
                    camera.position.set(
                        center.x + distance * 0.6,
                        center.y + distance * 0.6,
                        center.z - distance * 0.6
                    );
                    camera.up.set(0, 1, 0);
                    break;
            }
            controls.update();
        };

        window.resetCamera = function() {
            // Y-up; -Z so the default view faces the subject's front (see setView).
            camera.position.set(5, 5, -5);
            camera.up.set(0, 1, 0);
            controls.target.set(0, 0, 0);
            controls.update();
        };

        window.toggleGrid = function() {
            showGrid = !showGrid;
            gridHelper.visible = showGrid;
            document.getElementById('btn-grid').classList.toggle('active', showGrid);
        };

        window.toggleAxes = function() {
            showAxes = !showAxes;
            axesHelper.visible = showAxes;
            document.getElementById('btn-axes').classList.toggle('active', showAxes);
        };

        window.toggleBoundingBox = function() {
            showBBox = !showBBox;
            if (boundingBoxHelper) boundingBoxHelper.visible = showBBox;
            document.getElementById('btn-box').classList.toggle('active', showBBox);
        };

        window.setBg = function(color, btn) {
            scene.background = new THREE.Color(color);
            document.querySelectorAll('.color-swatch').forEach(b => b.classList.remove('active'));
            if (btn) btn.classList.add('active');
        };

        window.screenshot = function() {
            renderer.render(scene, camera);
            const link = document.createElement('a');
            link.download = `colmap_${Date.now()}.png`;
            link.href = renderer.domElement.toDataURL('image/png');
            link.click();
        };

        window.clearScene = function() {
            loadedObjects.forEach(obj => {
                scene.remove(obj);
                obj.geometry.dispose();
                if (Array.isArray(obj.material)) {
                    obj.material.forEach(m => m.dispose());
                } else {
                    obj.material.dispose();
                }
            });
            loadedObjects.length = 0;
            loadedFiles.clear();
            
            document.querySelectorAll('.file-btn').forEach(btn => btn.classList.remove('loaded'));
            updateStats();
        };

        function onKeyDown(e) {
            const key = e.key.toLowerCase();
            if (key === 'h') document.body.classList.toggle('ui-hidden');
            if (key === 'f') fitToView();
            if (key === 'g') toggleGrid();
            if (key === 'w') setMeshMode(meshMode === 'wireframe' ? 'solid' : 'wireframe');
            if (key === '=' || key === '+') {
                const slider = document.getElementById('point-size');
                slider.value = Math.min(20, parseFloat(slider.value) + 1);
                updatePointSize(slider.value);
            }
            if (key === '-') {
                const slider = document.getElementById('point-size');
                slider.value = Math.max(0.5, parseFloat(slider.value) - 1);
                updatePointSize(slider.value);
            }
            if (key === '1') setView('top');
            if (key === '2') setView('front');
            if (key === '3') setView('side');
            if (key === '4') setView('iso');
        }

        function onResize() {
            camera.aspect = window.innerWidth / window.innerHeight;
            camera.updateProjectionMatrix();
            renderer.setSize(window.innerWidth, window.innerHeight);
        }

        function animate() {
            requestAnimationFrame(animate);
            controls.update();
            renderer.render(scene, camera);
        }

        init();
    </script>
</body>
</html>
"""

SEQ_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>PLY Sequence Viewer - {{ seq_name }}</title>
<style>
  :root { color-scheme: dark; }
  * { box-sizing: border-box; }
  html, body { margin: 0; height: 100%; overflow: hidden;
    font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; }
  #app { position: fixed; inset: 0; }
  #ui { position: absolute; top: 12px; left: 12px; z-index: 10;
    background: rgba(20,22,28,0.88); color: #e8eaf0; padding: 14px 16px;
    border-radius: 10px; width: 300px; backdrop-filter: blur(6px);
    box-shadow: 0 6px 24px rgba(0,0,0,0.4); font-size: 13px; }
  #ui h1 { font-size: 14px; margin: 0 0 4px; font-weight: 600; }
  #ui .sub { color: #8a93a6; margin-bottom: 10px; }
  .row { display: flex; align-items: center; gap: 8px; margin-top: 10px; }
  button { background: #3a6df0; color: #fff; border: 0; border-radius: 6px;
    padding: 6px 12px; font-size: 13px; cursor: pointer; }
  button:disabled { background: #444a57; cursor: default; }
  input[type=range] { flex: 1; }
  #frameLabel { font-variant-numeric: tabular-nums; color: #cdd3df; min-width: 80px; text-align: right; }
  #status { margin-top: 10px; color: #7f8aa0; min-height: 16px; }
</style>
</head>
<body>
<div id="app"></div>
<div id="ui">
  <h1>{{ seq_name }}</h1>
  <div class="sub">{{ frame_count }} frames (served remotely)</div>
  <div class="row">
    <button id="playBtn">Play</button>
    <span id="frameLabel">0 / 0</span>
  </div>
  <div class="row"><input id="frameSlider" type="range" min="0" max="0" value="0"></div>
  <div class="row">
    <label for="fps" style="margin:0;">FPS</label>
    <input id="fps" type="number" min="1" max="120" value="24" style="width:64px;">
  </div>
  <div id="status">Loading frame 0...</div>
</div>

<script type="importmap">
{ "imports": {
  "three": "https://unpkg.com/three@0.160.0/build/three.module.js",
  "three/addons/": "https://unpkg.com/three@0.160.0/examples/jsm/"
}}
</script>
<script type="module">
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { PLYLoader } from 'three/addons/loaders/PLYLoader.js';

const FRAME_COUNT = {{ frame_count }};
const app = document.getElementById('app');
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x14161c);
const camera = new THREE.PerspectiveCamera(50, innerWidth/innerHeight, 0.01, 1000);
// The animated frames in this pipeline are Z-UP (the body's head-to-foot axis is Z,
// not Y). Tell Three.js so OrbitControls orbits around the vertical body axis and the
// figure stands up instead of lying down.
camera.up.set(0, 0, 1);
camera.position.set(0, -3, 1);    // look at the body from the front, slightly above
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(devicePixelRatio); renderer.setSize(innerWidth, innerHeight);
app.appendChild(renderer.domElement);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true; controls.target.set(0, 0, 0.9);
scene.add(new THREE.HemisphereLight(0xffffff, 0x333344, 1.1));
const dl = new THREE.DirectionalLight(0xffffff, 1.0); dl.position.set(2,-3,4); scene.add(dl);
// Grid lies in the XY plane (Z-up ground), matching the data convention.
const grid = new THREE.GridHelper(4, 16, 0x333842, 0x23262e);
grid.rotation.x = Math.PI / 2;
scene.add(grid);
addEventListener('resize', () => {
  camera.aspect = innerWidth/innerHeight; camera.updateProjectionMatrix();
  renderer.setSize(innerWidth, innerHeight);
});

const loader = new PLYLoader();
const cache = new Map();            // idx -> geometry (bounded LRU)
const MAX_CACHE = 60;
let current = null, frameIndex = 0, playing = false, lastT = 0, framed = false, loading = false;

const status = document.getElementById('status');
const playBtn = document.getElementById('playBtn');
const slider = document.getElementById('frameSlider');
const label = document.getElementById('frameLabel');
const fpsInput = document.getElementById('fps');
slider.max = Math.max(0, FRAME_COUNT - 1);

function buildObject(geo) {
  const hasColor = !!geo.getAttribute('color');
  if (geo.index && geo.index.count > 0) {
    geo.computeVertexNormals();
    return new THREE.Mesh(geo, new THREE.MeshStandardMaterial({
      vertexColors: hasColor, color: hasColor ? 0xffffff : 0x9aa3b2,
      roughness: 0.85, side: THREE.DoubleSide }));
  }
  return new THREE.Points(geo, new THREE.PointsMaterial({
    size: 0.006, vertexColors: hasColor, color: hasColor ? 0xffffff : 0x9aa3b2 }));
}
function frameCamera(geo) {
  geo.computeBoundingSphere(); const s = geo.boundingSphere; if (!s) return;
  controls.target.copy(s.center);
  const d = (s.radius * 2.6) || 3;
  // Z-up data: view from -Y (in front), keep camera up = +Z.
  camera.up.set(0, 0, 1);
  camera.position.set(s.center.x, s.center.y - d, s.center.z + s.radius*0.3);
  camera.near = Math.max(0.001, s.radius/100); camera.far = s.radius*100;
  camera.updateProjectionMatrix(); controls.update();
}
async function fetchGeo(idx) {
  if (cache.has(idx)) return cache.get(idx);
  const buf = await (await fetch('/api/seq/' + idx)).arrayBuffer();
  const geo = loader.parse(buf);
  cache.set(idx, geo);
  if (cache.size > MAX_CACHE) { const k = cache.keys().next().value; cache.delete(k); }
  return geo;
}
async function show(idx) {
  if (FRAME_COUNT === 0 || loading) return;
  loading = true;
  frameIndex = (idx + FRAME_COUNT) % FRAME_COUNT;
  try {
    const geo = await fetchGeo(frameIndex);
    if (current) scene.remove(current);
    current = buildObject(geo); scene.add(current);
    if (!framed) { frameCamera(geo); framed = true; }
    slider.value = frameIndex;
    label.textContent = (frameIndex+1) + ' / ' + FRAME_COUNT;
    status.textContent = '';
  } catch (e) { status.textContent = 'Error loading frame ' + frameIndex + ': ' + e; }
  loading = false;
}
playBtn.onclick = () => { playing = !playing; playBtn.textContent = playing ? 'Pause' : 'Play'; };
slider.oninput = () => { playing = false; playBtn.textContent = 'Play'; show(parseInt(slider.value,10)); };

function tick(t) {
  requestAnimationFrame(tick);
  if (playing && !loading && FRAME_COUNT > 1) {
    const fps = Math.min(120, Math.max(1, parseInt(fpsInput.value,10) || 24));
    if (t - lastT >= 1000/fps) { lastT = t; show(frameIndex + 1); }
  }
  controls.update(); renderer.render(scene, camera);
}
requestAnimationFrame(tick);
show(0);
</script>
</body>
</html>"""


@app.route('/')
def index():
    if SEQUENCE_DIR is not None:
        frames = discover_sequence(SEQUENCE_DIR)
        return render_template_string(
            SEQ_HTML, frame_count=len(frames), seq_name=Path(SEQUENCE_DIR).name)
    files = discover_files()
    return render_template_string(HTML, files_json=json.dumps(files), file_count=len(files))

@app.route('/api/ply/<path:filename>')
def serve_ply(filename):
    filepath = COLMAP_WORKSPACE / filename
    if not filepath.exists():
        return "Not found", 404
    return send_file(str(filepath), mimetype='application/octet-stream')

@app.route('/api/seq/info')
def seq_info():
    """Frame count for the served sequence."""
    frames = discover_sequence(SEQUENCE_DIR) if SEQUENCE_DIR is not None else []
    return jsonify({'count': len(frames), 'name': Path(SEQUENCE_DIR).name if SEQUENCE_DIR else ''})

@app.route('/api/seq/<int:idx>')
def seq_frame(idx):
    """Serve frame N (0-based) of the sequence by index."""
    if SEQUENCE_DIR is None:
        return "No sequence served", 404
    frames = discover_sequence(SEQUENCE_DIR)
    if idx < 0 or idx >= len(frames):
        return "Frame out of range", 404
    fp = Path(SEQUENCE_DIR) / frames[idx]
    if not fp.exists():
        return "Not found", 404
    return send_file(str(fp), mimetype='application/octet-stream')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="COLMAP unified PLY viewer (sparse + dense)")
    parser.add_argument(
        '--workspace', '-w', type=Path, default=COLMAP_WORKSPACE,
        help="COLMAP workspace directory to serve (default: $COLMAP_WORKSPACE or ./colmap_workspace)",
    )
    parser.add_argument(
        '--sequence', '-s', type=Path, default=None,
        help="Serve an animated PLY frame sequence (frame_*.ply) from this directory, "
             "with browser playback. Use this for remote data a local file-picker can't reach.",
    )
    parser.add_argument('--port', type=int, default=5007, help="Port to serve on")
    parser.add_argument('--host', default='0.0.0.0', help="Host to bind")
    args = parser.parse_args()
    COLMAP_WORKSPACE = args.workspace

    if args.sequence is not None:
        SEQUENCE_DIR = args.sequence
        frames = discover_sequence(SEQUENCE_DIR)
        print("=" * 65)
        print("🎞️  PLY Sequence Viewer (remote playback)")
        print("=" * 65)
        print(f"📁 Sequence: {SEQUENCE_DIR}")
        print(f"🎬 Discovered {len(frames)} frame(s)")
        print(f"🌐 Server: http://localhost:{args.port}")
        print("=" * 65)
    else:
        files = discover_files()
        print("=" * 65)
        print("🔬 COLMAP Unified Viewer - Sparse & Dense")
        print("=" * 65)
        print(f"📁 Workspace: {COLMAP_WORKSPACE}")
        print(f"📄 Discovered {len(files)} file(s):")
        print()
        for f in files:
            icon = '▲' if f['type'] == 'mesh' else '●'
            print(f"   {icon} {f['name']:<30} {f['type']:<6} {f['vertices']:>10,} verts  {f['size_mb']:>6.1f} MB")
        print()
        print(f"🌐 Server: http://localhost:{args.port}")
        print("=" * 65)

    app.run(host=args.host, port=args.port, debug=False)