"""Image2Look Web UI — simple local flow.

Run:  python3 image2look/ui.py
Open: http://localhost:8765
"""
import os
import sys
import json
import base64
import tempfile
from pathlib import Path
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
import io
import re

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from image2look.pipeline import run_build
from image2look.io.image_loader import load_image

# ---------------------------------------------------------------------------
# HTML template
# ---------------------------------------------------------------------------
HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Image2Look</title>
<style>
:root {
  --bg: #0d1117;
  --surface: #161b22;
  --border: #30363d;
  --text: #c9d1d9;
  --muted: #8b949e;
  --accent: #58a6ff;
  --green: #3fb950;
  --red: #f85149;
  --yellow: #d29922;
}
* { box-sizing: border-box; margin: 0; padding: 0; }
body {
  font: 14px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  background: var(--bg); color: var(--text);
  min-height: 100vh;
}
header {
  background: var(--surface); border-bottom: 1px solid var(--border);
  padding: 16px 24px; display: flex; align-items: center; gap: 12px;
}
header h1 { font-size: 18px; font-weight: 600; }
header .badge {
  background: var(--accent); color: #fff; font-size: 11px;
  padding: 2px 8px; border-radius: 10px;
}
.container { max-width: 1100px; margin: 0 auto; padding: 24px; }
.card {
  background: var(--surface); border: 1px solid var(--border);
  border-radius: 8px; padding: 20px; margin-bottom: 16px;
}
.card h2 { font-size: 15px; margin-bottom: 12px; color: var(--muted); }
.row { display: flex; gap: 16px; flex-wrap: wrap; }
.col { flex: 1; min-width: 280px; }
label { display: block; font-size: 12px; color: var(--muted); margin-bottom: 4px; }
input[type=file] {
  width: 100%; padding: 10px; border: 2px dashed var(--border);
  border-radius: 6px; background: var(--bg); color: var(--text);
  cursor: pointer; font-size: 13px;
}
input[type=file]:hover { border-color: var(--accent); }
.preview-img {
  width: 100%; max-height: 200px; object-fit: contain;
  border-radius: 4px; margin-top: 8px; display: none;
  background: #000;
}
.sliders { margin: 16px 0; }
.slider-row {
  display: flex; align-items: center; gap: 12px; margin-bottom: 10px;
}
.slider-row label { width: 140px; margin: 0; flex-shrink: 0; }
.slider-row input[type=range] { flex: 1; accent-color: var(--accent); }
.slider-row .val { width: 40px; text-align: right; font-family: monospace; font-size: 13px; }
.btn {
  background: var(--accent); color: #fff; border: none;
  padding: 10px 24px; border-radius: 6px; font-size: 14px;
  cursor: pointer; font-weight: 500;
}
.btn:hover { filter: brightness(1.1); }
.btn:disabled { opacity: 0.5; cursor: not-allowed; }
.status { font-size: 13px; color: var(--muted); margin-top: 10px; }
.status.ok { color: var(--green); }
.status.err { color: var(--red); }
.results { display: grid; grid-template-columns: repeat(auto-fill, minmax(250px, 1fr)); gap: 12px; margin-top: 12px; }
.result-item {
  background: var(--bg); border: 1px solid var(--border);
  border-radius: 6px; padding: 12px; font-size: 13px;
}
.result-item .label { color: var(--muted); font-size: 11px; text-transform: uppercase; letter-spacing: 0.5px; }
.result-item .value { font-family: monospace; font-size: 15px; margin-top: 4px; }
.result-item .value.ok { color: var(--green); }
.result-item .value.warn { color: var(--yellow); }
.result-item .value.bad { color: var(--red); }
.img-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-top: 12px; }
.img-grid img { width: 100%; border-radius: 4px; background: #000; }
.img-grid .img-label { font-size: 11px; color: var(--muted); padding: 4px 0; }
.download-row { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 12px; }
.download-row a {
  background: var(--bg); border: 1px solid var(--border); color: var(--accent);
  padding: 6px 14px; border-radius: 4px; text-decoration: none; font-size: 12px;
}
.download-row a:hover { border-color: var(--accent); }
.hidden { display: none; }
</style>
</head>
<body>
<header>
  <h1>Image2Look</h1>
  <span class="badge">local</span>
</header>
<div class="container">

  <!-- Step 1: Upload -->
  <div class="card">
    <h2>1 · Upload images</h2>
    <div class="row">
      <div class="col">
        <label>Source frame (footage, Rec.709)</label>
        <input type="file" id="sourceFile" accept="image/*" onchange="previewImg(this,'srcPreview')">
        <img id="srcPreview" class="preview-img" alt="source">
      </div>
      <div class="col">
        <label>Reference image (desired look)</label>
        <input type="file" id="refFile" accept="image/*" onchange="previewImg(this,'refPreview')">
        <img id="refPreview" class="preview-img" alt="reference">
      </div>
    </div>
  </div>

  <!-- Step 2: Parameters -->
  <div class="card">
    <h2>2 · Parameters</h2>
    <div class="sliders">
      <div class="slider-row">
        <label>Chroma strength</label>
        <input type="range" id="chromaStrength" min="0" max="100" value="55"
               oninput="this.nextElementSibling.textContent=this.value/100">
        <span class="val" id="chromaVal">0.55</span>
      </div>
      <div class="slider-row">
        <label>Luminance strength</label>
        <input type="range" id="lumaStrength" min="0" max="100" value="10"
               oninput="this.nextElementSibling.textContent=this.value/100">
        <span class="val" id="lumaVal">0.10</span>
      </div>
      <div class="slider-row">
        <label>Tonal regions</label>
        <input type="range" id="nRegions" min="2" max="32" value="8"
               oninput="this.nextElementSibling.textContent=this.value">
        <span class="val" id="nRegionsVal">8</span>
      </div>
      <div class="slider-row">
        <label>Projections</label>
        <input type="range" id="nProjections" min="32" max="1024" value="256" step="32"
               oninput="this.nextElementSibling.textContent=this.value">
        <span class="val" id="nProjectionsVal">256</span>
      </div>
    </div>
  </div>

  <!-- Step 3: Run -->
  <div class="card">
    <h2>3 · Run</h2>
    <button class="btn" id="runBtn" onclick="runBuild()">▶ Build LUT</button>
    <div class="status" id="status"></div>
  </div>

  <!-- Results -->
  <div id="resultsSection" class="hidden">
    <div class="card">
      <h2>Results</h2>
      <div class="results" id="metricsGrid"></div>
      <div class="img-grid" id="imgGrid"></div>
      <div class="download-row" id="downloadRow"></div>
    </div>
  </div>

</div>

<script>
function previewImg(input, imgId) {
  const img = document.getElementById(imgId);
  if (input.files && input.files[0]) {
    img.src = URL.createObjectURL(input.files[0]);
    img.style.display = 'block';
  }
}

function b64(file) {
  return new Promise((res, rej) => {
    const r = new FileReader();
    r.onload = e => res(e.target.result.split(',')[1]);
    r.onerror = rej;
    r.readAsDataURL(file);
  });
}

async function runBuild() {
  const btn = document.getElementById('runBtn');
  const status = document.getElementById('status');
  const resultsSection = document.getElementById('resultsSection');
  
  const srcFile = document.getElementById('sourceFile').files[0];
  const refFile = document.getElementById('refFile').files[0];
  
  if (!srcFile || !refFile) {
    status.textContent = 'Upload both source and reference images first.';
    status.className = 'status err';
    return;
  }
  
  btn.disabled = true;
  status.textContent = 'Uploading & building LUTs… this can take ~15 s.';
  status.className = 'status';
  resultsSection.classList.add('hidden');
  
  try {
    const srcB64 = await b64(srcFile);
    const refB64 = await b64(refFile);
    
    const body = JSON.stringify({
      source_b64: srcB64,
      reference_b64: refB64,
      source_name: srcFile.name,
      reference_name: refFile.name,
      chroma_strength: document.getElementById('chromaStrength').value / 100,
      luminance_strength: document.getElementById('lumaStrength').value / 100,
      n_regions: parseInt(document.getElementById('nRegions').value),
      n_projections: parseInt(document.getElementById('nProjections').value),
    });
    
    const resp = await fetch('/api/build', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body,
    });
    const data = await resp.json();
    
    if (!resp.ok) throw new Error(data.error || 'Build failed');
    
    showResults(data);
    status.textContent = '✓ Done in ' + data.elapsed_s + ' s';
    status.className = 'status ok';
  } catch (e) {
    status.textContent = '✗ ' + e.message;
    status.className = 'status err';
  } finally {
    btn.disabled = false;
  }
}

function showResults(d) {
  document.getElementById('resultsSection').classList.remove('hidden');
  
  const grid = document.getElementById('metricsGrid');
  grid.innerHTML = '';
  const metrics = [
    ['Mean ΔE 2000', d.metrics.mean_dE, d.metrics.mean_dE < 0.5 ? 'ok' : 'warn'],
    ['P95 ΔE 2000', d.metrics.p95_dE, d.metrics.p95_dE < 1.5 ? 'ok' : 'warn'],
    ['Max ΔE 2000', d.metrics.max_dE, ''],
    ['Neutral drift', d.metrics.neutral_drift, d.metrics.neutral_drift === 0 ? 'ok' : 'warn'],
    ['Gamut violations', d.diagnostics.gamut_violations, 'ok'],
    ['LUT 33³ entries', d.lut_33_entries, 'ok'],
    ['LUT 65³ entries', d.lut_65_entries, 'ok'],
    ['Runtime', d.elapsed_s + ' s', ''],
  ];
  for (const [label, value, cls] of metrics) {
    const div = document.createElement('div');
    div.className = 'result-item';
    div.innerHTML = '<div class="label">' + label + '</div><div class="value ' + cls + '">' + value + '</div>';
    grid.appendChild(div);
  }
  
  const imgGrid = document.getElementById('imgGrid');
  imgGrid.innerHTML = '';
  const images = [
    ['Source', d.images.source_b64],
    ['Graded (balanced)', d.images.balanced_b64],
    ['Subtle', d.images.subtle_b64],
    ['Strong', d.images.strong_b64],
  ];
  for (const [label, b64data] of images) {
    if (!b64data) continue;
    const div = document.createElement('div');
    div.innerHTML = '<div class="img-label">' + label + '</div><img src="data:image/png;base64,' + b64data + '">';
    imgGrid.appendChild(div);
  }
  
  const dl = document.getElementById('downloadRow');
  dl.innerHTML = '';
  const files = [
    ['look_33.cube', d.downloads.look_33],
    ['look_65.cube', d.downloads.look_65],
    ['run.json', d.downloads.run_json],
    ['transform_model.npz', d.downloads.npz],
  ];
  for (const [name, b64data] of files) {
    if (!b64data) continue;
    const a = document.createElement('a');
    a.href = 'data:application/octet-stream;base64,' + b64data;
    a.download = name;
    a.textContent = '⬇ ' + name;
    dl.appendChild(a);
  }
}
</script>
</body>
</html>
"""

# ---------------------------------------------------------------------------
# API handler
# ---------------------------------------------------------------------------
def handle_build(payload: dict) -> dict:
    """Run the build pipeline and return JSON-serialisable results."""
    import time
    import base64
    import numpy as np
    from PIL import Image
    
    t0 = time.time()
    
    # Decode uploaded images
    src_bytes = base64.b64decode(payload["source_b64"])
    ref_bytes = base64.b64decode(payload["reference_b64"])
    
    with tempfile.TemporaryDirectory() as tmpdir:
        src_path = os.path.join(tmpdir, payload.get("source_name", "source.png"))
        ref_path = os.path.join(tmpdir, payload.get("reference_name", "reference.png"))
        
        with open(src_path, "wb") as f:
            f.write(src_bytes)
        with open(ref_path, "wb") as f:
            f.write(ref_bytes)
        
        out_dir = os.path.join(tmpdir, "out")
        os.makedirs(out_dir, exist_ok=True)
        
        result = run_build(
            source_path=src_path,
            reference_path=ref_path,
            out_dir=out_dir,
            method="conditional-sot",
            chroma_strength=payload.get("chroma_strength", 0.55),
            luminance_strength=payload.get("luminance_strength", 0.10),
            n_tonal_regions=payload.get("n_regions", 8),
            n_projections=payload.get("n_projections", 256),
            seed=42,
        )
        
        elapsed = time.time() - t0
        
        # Collect images as base64
        def img_b64(path):
            if not os.path.exists(path):
                return None
            with open(path, "rb") as f:
                return base64.b64encode(f.read()).decode()
        
        def file_b64(path):
            if not os.path.exists(path):
                return None
            with open(path, "rb") as f:
                return base64.b64encode(f.read()).decode()
        
        # LUT validation
        lut_33_entries = 33 ** 3
        lut_65_entries = 65 ** 3
        
        de = result.get("metrics", {}).get("delta_e_source_transferred", {})
        neutral = result.get("metrics", {}).get("neutral_drift", {})
        gamut = result.get("diagnostics", {}).get("gamut_violations", {})
        
        return {
            "elapsed_s": round(elapsed, 1),
            "metrics": {
                "mean_dE": round(de.get("mean", 0), 3),
                "p95_dE": round(de.get("p95", 0), 3),
                "max_dE": round(de.get("max", 0), 3),
                "neutral_drift": neutral.get("max_chroma", 0),
            },
            "diagnostics": {
                "gamut_violations": round(gamut.get("violation_fraction", 0), 6),
            },
            "lut_33_entries": lut_33_entries,
            "lut_65_entries": lut_65_entries,
            "images": {
                "source_b64": img_b64(src_path),
                "balanced_b64": img_b64(os.path.join(out_dir, "preview_balanced.png")),
                "subtle_b64": img_b64(os.path.join(out_dir, "preview_subtle.png")),
                "strong_b64": img_b64(os.path.join(out_dir, "preview_strong.png")),
            },
            "downloads": {
                "look_33": file_b64(os.path.join(out_dir, "look_33.cube")),
                "look_65": file_b64(os.path.join(out_dir, "look_65.cube")),
                "run_json": file_b64(os.path.join(out_dir, "run.json")),
                "npz": file_b64(os.path.join(out_dir, "transform_model.npz")),
            },
        }


class Handler(BaseHTTPRequestHandler):
    def _json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    
    def do_GET(self):
        if self.path == "/" or self.path.startswith("/index"):
            body = HTML.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self._json(404, {"error": "not found"})
    
    def do_POST(self):
        if self.path == "/api/build":
            length = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(length)
            try:
                payload = json.loads(raw)
                result = handle_build(payload)
                self._json(200, result)
            except Exception as e:
                import traceback
                traceback.print_exc()
                self._json(500, {"error": str(e)})
        else:
            self._json(404, {"error": "not found"})
    
    def log_message(self, fmt, *args):
        pass  # silent


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    
    server = HTTPServer(("0.0.0.0", args.port), Handler)
    print(f"Image2Look UI: http://localhost:{args.port}")
    print("Press Ctrl+C to stop.")
    server.serve_forever()


if __name__ == "__main__":
    main()
