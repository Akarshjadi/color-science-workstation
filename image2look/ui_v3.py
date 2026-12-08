"""V3 UI with Qwen AI controller.

Uses Qwen3.5-9B-MLX if model is available,
falls back to deterministic controller otherwise.
"""
import os
import sys
import json
import base64
import tempfile
import time
import hashlib
from pathlib import Path
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from image2look.io.image_loader import load_image, compute_hash
from image2look.colorscience.conversion import decode_rec709_gamma24, rgb_to_oklab
from image2look.v2.solver.pass_a import run_pass_a
from image2look.v2.node_compiler import (
    analyze_complexity,
    select_nodes,
    compile_graph,
    COMPLEXITY_GUIDELINES,
)
from image2look.v2.full_solver import analyze_telemetry, solve_9node_recipe

from image2look.v2.qwen_controller import create_controller, AIDecision

# Load controller once at startup
CONTROLLER = None
try:
    CONTROLLER = create_controller()
    print(f"[OK] Controller ready: {type(CONTROLLER).__name__}")
except Exception as e:
    print(f"[WARN] Controller init failed: {e}")
    from image2look.v2.qwen_controller import DeterministicFallbackController
    CONTROLLER = DeterministicFallbackController()

HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>AI Colorist</title>
<style>
:root {
  --bg: #0a0a0f;
  --surface: #12121a;
  --surface2: #1a1a28;
  --border: #2a2a3a;
  --text: #e0e0f0;
  --muted: #7a7a9a;
  --accent: #6366f1;
  --accent2: #818cf8;
  --green: #34d399;
  --red: #f87171;
  --yellow: #fbbf24;
}
* { box-sizing: border-box; margin: 0; padding: 0; }
body {
  font: 13px/1.6 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  background: var(--bg); color: var(--text); min-height: 100vh;
}
header {
  background: var(--surface); border-bottom: 1px solid var(--border);
  padding: 14px 24px; display: flex; align-items: center; gap: 10px;
}
header h1 { font-size: 16px; font-weight: 600; letter-spacing: -0.3px; }
.badge {
  background: var(--accent); color: #fff; font-size: 10px;
  padding: 2px 8px; border-radius: 10px; font-weight: 500;
}
.badge.ai { background: var(--green); }
.badge.fallback { background: var(--yellow); }
.container { max-width: 900px; margin: 0 auto; padding: 20px; }
.card {
  background: var(--surface); border: 1px solid var(--border);
  border-radius: 8px; padding: 18px; margin-bottom: 14px;
}
.card h2 {
  font-size: 11px; text-transform: uppercase; letter-spacing: 1px;
  color: var(--muted); margin-bottom: 10px;
}
.row { display: flex; gap: 14px; flex-wrap: wrap; }
.col { flex: 1; min-width: 260px; }
label { display: block; font-size: 11px; color: var(--muted); margin-bottom: 4px; }
input[type=file] {
  width: 100%; padding: 14px; border: 2px dashed var(--border);
  border-radius: 6px; background: var(--bg); color: var(--text);
  cursor: pointer; font-size: 12px; transition: border-color 0.2s;
}
input[type=file]:hover { border-color: var(--accent); }
.img-preview {
  width: 100%; max-height: 180px; object-fit: contain;
  border-radius: 4px; margin-top: 8px; display: none;
  background: #000; border: 1px solid var(--border);
}
.btn {
  background: var(--accent); color: #fff; border: none;
  padding: 12px 28px; border-radius: 6px; font-size: 14px;
  cursor: pointer; font-weight: 600; letter-spacing: 0.3px;
  transition: background 0.2s;
}
.btn:hover { background: var(--accent2); }
.btn:disabled { opacity: 0.4; cursor: not-allowed; }
.status { font-size: 12px; color: var(--muted); margin-top: 8px; min-height: 18px; }
.status.ok { color: var(--green); }
.status.err { color: var(--red); }
.result-section { display: none; }
.result-section.show { display: block; }
.section-title {
  font-size: 11px; text-transform: uppercase; letter-spacing: 1px;
  color: var(--muted); margin: 16px 0 8px;
}
.info-grid {
  display: grid; grid-template-columns: repeat(auto-fill, minmax(200px, 1fr));
  gap: 8px;
}
.info-item {
  background: var(--bg); border: 1px solid var(--border);
  border-radius: 6px; padding: 10px 12px;
}
.info-item .label { font-size: 10px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.5px; }
.info-item .value { font-size: 14px; font-weight: 600; margin-top: 2px; }
.info-item .value.ok { color: var(--green); }
.info-item .value.warn { color: var(--yellow); }
.info-item .value.bad { color: var(--red); }
.node-graph {
  display: flex; flex-wrap: wrap; gap: 6px; align-items: center; margin: 10px 0;
}
.node-box {
  background: var(--surface2); border: 1px solid var(--border);
  border-radius: 6px; padding: 8px 12px; font-size: 12px;
  min-width: 100px; text-align: center;
}
.node-box .n-label { font-weight: 600; color: var(--text); }
.node-box .n-purpose { font-size: 10px; color: var(--muted); margin-top: 2px; }
.node-arrow { color: var(--muted); font-size: 14px; }
.param-table { width: 100%; border-collapse: collapse; font-size: 12px; margin-top: 6px; }
.param-table th {
  text-align: left; padding: 6px 8px; background: var(--bg);
  border: 1px solid var(--border); font-size: 10px;
  text-transform: uppercase; letter-spacing: 0.5px; color: var(--muted);
}
.param-table td { padding: 6px 8px; border: 1px solid var(--border); }
.param-table td.val { font-family: monospace; color: var(--accent2); }
.param-table td.conf { font-size: 11px; }
.param-table td.conf.high { color: var(--green); }
.param-table td.conf.med { color: var(--yellow); }
.param-table td.conf.low { color: var(--red); }
.ai-badge {
  display: inline-block; background: var(--surface2);
  border: 1px solid var(--border); border-radius: 4px;
  padding: 4px 10px; font-size: 11px; color: var(--muted);
}
.ai-badge.model { color: var(--green); }

  .full-recipe-section { margin-top:16px; }
  .full-recipe-section h2 { font-size:14px; font-weight:600; color:var(--text); margin-bottom:10px; }
  .delta-bar { display:grid; grid-template-columns:repeat(auto-fit,minmax(120px,1fr)); gap:8px; margin-bottom:14px; }
  .delta-item { background:var(--surface2); border:1px solid var(--border); border-radius:8px; padding:8px 10px; }
  .delta-item .dl { font-size:10px; color:var(--text2); text-transform:uppercase; letter-spacing:.5px; }
  .delta-item .dv { font-family:var(--mono); font-size:14px; font-weight:600; color:var(--text); margin-top:2px; }
  .node-strip { display:flex; align-items:stretch; gap:6px; overflow-x:auto; padding:4px 0; margin-bottom:10px; }
  .node-card { min-width:130px; max-width:160px; flex-shrink:0; background:var(--surface2); border:1px solid var(--border); border-radius:8px; padding:10px; cursor:pointer; transition:all .15s; }
  .node-card:hover { border-color:var(--accent); }
  .node-card.selected { border-color:var(--accent); background:var(--surface); box-shadow:0 0 0 2px var(--accent); }
  .node-card .nid { font-size:9px; font-family:var(--mono); color:var(--text2); }
  .node-card .nlabel { font-size:11px; font-weight:600; color:var(--text); margin-top:2px; }
  .node-card .nconf { font-size:9px; margin-top:4px; padding:1px 6px; border-radius:4px; display:inline-block; }
  .node-card .nconf.high { background:rgba(52,211,153,.15); color:#34d399; }
  .node-card .nconf.medium { background:rgba(251,191,36,.15); color:#fbbf24; }
  .node-card .nconf.low { background:rgba(148,163,184,.15); color:#94a3b8; }
  .node-card .ntype { font-size:8px; color:var(--text2); margin-top:3px; text-transform:uppercase; letter-spacing:.5px; }
  .node-arrow { align-self:center; color:var(--accent); font-size:14px; flex-shrink:0; }
  .node-detail { background:var(--surface2); border:1px solid var(--border); border-radius:8px; padding:12px; margin-top:8px; display:none; }
  .node-detail.show { display:grid; grid-template-columns:1fr 1fr; gap:12px; }
  .nd-section { }
  .nd-title { font-size:10px; font-weight:600; color:var(--accent); text-transform:uppercase; letter-spacing:.5px; margin-bottom:6px; }
  .nd-purpose { font-size:11px; color:var(--text2); line-height:1.4; margin-bottom:8px; }
  .nd-controls { font-family:var(--mono); font-size:10px; color:var(--text); background:var(--surface); border:1px solid var(--border); border-radius:6px; padding:8px; white-space:pre-wrap; max-height:200px; overflow-y:auto; }
  .nd-verify { font-family:var(--mono); font-size:10px; color:var(--accent2); background:var(--surface); border:1px solid var(--border); border-radius:6px; padding:8px; white-space:pre-wrap; max-height:200px; overflow-y:auto; }
  .telemetry-grid { display:grid; grid-template-columns:1fr 1fr; gap:10px; margin-bottom:14px; }
  .telem-card { background:var(--surface2); border:1px solid var(--border); border-radius:8px; padding:10px; }
  .telem-card h3 { font-size:10px; font-weight:600; color:var(--text2); text-transform:uppercase; letter-spacing:.5px; margin-bottom:6px; }
  .telem-row { display:flex; justify-content:space-between; font-size:11px; padding:2px 0; }
  .telem-row .tl { color:var(--text2); }
  .telem-row .tv { font-family:var(--mono); color:var(--text); }
</style>
</head>
<body>
<header>
  <h1>AI Colorist</h1>
  <span class="badge ai" id="aiBadge">loading…</span>
</header>
<div class="container">

  <div class="card">
    <h2>Input</h2>
    <div class="row">
      <div class="col">
        <label>Source Frame — Normalised Rec.709 Gamma 2.4</label>
        <input type="file" id="srcFile" accept="image/*" onchange="prev(this,'srcImg')">
        <img id="srcImg" class="img-preview" alt="">
      </div>
      <div class="col">
        <label>Reference Image — Desired Look</label>
        <input type="file" id="refFile" accept="image/*" onchange="prev(this,'refImg')">
        <img id="refImg" class="img-preview" alt="">
      </div>
    </div>
  </div>

  <div class="card">
    <h2>Automatic Configuration</h2>
    <div class="info-grid">
      <div class="info-item">
        <div class="label">AI Model</div>
        <div class="value" id="autoModel">—</div>
      </div>
      <div class="info-item">
        <div class="label">Method</div>
        <div class="value" id="autoMethod">Auto-selected</div>
      </div>
      <div class="info-item">
        <div class="label">Node Count</div>
        <div class="value" id="autoNodes">1–9 (AI-selected)</div>
      </div>
      <div class="info-item">
        <div class="label">Chroma Strength</div>
        <div class="value" id="autoChroma">Auto-optimized</div>
      </div>
      <div class="info-item">
        <div class="label">Tonal Regions</div>
        <div class="value" id="autoRegions">Auto-selected</div>
      </div>
      <div class="info-item">
        <div class="label">Projections</div>
        <div class="value" id="autoProj">Auto-selected</div>
      </div>
    </div>
  </div>

  <div class="card">
    <button class="btn" id="genBtn" onclick="runAll()">⚡ Generate Node Structure</button>
    <div class="status" id="status"></div>
  </div>

  <div class="result-section" id="results">
    <div class="card">
      <h2>AI Decisions</h2>
      <div class="info-grid" id="decisionsGrid"></div>
      <div id="reasoning" style="margin-top:10px;font-size:12px;color:var(--muted);line-height:1.5;"></div>
    </div>

    <div class="card">
      <h2>Generated Node Graph</h2>
      <div class="node-graph" id="nodeGraph"></div>
      <div id="paramTables"></div>
    </div>

    <div class="card full-recipe-section" id="fullRecipeCard" style="display:none;">
      <h2>DI 9-Node Resolve Recipe (Deterministic Telemetry Solver)</h2>
      <div id="deltaBar" class="delta-bar"></div>
      <div class="telemetry-grid" id="telemetryGrid"></div>
      <div id="nodeStrip" class="node-strip"></div>
      <div id="nodeDetail" class="node-detail"></div>
    </div>

    <div class="card">
      <h2>Downloads</h2>
      <div id="downloads" style="display:flex;flex-wrap:wrap;gap:8px;"></div>
    </div>
  </div>

</div>

<script>
function prev(input, imgId) {
  const img = document.getElementById(imgId);
  if (input.files && input.files[0]) {
    img.src = URL.createObjectURL(input.files[0]);
    img.style.display = 'block';
  }
}
function b64(f) {
  return new Promise((res, rej) => {
    const r = new FileReader();
    r.onload = e => res(e.target.result.split(',')[1]);
    r.onerror = rej;
    r.readAsDataURL(f);
  });
}

async function runAll() {
  const btn = document.getElementById('genBtn');
  const status = document.getElementById('status');
  const results = document.getElementById('results');
  
  const sf = document.getElementById('srcFile').files[0];
  const rf = document.getElementById('refFile').files[0];
  if (!sf || !rf) {
    status.textContent = 'Upload both images first.';
    status.className = 'status err';
    return;
  }
  
  btn.disabled = true;
  status.textContent = 'AI analyzing & optimizing… ~30-90 s';
  status.className = 'status';
  results.classList.remove('show');
  
  try {
    const payload = JSON.stringify({
      source_b64: await b64(sf),
      reference_b64: await b64(rf),
      source_name: sf.name,
      reference_name: rf.name,
    });
    
    const resp = await fetch('/api/generate', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: payload,
    });
    const d = await resp.json();
    if (!resp.ok) throw new Error(d.error || 'Failed');
    
    showResults(d);
    status.textContent = '✓ Complete in ' + d.elapsed_s + ' s';
    status.className = 'status ok';
  } catch(e) {
    status.textContent = '✗ ' + e.message;
    status.className = 'status err';
  } finally {
    btn.disabled = false;
  }
}

function showResults(d) {
  document.getElementById('results').classList.add('show');
  
  // Update auto-config display
  document.getElementById('autoModel').textContent = d.ai ? d.ai.model_name.split('/').pop() : d.decisions.method;
  document.getElementById('autoChroma').textContent = d.decisions.chroma_strength;
  document.getElementById('autoLuma').textContent = d.decisions.luminance_strength;
  document.getElementById('autoRegions').textContent = d.decisions.tonal_regions;
  document.getElementById('autoNodes').textContent = d.graph.node_count + ' nodes';
  
  // Decisions
  const dg = document.getElementById('decisionsGrid');
  dg.innerHTML = '';
  const items = [
    ['AI Model', d.ai ? d.ai.model_name : '—', d.ai && d.ai.is_ai ? 'ok' : ''],
    ['Complexity', d.decisions.complexity_category, ''],
    ['Algorithm', d.decisions.algorithm, ''],
    ['Node range', (d.decisions.min_nodes || 1) + '\u2013' + (d.decisions.max_nodes || 9), ''],
    ['Exposure', d.decisions.exposure_stops, ''],
    ['Contrast', d.decisions.contrast, ''],
    ['Saturation', d.decisions.saturation_multiplier, ''],
    ['Skin conf.', d.decisions.skin_confidence, ''],
    ['Neutral conf.', d.decisions.neutral_confidence, ''],
    ['AI elapsed', d.ai ? d.ai.elapsed_s + 's' : '—', ''],
  ];
  for (const [l, v, cls] of items) {
    const div = document.createElement('div');
    div.className = 'info-item';
    div.innerHTML = '<div class="label">' + l + '</div><div class="value ' + cls + '">' + (v != null ? v : '\u2014') + '</div>';
    dg.appendChild(div);
  }
  
  // AI badge
  const badge = document.getElementById('aiBadge');
  if (d.ai) {
    badge.textContent = (d.ai.is_ai ? '\u25CF ' : '\u25C6 ') + d.ai.model_name.split('/').pop();
    badge.className = 'badge ' + (d.ai.is_ai ? 'ai' : 'fallback');
  }
  
  // Reasoning
  const reasoning = document.getElementById('reasoning');
  if (d.decisions.reasoning && d.decisions.reasoning.length > 0) {
    reasoning.innerHTML = '<strong>AI Reasoning:</strong><ul style="margin:6px 0 0 16px;">' +
      d.decisions.reasoning.map(r => '<li>' + r + '</li>').join('') + '</ul>';
  } else {
    reasoning.innerHTML = '';
  }
  
  // Node graph
  const ng = document.getElementById('nodeGraph');
  ng.innerHTML = '';
  d.graph.nodes.forEach((n, i) => {
    if (i > 0) {
      const ar = document.createElement('span');
      ar.className = 'node-arrow';
      ar.textContent = '\u2192';
      ng.appendChild(ar);
    }
    const box = document.createElement('div');
    box.className = 'node-box';
    box.innerHTML = '<div class="n-label">' + n.label + '</div><div class="n-purpose">' + n.purpose + '</div>';
    ng.appendChild(box);
  });
  
  // Parameter tables
  const pt = document.getElementById('paramTables');
  pt.innerHTML = '';
  d.graph.nodes.forEach(n => {
    const keys = Object.keys(n.parameters || {});
    if (keys.length === 0) return;
    const hdr = document.createElement('div');
    hdr.className = 'section-title';
    hdr.textContent = n.node_id + ' ' + n.label;
    pt.appendChild(hdr);
    
    const tbl = document.createElement('table');
    tbl.className = 'param-table';
    tbl.innerHTML = '<tr><th>Param</th><th>Value</th><th>Confidence</th></tr>';
    for (const k of keys) {
      const conf = (n.parameter_confidence || {})[k];
      const confClass = conf == null ? '' : conf > 0.7 ? 'high' : conf > 0.4 ? 'med' : 'low';
      tbl.innerHTML += '<tr><td>' + k + '</td><td class="val">' + JSON.stringify(n.parameters[k]) + '</td><td class="conf ' + confClass + '">' + (conf != null ? conf.toFixed(2) : '\u2014') + '</td></tr>';
    }
    pt.appendChild(tbl);
  });
  
  // Downloads
  const dl = document.getElementById('downloads');
  dl.innerHTML = '';
  const files = [
    ['node_graph.json', d.downloads.node_graph],
    ['grading_parameters.json', d.downloads.grading_parameters],
    ['solver_report.json', d.downloads.solver_report],
    ['model_decisions.json', d.downloads.model_decisions],
    ['run.json', d.downloads.run],
  ];
  for (const [name, b64data] of files) {
    if (!b64data) continue;
    const a = document.createElement('a');
    a.href = 'data:application/json;base64,' + b64data;
    a.download = name;
    a.textContent = '\u2B07 ' + name;
    a.style.cssText = 'background:var(--surface2);border:1px solid var(--border);color:var(--accent2);padding:8px 16px;border-radius:6px;text-decoration:none;font-size:12px;font-weight:500;';
    dl.appendChild(a);
  }

// Full recipe rendering
function renderFullRecipe(d) {
  const card = document.getElementById('fullRecipeCard');
  if (!d.full_recipe || !d.telemetry) return;
  card.style.display = 'block';
  
  // Delta bar
  const db = document.getElementById('deltaBar');
  const recipe = d.full_recipe;
  const ds = recipe.delta_summary || {};
  const deltas = [
    ['Exposure Δ', (ds.exposure_ev_delta >= 0 ? '+' : '') + ds.exposure_ev_delta + ' EV'],
    ['White Pt Shift', ds.white_point_shift || '—'],
    ['Contrast Char.', ds.contrast_character || '—'],
    ['Split-Tone Pair', ds.split_tone_pair || '—'],
  ];
  db.innerHTML = deltas.map(([l, v]) =>
    '<div class="delta-item"><div class="dl">' + l + '</div><div class="dv">' + v + '</div></div>'
  ).join('');
  
  // Telemetry
  const tg = document.getElementById('telemetryGrid');
  function telemCard(title, t) {
    const l = t.luma10Bit;
    return '<div class="telem-card"><h3>' + title + ' Telemetry (10-bit)</h3>' +
      '<div class="telem-row"><span class="tl">Luma P02</span><span class="tv">' + l.p02 + '</span></div>' +
      '<div class="telem-row"><span class="tl">Luma P50</span><span class="tv">' + l.p50 + '</span></div>' +
      '<div class="telem-row"><span class="tl">Luma P98</span><span class="tv">' + l.p98 + '</span></div>' +
      '<div class="telem-row"><span class="tl">Mean Sat</span><span class="tv">' + t.meanSatPct + '%</span></div>' +
      '<div class="telem-row"><span class="tl">Skin Detected</span><span class="tv">' + t.skinStats.detectedPct + '%</span></div>' +
      '<div class="telem-row"><span class="tl">Micro Texture</span><span class="tv">' + t.microTextureScore + '</span></div>' +
      '</div>';
  }
  tg.innerHTML = telemCard('Source', d.telemetry.source) + telemCard('Reference', d.telemetry.reference);
  
  // Node strip
  const strip = document.getElementById('nodeStrip');
  strip.innerHTML = '';
  const detail = document.getElementById('nodeDetail');
  detail.classList.remove('show');
  
  recipe.nodes.forEach((node, i) => {
    const card = document.createElement('div');
    card.className = 'node-card' + (i === 1 ? ' selected' : '');
    card.innerHTML =
      '<div class="nid">' + node.id + '</div>' +
      '<div class="nlabel">' + node.label + '</div>' +
      '<div class="nconf ' + node.confidence + '">' + node.confidence.toUpperCase() + '</div>' +
      '<div class="ntype">' + node.type + '</div>';
    card.onclick = function() {
      document.querySelectorAll('.node-card').forEach(c => c.classList.remove('selected'));
      card.classList.add('selected');
      showNodeDetail(node);
    };
    strip.appendChild(card);
    if (i < recipe.nodes.length - 1) {
      const arrow = document.createElement('div');
      arrow.className = 'node-arrow';
      arrow.textContent = '→';
      strip.appendChild(arrow);
    }
  });
  
  function showNodeDetail(node) {
    const detail = document.getElementById('nodeDetail');
    detail.classList.add('show');
    detail.innerHTML =
      '<div class="nd-section">' +
        '<div class="nd-title">' + node.id + ' · ' + node.label + '</div>' +
        '<div class="nd-purpose">' + node.purpose + '</div>' +
        '<div class="nd-title" style="margin-top:8px;">Resolve Panel Controls</div>' +
        '<div class="nd-controls">' + JSON.stringify(node.controls, null, 2) + '</div>' +
      '</div>' +
      '<div class="nd-section">' +
        '<div class="nd-title">Scope Verification Targets</div>' +
        '<div class="nd-verify">' + JSON.stringify(node.scope_verification || {}, null, 2) + '</div>' +
        '<div class="nd-title" style="margin-top:8px;">Confidence</div>' +
        '<div class="nconf ' + node.confidence + '" style="display:inline-block;padding:2px 8px;border-radius:4px;font-size:11px;">' +
        node.confidence.toUpperCase() + '</div>' +
      '</div>';
  }
  // Show node 02 by default
  if (recipe.nodes.length > 1) showNodeDetail(recipe.nodes[1]);
}

// Add full_recipe to downloads
function addFullRecipeDownload(d) {
  const dl = document.getElementById('downloads');
  if (d.downloads && d.downloads.full_recipe) {
    const a = document.createElement('a');
    a.href = 'data:application/json;base64,' + d.downloads.full_recipe;
    a.download = 'full_recipe.json';
    a.textContent = '\u2B07 full_recipe.json';
    a.style.cssText = 'background:var(--surface2);border:1px solid var(--border);color:var(--accent2);padding:8px 16px;border-radius:6px;text-decoration:none;font-size:12px;font-weight:500;';
    dl.appendChild(a);
  }
}
</script>
</body>
</html>
"""


def handle_generate(payload: dict) -> dict:
    """V3: AI-powered auto-selection. No manual parameters."""
    t0 = time.time()
    
    src_bytes = base64.b64decode(payload["source_b64"])
    ref_bytes = base64.b64decode(payload["reference_b64"])
    
    import io
    from PIL import Image
    
    with tempfile.TemporaryDirectory() as tmp:
        src_path = os.path.join(tmp, "source.png")
        ref_path = os.path.join(tmp, "reference.png")
        with open(src_path, "wb") as f:
            f.write(src_bytes)
        with open(ref_path, "wb") as f:
            f.write(ref_bytes)
        
        # Load
        src_enc, _ = load_image(src_path)
        ref_enc, _ = load_image(ref_path)
        src_lin = decode_rec709_gamma24(src_enc)
        ref_lin = decode_rec709_gamma24(ref_enc)
        
        # Numerical feature analysis
        src_oklab = rgb_to_oklab(src_lin)
        ref_oklab = rgb_to_oklab(ref_lin)
        
        src_luma = 0.2126 * src_lin[..., 0] + 0.7152 * src_lin[..., 1] + 0.0722 * src_lin[..., 2]
        ref_luma = 0.2126 * ref_lin[..., 0] + 0.7152 * ref_lin[..., 1] + 0.0722 * ref_lin[..., 2]
        
        src_chroma = np.stack([src_oklab[..., 1], src_oklab[..., 2]], axis=-1)
        ref_chroma = np.stack([ref_oklab[..., 1], ref_oklab[..., 2]], axis=-1)
        
        src_chroma_mag = np.hypot(src_oklab[..., 1], src_oklab[..., 2])
        ref_chroma_mag = np.hypot(ref_oklab[..., 1], ref_oklab[..., 2])
        
        neutral_conf = min(1.0, float((src_chroma_mag < 0.05).mean() * 10))
        skin_conf = min(1.0, float(((src_lin[..., 0] > src_lin[..., 1]) & (src_lin[..., 1] > src_lin[..., 2])).mean() * 5))
        
        luma_shift = float(src_luma.mean() - ref_luma.mean())
        chroma_shift = float(np.mean(np.abs(src_chroma - ref_chroma)))
        
        # Complexity analysis
        complexity, min_nodes, max_nodes = analyze_complexity(
            source_luma=src_luma, ref_luma=ref_luma,
            source_chroma=src_chroma, ref_chroma=ref_chroma,
            source_neutral_conf=neutral_conf, ref_neutral_conf=neutral_conf,
            skin_confidence=skin_conf,
            hue_spread_source=float(src_chroma_mag.std()),
            hue_spread_ref=float(ref_chroma_mag.std()),
        )
        
        # Build numerical summary for AI
        chroma_ratio = float(ref_chroma_mag.mean() / (src_chroma_mag.mean() + 1e-8))
        numerical_summary = {
            "source_luma_mean": float(src_luma.mean()),
            "source_luma_std": float(src_luma.std()),
            "source_chroma_mean": float(src_chroma_mag.mean()),
            "ref_luma_mean": float(ref_luma.mean()),
            "ref_luma_std": float(ref_luma.std()),
            "ref_chroma_mean": float(ref_chroma_mag.mean()),
            "neutral_confidence": neutral_conf,
            "skin_confidence": skin_conf,
            "contrast_ratio": float(src_luma.std() / (src_luma.mean() + 1e-8)),
            "luma_shift": luma_shift,
            "chroma_shift": chroma_shift,
            "chroma_ratio": chroma_ratio,
            "complexity_estimate": complexity,
        }
        
        # Pass A initialization
        import torch
        src_luma_t = torch.from_numpy(src_luma.astype(np.float32))
        ref_luma_t = torch.from_numpy(ref_luma.astype(np.float32))
        src_rgb_t = torch.from_numpy(src_lin.astype(np.float32))
        ref_rgb_t = torch.from_numpy(ref_lin.astype(np.float32))
        
        pass_a = run_pass_a(
            source_luma=src_luma_t,
            source_chroma=src_rgb_t,
            source_hue=torch.zeros_like(src_luma_t),
            ref_luma=ref_luma_t,
            ref_chroma=ref_rgb_t,
            ref_hue=torch.zeros_like(ref_luma_t),
            source_neutral_conf=neutral_conf,
            ref_neutral_conf=neutral_conf,
        )
        
        # Add Pass A params to numerical summary
        numerical_summary["exposure_stops"] = pass_a.params.get("exposure_stops", 0.0)
        numerical_summary["temp_shift_normalized"] = pass_a.params.get("temp_shift_normalized", 0.0)
        numerical_summary["saturation_multiplier"] = pass_a.params.get("saturation_multiplier", 1.0)
        numerical_summary["contrast"] = pass_a.params.get("contrast", 1.0)
        
        # --- AI Decision ---
        ai_t0 = time.time()
        try:
            # Use global controller (Qwen or deterministic fallback)
            global CONTROLLER
            ai_decision = CONTROLLER.analyze(
                source_image=np.ascontiguousarray(
                    (src_enc * 255).astype(np.uint8)
                ),
                reference_image=np.ascontiguousarray(
                    (ref_enc * 255).astype(np.uint8)
                ),
                numerical_summary=numerical_summary,
                previous_results=None,
            )
        except Exception as e:
            import traceback
            traceback.print_exc()
            from image2look.v2.qwen_controller import DeterministicFallbackController
            fallback = DeterministicFallbackController()
            ai_decision = fallback.analyze(
                source_image=np.ascontiguousarray((src_enc * 255).astype(np.uint8)),
                reference_image=np.ascontiguousarray((ref_enc * 255).astype(np.uint8)),
                numerical_summary=numerical_summary,
            )
        ai_elapsed = time.time() - ai_t0
        
        is_ai = not hasattr(CONTROLLER, 'model_name') or \
                'qwen' in getattr(CONTROLLER, 'model_path', '').lower() or \
                'mlx' in getattr(CONTROLLER, 'model_path', '').lower()
        
        # Use AI's decisions if available, otherwise fallback
        chroma_strength = ai_decision.hyperparameters.get("chroma_strength", 0.55)
        luma_strength = ai_decision.hyperparameters.get("luminance_strength", 0.10)
        tonal_regions = ai_decision.hyperparameters.get("tonal_regions", 4)
        projections = ai_decision.hyperparameters.get("projections", 128)
        
        # Build node plan from AI decision
        if ai_decision.node_plan:
            nodes = []
            for i, plan_node in enumerate(ai_decision.node_plan[:9], 1):
                from image2look.v2.node_compiler import NodeSpec
                param_conf = {}
                for pk, pv in plan_node.get("parameters_init", {}).items():
                    param_conf[pk] = min(1.0, 0.5)
                nodes.append(NodeSpec(
                    node_id=f"N{i:02d}",
                    index=i,
                    label=plan_node.get("label", "UNKNOWN"),
                    purpose=plan_node.get("purpose", ""),
                    operation_type=plan_node.get("operation_type", "general"),
                    parameters=plan_node.get("parameters_init", {}),
                    parameter_confidence=param_conf,
                    reason_for_inclusion=plan_node.get("reason_for_inclusion", ""),
                ))
        else:
            # Deterministic fallback node selection
            nodes = select_nodes(
                complexity=complexity,
                min_nodes=min_nodes,
                max_nodes=max_nodes,
                pass_a_params=pass_a.params,
                confidence=pass_a.confidence,
                skin_conf=skin_conf,
                source_neutral_conf=neutral_conf,
                ref_neutral_conf=neutral_conf,
            )
        
        graph = compile_graph(nodes, complexity, pass_a.confidence)
        
        # Full 9-node DI telemetry + deterministic solver
        ts = analyze_telemetry(src_lin)
        tr = analyze_telemetry(ref_lin)
        full_recipe = solve_9node_recipe(ts, tr)
        
        # Build output files
        out_dir = os.path.join(tmp, "out")
        os.makedirs(out_dir, exist_ok=True)
        
        grading_params = {
            "schema_version": "3.0",
            "engine_version": "v3-dynamic-node-ai",
            "complexity_category": ai_decision.complexity_category,
            "node_count": graph["node_count"],
            "selected_algorithm": ai_decision.selected_algorithm,
            "auto_config": {
                "chroma_strength": chroma_strength,
                "luminance_strength": luma_strength,
                "tonal_regions": tonal_regions,
                "projections": projections,
            },
            "primaries": {
                k: {"value": pass_a.params.get(k, 0.0), "confidence": pass_a.confidence.get("primaries", 0.5)}
                for k in ["exposure_stops", "contrast", "pivot", "temp_shift_normalized", "tint_shift_normalized", "saturation_multiplier"]
            },
        }
        
        solver_report = {
            "method": "v3-dynamic-node-ai",
            "complexity": ai_decision.complexity_category,
            "node_count": graph["node_count"],
            "pass_a_params": pass_a.params,
            "pass_a_warnings": pass_a.warnings,
            "chroma_strength": chroma_strength,
            "luminance_strength": luma_strength,
            "tonal_regions": tonal_regions,
            "projections": projections,
            "runtime_s": round(time.time() - t0, 2),
            "ai_model": getattr(CONTROLLER, 'model_name', getattr(CONTROLLER, 'model_path', 'unknown')),
        }
        
        model_decisions = {
            "model_name": getattr(CONTROLLER, 'model_name', getattr(CONTROLLER, 'model_path', 'unknown')),
            "is_ai_model": is_ai,
            "ai_elapsed_s": round(ai_elapsed, 2),
            "selected_algorithm": ai_decision.selected_algorithm,
            "complexity_category": ai_decision.complexity_category,
            "node_count_selected": graph["node_count"],
            "node_range_considered": [min_nodes, max_nodes],
            "chroma_strength": chroma_strength,
            "luminance_strength": luma_strength,
            "tonal_regions": tonal_regions,
            "projections": projections,
            "node_plan": ai_decision.node_plan if ai_decision.node_plan else [
                {"label": n.label, "purpose": n.purpose, "node_id": n.node_id}
                for n in nodes
            ],
            "reasoning": ai_decision.reasoning[:10],
            "rejected_candidates": ai_decision.rejected_candidates,
            "stop_reason": ai_decision.stop_reason,
        }
        
        run_meta = {
            "method": "v3-dynamic-node-ai",
            "complexity": ai_decision.complexity_category,
            "node_count": graph["node_count"],
            "chroma_strength": chroma_strength,
            "ai_model": model_decisions["model_name"],
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        
        import json as _json
        _json.dump(graph, open(os.path.join(out_dir, "node_graph.json"), "w"), indent=2, default=str)
        _json.dump(grading_params, open(os.path.join(out_dir, "grading_parameters.json"), "w"), indent=2, default=str)
        _json.dump(solver_report, open(os.path.join(out_dir, "solver_report.json"), "w"), indent=2, default=str)
        _json.dump(model_decisions, open(os.path.join(out_dir, "model_decisions.json"), "w"), indent=2, default=str)
        _json.dump(run_meta, open(os.path.join(out_dir, "run.json"), "w"), indent=2, default=str)
        _json.dump(full_recipe, open(os.path.join(out_dir, "full_recipe.json"), "w"), indent=2, default=str)
        
        def file_b64(name):
            p = os.path.join(out_dir, name)
            if os.path.exists(p):
                return base64.b64encode(open(p, "rb").read()).decode()
            return None
        
        elapsed = time.time() - t0
        
        return {
            "elapsed_s": round(elapsed, 1),
            "ai": {
                "model_name": model_decisions["model_name"],
                "is_ai": is_ai,
                "elapsed_s": round(ai_elapsed, 2),
            },
            "decisions": {
                "algorithm": ai_decision.selected_algorithm,
                "complexity_category": ai_decision.complexity_category,
                "chroma_strength": chroma_strength,
                "luminance_strength": luma_strength,
                "tonal_regions": tonal_regions,
                "projections": projections,
                "min_nodes": min_nodes,
                "max_nodes": max_nodes,
                "exposure_stops": round(pass_a.params.get("exposure_stops", 0.0), 3),
                "contrast": round(pass_a.params.get("contrast", 1.0), 3),
                "skin_confidence": round(skin_conf, 2),
                "reasoning": model_decisions["reasoning"][:5],
            },
            "graph": graph,
            "full_recipe": full_recipe,
            "telemetry": {"source": ts, "reference": tr},
            "downloads": {
                "node_graph": file_b64("node_graph.json"),
                "grading_parameters": file_b64("grading_parameters.json"),
                "solver_report": file_b64("solver_report.json"),
                "model_decisions": file_b64("model_decisions.json"),
                "run": file_b64("run.json"),
                "full_recipe": file_b64("full_recipe.json"),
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
        if self.path == "/":
            body = HTML.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self._json(404, {"error": "not found"})
    
    def do_POST(self):
        if self.path == "/api/generate":
            length = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(length)
            try:
                payload = json.loads(raw)
                result = handle_generate(payload)
                self._json(200, result)
            except Exception as e:
                import traceback
                traceback.print_exc()
                self._json(500, {"error": str(e)})
        else:
            self._json(404, {"error": "not found"})
    
    def log_message(self, fmt, *args):
        pass


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()
    
    print(f"Starting AI Colorist V3...")
    print(f"Controller: {type(CONTROLLER).__name__}")
    
    server = HTTPServer(("0.0.0.0", args.port), Handler)
    print(f"AI Colorist V3: http://localhost:{args.port}")
    print("Press Ctrl+C to stop.")
    server.serve_forever()


if __name__ == "__main__":
    main()
