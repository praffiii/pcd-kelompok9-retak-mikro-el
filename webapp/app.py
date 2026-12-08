"""
APLIKASI WEB DETEKSI RETAK MIKRO SEL SURYA (PYTHON FLASK + OPENCV)
Kelompok 9 PCD - S1 Informatika Fasilkom UPNVJ 2026

Halaman:
    /     : Halaman Contoh Penerapan Pipeline (penjelasan visual Langkah 1-5 pada contoh ELPV)
    /try  : Halaman Uji Citra (upload citra, atur parameter, bandingkan split, unduh hasil)

Cara menjalankan:
    python app.py
"""

import base64
import os
import threading
import time
import webbrowser

import cv2
import numpy as np
from flask import Flask, Response, jsonify, request

from solar_defect_pipeline import ClassicalSolarDefectPipeline


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB upload limit

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ELPV_IMG_DIR = os.path.join(BASE_DIR, "samples")  # bundled ELPV cells (CC BY-NC-SA 4.0)

PRESET_SAMPLES = {
    "cell0513": {
        "short": "Retak Berat (Grade C)",
        "label": "ELPV Mono Retak Berat (cell0513.png)",
        "path": os.path.join(ELPV_IMG_DIR, "cell0513.png"),
    },
    "cell0002": {
        "short": "Retak Ringan (Grade B)",
        "label": "ELPV Mono Retak Ringan (cell0002.png)",
        "path": os.path.join(ELPV_IMG_DIR, "cell0002.png"),
    },
    "cell0004": {
        "short": "Sel Normal (Grade A)",
        "label": "ELPV Mono Normal (cell0004.png)",
        "path": os.path.join(ELPV_IMG_DIR, "cell0004.png"),
    },
    "synthetic": {
        "short": "Citra Uji Sintetis",
        "label": "Citra Uji Sintetis (Buatan)",
        "path": "__SYNTHETIC__",
    },
}

SHARED_CSS = """
  :root {
    --chassis: #eceef1;
    --surface: #f7f8fa;
    --elevated: #ffffff;
    --darkroom: #0b0d10;
    --line: #cfd5de;
    --line-strong: #9aa4b2;
    --ink: #111317;
    --ink-soft: #4e5663;
    --accent: #d92d20;
    --accent-dim: rgba(217, 45, 32, 0.08);
    --ok: #15803d;
    --warn: #b45309;
    --crit: #d92d20;
    --radius: 4px;
    --font-display: "Bahnschrift", -apple-system, BlinkMacSystemFont, "Segoe UI", system-ui, sans-serif;
    --font-ui: -apple-system, BlinkMacSystemFont, "Segoe UI", system-ui, sans-serif;
    --font-mono: ui-monospace, "SF Mono", "Cascadia Mono", Menlo, Consolas, monospace;
  }

  *, *::before, *::after { box-sizing: border-box; }

  body {
    margin: 0;
    background-color: var(--chassis);
    background-image:
      linear-gradient(to right, rgba(17, 19, 23, 0.035) 1px, transparent 1px),
      linear-gradient(to bottom, rgba(17, 19, 23, 0.035) 1px, transparent 1px);
    background-size: 28px 28px;
    color: var(--ink);
    font-family: var(--font-ui);
    font-size: 14px;
    line-height: 1.48;
    min-height: 100dvh;
  }

  button, input { font-family: inherit; }
  button:focus-visible, input:focus-visible, a:focus-visible {
    outline: 2px solid var(--accent);
    outline-offset: 2px;
  }

  /* Shared Single-Line Top Navbar */
  .topbar {
    min-height: 58px;
    background: var(--elevated);
    border-bottom: 1px solid var(--line);
    padding: 0 24px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
  }
  .brand {
    display: flex;
    align-items: baseline;
    gap: 10px;
    min-width: 0;
  }
  .brand-mark {
    width: 10px;
    height: 10px;
    background: var(--accent);
    border-radius: 2px;
    display: inline-block;
    flex-shrink: 0;
    transform: translateY(-1px);
  }
  .brand-title {
    font-family: var(--font-display);
    font-size: 1.06rem;
    font-weight: 700;
    letter-spacing: -0.015em;
    white-space: nowrap;
  }
  .brand-meta {
    font-family: var(--font-mono);
    font-size: 0.73rem;
    color: var(--ink-soft);
    white-space: nowrap;
  }
  .nav-tabs {
    display: flex;
    align-items: center;
    gap: 6px;
    flex-shrink: 0;
  }
  .nav-link {
    display: inline-flex;
    align-items: center;
    height: 36px;
    padding: 0 14px;
    border-radius: var(--radius);
    text-decoration: none;
    font-size: 0.85rem;
    font-weight: 600;
    color: var(--ink-soft);
    border: 1px solid transparent;
    white-space: nowrap;
    transition: background-color 140ms ease, color 140ms ease, border-color 140ms ease;
  }
  .nav-link:hover {
    color: var(--ink);
    background: var(--chassis);
  }
  .nav-link.active {
    color: var(--ink);
    background: var(--surface);
    border-color: var(--line);
    box-shadow: inset 0 -2px 0 var(--accent);
  }
  .nav-link.cta {
    background: var(--ink);
    color: #ffffff;
    border-color: var(--ink);
  }
  .nav-link.cta:hover {
    background: #272c35;
    color: #ffffff;
  }
  .nav-link.cta.active {
    box-shadow: none;
    background: var(--accent);
    border-color: var(--accent);
  }

  .container {
    max-width: 1360px;
    margin: 0 auto;
    padding: 20px 24px 36px;
  }
  .card {
    background: var(--elevated);
    border: 1px solid var(--line);
    border-radius: var(--radius);
  }
  .btn {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 6px;
    height: 36px;
    padding: 0 15px;
    border-radius: var(--radius);
    font-size: 0.84rem;
    font-weight: 600;
    border: 1px solid var(--line);
    background: var(--elevated);
    color: var(--ink);
    cursor: pointer;
    text-decoration: none;
    white-space: nowrap;
    transition: background-color 140ms ease, border-color 140ms ease, transform 90ms ease;
  }
  .btn:hover { background: var(--chassis); border-color: var(--line-strong); }
  .btn:active { transform: translateY(1px); }
  .btn-primary {
    background: var(--ink);
    border-color: var(--ink);
    color: #ffffff;
  }
  .btn-primary:hover { background: #272c35; border-color: #272c35; }
  .btn-accent {
    background: var(--accent);
    border-color: var(--accent);
    color: #ffffff;
  }
  .btn-accent:hover { background: #b92318; border-color: #b92318; }

  @media (max-width: 860px) {
    .brand-meta { display: none; }
  }
  @media (max-width: 600px) {
    .topbar {
      padding: 10px 14px;
      flex-wrap: wrap;
      row-gap: 8px;
    }
    .container { padding: 14px 14px 28px; }
    .brand-title { font-size: 0.98rem; }
  }
"""


def _render_topbar(active_page: str) -> str:
    cls_demo = "nav-link active" if active_page == "demo" else "nav-link"
    cls_try = "nav-link cta active" if active_page == "try" else "nav-link cta"
    return f"""
<header class="topbar">
  <div class="brand">
    <span class="brand-mark" aria-hidden="true"></span>
    <span class="brand-title">EL Solar Inspector</span>
    <span class="brand-meta">Kelompok 9 PCD UPNVJ</span>
  </div>
  <nav class="nav-tabs" aria-label="Navigasi Halaman">
    <a href="/" class="{cls_demo}">Contoh Penerapan</a>
    <a href="/try" class="{cls_try}">Uji Citra Sendiri</a>
  </nav>
</header>
"""


def _make_synthetic() -> np.ndarray:
    """Membuat citra uji sintetis 300x300 dengan dua busbar dan satu garis retak."""
    img = np.full((300, 300), 180, dtype=np.uint8)
    y, x = np.ogrid[:300, :300]
    img = np.clip(img - np.sqrt((x - 150) ** 2 + (y - 150) ** 2) * 0.25, 0, 255).astype(
        np.uint8
    )
    img[100:103, :] = 40
    img[200:203, :] = 40
    cv2.line(img, (75, 45), (215, 245), 35, 2)
    return img


def _load_preset_image(preset_key: str) -> tuple[np.ndarray, str]:
    info = PRESET_SAMPLES.get(preset_key) or PRESET_SAMPLES["cell0513"]
    path = info["path"]
    if path == "__SYNTHETIC__":
        return _make_synthetic(), info["label"]
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Sampel bawaan tidak ditemukan: {os.path.basename(path)}")
    return img, info["label"]


def _encode_png_b64(img_bgr_or_gray: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", img_bgr_or_gray)
    if not ok:
        raise ValueError("Gagal mengenkode gambar PNG.")
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _clamp_float(val, lo: float, hi: float, default: float) -> float:
    try:
        return max(lo, min(hi, float(val)))
    except (TypeError, ValueError):
        return default


def _clamp_int(val, lo: int, hi: int, default: int) -> int:
    try:
        return max(lo, min(hi, int(float(val))))
    except (TypeError, ValueError):
        return default


@app.route("/", methods=["GET"])
def page_showcase():
    """Halaman 1: Contoh penerapan pipeline 5-langkah pada sampel nyata ELPV."""
    html = f"""<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16'%3E%3Crect width='16' height='16' rx='3' fill='%23111317'/%3E%3Cpath d='M5 2l3 5-2 3 4 4' stroke='%23d92d20' stroke-width='2' fill='none'/%3E%3C/svg%3E">
<title>Contoh Penerapan Pipeline - EL Solar Inspector</title>
<style>
  {SHARED_CSS}

  .hero-strip {{
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    gap: 20px;
    flex-wrap: wrap;
    margin-bottom: 18px;
  }}
  .hero-copy h1 {{
    font-family: var(--font-display);
    font-size: clamp(1.5rem, 2.4vw, 2.05rem);
    line-height: 1.12;
    letter-spacing: -0.02em;
    margin: 0 0 6px;
  }}
  .hero-copy p {{
    margin: 0;
    max-width: 62ch;
    color: var(--ink-soft);
    font-size: 0.94rem;
  }}

  .sample-tabs {{
    display: inline-flex;
    flex-wrap: wrap;
    gap: 6px;
    background: var(--elevated);
    border: 1px solid var(--line);
    border-radius: var(--radius);
    padding: 4px;
  }}
  .sample-tab {{
    border: none;
    background: transparent;
    color: var(--ink-soft);
    font-size: 0.82rem;
    font-weight: 600;
    padding: 7px 12px;
    border-radius: 3px;
    cursor: pointer;
    transition: background-color 140ms ease, color 140ms ease;
  }}
  .sample-tab:hover {{
    background: var(--chassis);
    color: var(--ink);
  }}
  .sample-tab.active {{
    background: var(--ink);
    color: #ffffff;
  }}

  /* Summary Banner for Selected Example */
  .example-summary {{
    padding: 14px 18px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 14px;
    margin-bottom: 16px;
  }}
  .ex-left {{
    display: flex;
    align-items: center;
    gap: 12px;
    flex-wrap: wrap;
  }}
  .status-pill {{
    display: inline-flex;
    align-items: center;
    gap: 7px;
    font-family: var(--font-display);
    font-size: 1.05rem;
    font-weight: 700;
    padding: 4px 12px;
    border-radius: var(--radius);
    border: 1px solid var(--line);
    background: var(--surface);
  }}
  .dot {{
    width: 9px;
    height: 9px;
    border-radius: 999px;
    background: var(--ok);
  }}
  .ex-desc {{
    font-size: 0.88rem;
    color: var(--ink-soft);
  }}
  .ex-desc strong {{
    color: var(--ink);
    font-family: var(--font-mono);
    font-size: 0.82rem;
  }}
  .ex-metrics {{
    display: flex;
    gap: 18px;
    flex-wrap: wrap;
    font-family: var(--font-mono);
    font-size: 0.84rem;
  }}
  .ex-metrics span {{ color: var(--ink-soft); }}
  .ex-metrics strong {{ color: var(--ink); font-weight: 700; }}

  /* 5-Step Sequential Storyboard */
  .pipeline-flow {{
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 12px;
    margin-bottom: 18px;
  }}
  @media (max-width: 1120px) {{
    .pipeline-flow {{ grid-template-columns: repeat(3, minmax(0, 1fr)); }}
  }}
  @media (max-width: 660px) {{
    .pipeline-flow {{ grid-template-columns: 1fr; }}
  }}

  .step-card {{
    background: var(--elevated);
    border: 1px solid var(--line);
    border-radius: var(--radius);
    padding: 12px;
    display: flex;
    flex-direction: column;
    gap: 9px;
    transition: border-color 140ms ease;
  }}
  .step-card:hover {{ border-color: var(--line-strong); }}
  .step-card.final {{ border-top: 3px solid var(--accent); }}

  .step-head {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 6px;
  }}
  .step-num {{
    font-family: var(--font-mono);
    font-size: 0.72rem;
    font-weight: 700;
    color: var(--accent);
    letter-spacing: 0.04em;
  }}
  .step-tech {{
    font-family: var(--font-mono);
    font-size: 0.69rem;
    color: var(--ink-soft);
    background: var(--surface);
    border: 1px solid var(--line);
    padding: 1px 6px;
    border-radius: 2px;
  }}
  .step-title {{
    font-family: var(--font-display);
    font-size: 0.98rem;
    font-weight: 700;
    line-height: 1.2;
    margin: 0;
  }}
  .step-img-box {{
    width: 100%;
    aspect-ratio: 1 / 1;
    background: var(--darkroom);
    border: 1px solid #22262e;
    border-radius: 3px;
    overflow: hidden;
    cursor: zoom-in;
  }}
  .step-img-box img {{
    width: 100%;
    height: 100%;
    object-fit: contain;
    image-rendering: pixelated;
    display: block;
  }}
  .step-why {{
    font-size: 0.82rem;
    color: var(--ink-soft);
    margin: 0;
    line-height: 1.42;
  }}

  /* Bottom Transition Bar to /try */
  .cta-footer {{
    padding: 18px 22px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 14px;
    background: var(--surface);
  }}
  .cta-footer h2 {{
    font-family: var(--font-display);
    font-size: 1.12rem;
    margin: 0 0 3px;
  }}
  .cta-footer p {{
    margin: 0;
    font-size: 0.86rem;
    color: var(--ink-soft);
  }}

  /* Zoom Modal */
  .modal {{
    display: none;
    position: fixed;
    inset: 0;
    background: rgba(11, 13, 16, 0.82);
    align-items: center;
    justify-content: center;
    z-index: 60;
    padding: 20px;
  }}
  .modal.open {{ display: flex; }}
  .modal-box {{
    background: var(--elevated);
    border: 1px solid var(--line);
    border-radius: var(--radius);
    padding: 16px;
    max-width: 520px;
    width: 100%;
  }}
  .modal-box img {{
    width: 100%;
    aspect-ratio: 1 / 1;
    object-fit: contain;
    image-rendering: pixelated;
    background: var(--darkroom);
    border-radius: 3px;
    display: block;
    margin: 10px 0;
  }}
</style>
</head>
<body>

{_render_topbar("demo")}

<main class="container">
  <section class="hero-strip">
    <div class="hero-copy">
      <h1>Contoh Penerapan Pipeline Deteksi Retak Mikro</h1>
      <p>Citra EL sel surya monokristalin diproses dalam lima langkah pengolahan citra klasik, tanpa data latih, hingga menghasilkan luas retak (DAR) dan Grade A, B, atau C. Klik gambar untuk memperbesar.</p>
    </div>

    <div class="sample-tabs" role="tablist" aria-label="Pilih Contoh Kasus ELPV">
      <button type="button" class="sample-tab" data-key="cell0004" onclick="loadExample('cell0004')">1. Normal (Grade A)</button>
      <button type="button" class="sample-tab" data-key="cell0002" onclick="loadExample('cell0002')">2. Retak Ringan (Grade B)</button>
      <button type="button" class="sample-tab active" data-key="cell0513" onclick="loadExample('cell0513')">3. Retak Berat (Grade C)</button>
    </div>
  </section>

  <section class="card example-summary" aria-label="Ringkasan Contoh">
    <div class="ex-left">
      <div class="status-pill">
        <span id="exDot" class="dot"></span>
        <span id="exGrade">Memuat...</span>
      </div>
      <div class="ex-desc">
        Sampel: <strong id="exSource">cell0513.png</strong> | <span id="exNote">Memproses...</span>
      </div>
    </div>
    <div class="ex-metrics">
      <div><span>Luas Retak (DAR):</span> <strong id="exDar">0.00%</strong></div>
      <div><span>Piksel Cacat:</span> <strong id="exPixels">0 px</strong></div>
      <div><span>Waktu CPU:</span> <strong id="exTime">0 ms</strong></div>
    </div>
  </section>

  <section class="pipeline-flow" id="pipelineFlow" aria-label="Urutan 5 Langkah Pemrosesan"></section>

  <section class="card cta-footer">
    <div>
      <h2>Ingin menguji citra EL Anda sendiri?</h2>
      <p>Buka halaman Uji Citra untuk mengunggah PNG/JPG, membandingkan citra asli dengan hasil deteksi, dan mengatur parameter.</p>
    </div>
    <a href="/try" class="btn btn-accent">Buka halaman Uji Citra</a>
  </section>
</main>

<div id="zoomModal" class="modal" onclick="this.classList.remove('open')">
  <div class="modal-box" onclick="event.stopPropagation()">
    <div style="display:flex; justify-content:space-between; align-items:center; gap:10px;">
      <strong id="modalTitle" style="font-family:var(--font-display); font-size:1.05rem;"></strong>
      <button type="button" class="btn" style="height:28px; padding:0 10px;" onclick="document.getElementById('zoomModal').classList.remove('open')">Tutup</button>
    </div>
    <img id="modalImg" src="" alt="Perbesaran Tahap">
    <p id="modalDesc" style="margin:0; font-size:0.84rem; color:var(--ink-soft);"></p>
  </div>
</div>

<script>
const STEP_TECHS = ['Grayscale', 'Median + CLAHE', 'Masker + Top-Hat', 'Otsu (T ≥ 15)', 'Closing + CCL + DAR'];
const STEP_WHYS = [
  'Citra keabuan dari dataset ELPV (300 × 300 piksel). Retak tampak sebagai garis gelap tipis.',
  'Median 3×3 menghapus derau impuls; CLAHE meratakan kontras lokal sehingga area redup ikut terbaca.',
  'Busbar dan tepi sel dimasker (biru) agar tidak terbaca sebagai retak; Black Top-Hat mengangkat garis gelap tipis.',
  'Ambang T = max(T Otsu, 15) memisahkan kandidat retak. Jika respons tertinggi di bawah 15, sel dinyatakan bersih.',
  'Closing 3×3 menyambung retak yang terputus; CCL membuang objek kecil atau bulat. Retak yang lolos ditandai merah dan dihitung DAR.'
];

async function loadExample(presetKey) {{
  document.querySelectorAll('.sample-tab').forEach((b) => {{
    b.classList.toggle('active', b.dataset.key === presetKey);
  }});

  const fd = new FormData();
  fd.append('preset', presetKey);
  fd.append('clip_limit', '2.0');
  fd.append('radius', '4');
  fd.append('min_area', '15');

  const resp = await fetch('/api/analyze', {{ method: 'POST', body: fd }});
  const data = await resp.json();
  if (!resp.ok || data.error) return;

  const grade = data.metrics.status_grade;
  const dotColor = grade.includes('Grade A') ? 'var(--ok)' : (grade.includes('Grade B') ? 'var(--warn)' : 'var(--crit)');
  document.getElementById('exDot').style.background = dotColor;
  document.getElementById('exGrade').textContent = grade.split(' (')[0];
  document.getElementById('exSource').textContent = data.source_name;
  document.getElementById('exNote').textContent = data.metrics.rekomendasi;
  document.getElementById('exDar').textContent = data.metrics.dar_percent.toFixed(2) + '%';
  document.getElementById('exPixels').textContent = data.metrics.defect_pixels + ' px';
  document.getElementById('exTime').textContent = data.elapsed_ms.toFixed(2) + ' ms';

  const flow = document.getElementById('pipelineFlow');
  flow.innerHTML = '';
  data.stages.forEach((st, idx) => {{
    const card = document.createElement('article');
    card.className = 'step-card' + (idx === 4 ? ' final' : '');
    card.innerHTML = `
      <div class="step-head">
        <span class="step-num">${{st.step}}</span>
        <span class="step-tech">${{STEP_TECHS[idx]}}</span>
      </div>
      <h2 class="step-title">${{st.short}}</h2>
      <div class="step-img-box" onclick="openZoom(${{idx}})">
        <img src="${{st.image}}" alt="${{st.title}}">
      </div>
      <p class="step-why">${{STEP_WHYS[idx]}}</p>
    `;
    flow.appendChild(card);
  }});
  window._showcaseData = data.stages;
}}

function openZoom(idx) {{
  const st = (window._showcaseData || [])[idx];
  if (!st) return;
  document.getElementById('modalTitle').textContent = st.title;
  document.getElementById('modalImg').src = st.image;
  document.getElementById('modalDesc').textContent = STEP_WHYS[idx];
  document.getElementById('zoomModal').classList.add('open');
}}

window.addEventListener('DOMContentLoaded', () => loadExample('cell0513'));
</script>
</body>
</html>
"""
    return Response(html, mimetype="text/html")


@app.route("/try", methods=["GET"])
def page_try():
    """Halaman 2: Ruang uji citra (upload PNG/JPG, split inspect, kalibrasi slider)."""
    quick_buttons = "\n".join(
        f'<button type="button" class="quick-btn" data-preset="{key}" '
        f'onclick="loadQuickSample(\'{key}\')">{info["short"]}</button>'
        for key, info in PRESET_SAMPLES.items()
    )
    html = f"""<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16'%3E%3Crect width='16' height='16' rx='3' fill='%23111317'/%3E%3Cpath d='M5 2l3 5-2 3 4 4' stroke='%23d92d20' stroke-width='2' fill='none'/%3E%3C/svg%3E">
<title>Uji Citra - EL Solar Inspector</title>
<style>
  {SHARED_CSS}

  .try-head {{
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    flex-wrap: wrap;
    gap: 14px;
    margin-bottom: 16px;
  }}
  .try-head h1 {{
    font-family: var(--font-display);
    font-size: clamp(1.4rem, 2.2vw, 1.85rem);
    margin: 0 0 4px;
    letter-spacing: -0.02em;
  }}
  .try-head p {{
    margin: 0;
    color: var(--ink-soft);
    font-size: 0.9rem;
  }}

  /* Step 1: Dedicated Upload & Input Bar */
  .input-panel {{
    padding: 16px 18px;
    margin-bottom: 16px;
    display: grid;
    grid-template-columns: minmax(0, 1.25fr) minmax(260px, 1fr);
    gap: 16px;
    align-items: center;
  }}
  @media (max-width: 900px) {{
    .input-panel {{ grid-template-columns: 1fr; }}
  }}
  .dropzone {{
    border: 1.5px dashed var(--line-strong);
    border-radius: var(--radius);
    background: var(--surface);
    padding: 14px 16px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 14px;
    cursor: pointer;
    transition: border-color 140ms ease, background-color 140ms ease;
  }}
  .dropzone:hover, .dropzone.dragover {{
    border-color: var(--accent);
    background: var(--accent-dim);
  }}
  .dropzone strong {{
    display: block;
    font-size: 0.92rem;
    margin-bottom: 2px;
  }}
  .dropzone span.sub {{
    font-size: 0.8rem;
    color: var(--ink-soft);
  }}
  .quick-tray-label {{
    font-family: var(--font-mono);
    font-size: 0.72rem;
    text-transform: uppercase;
    color: var(--ink-soft);
    margin-bottom: 7px;
  }}
  .quick-grid {{
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 6px;
  }}
  .quick-btn {{
    padding: 7px 9px;
    border: 1px solid var(--line);
    border-radius: var(--radius);
    background: var(--surface);
    color: var(--ink);
    font-size: 0.79rem;
    font-weight: 600;
    text-align: left;
    cursor: pointer;
    transition: background-color 140ms ease, border-color 140ms ease;
  }}
  .quick-btn:hover {{ border-color: var(--line-strong); background: var(--chassis); }}
  .quick-btn.active {{
    background: var(--ink);
    border-color: var(--ink);
    color: #ffffff;
  }}

  /* Empty Placeholder State before first image */
  .empty-state {{
    padding: 48px 24px;
    text-align: center;
    background: var(--elevated);
    border: 1px solid var(--line);
    border-radius: var(--radius);
  }}
  .empty-state h2 {{
    font-family: var(--font-display);
    font-size: 1.2rem;
    margin: 0 0 6px;
  }}
  .empty-state p {{
    margin: 0 auto 16px;
    max-width: 48ch;
    color: var(--ink-soft);
  }}

  /* Active Analysis Workspace (shown once image is loaded) */
  .workspace {{
    display: none;
    grid-template-columns: minmax(0, 1.38fr) minmax(320px, 0.92fr);
    gap: 16px;
    align-items: start;
  }}
  .workspace.ready {{ display: grid; }}
  @media (max-width: 960px) {{
    .workspace.ready {{ grid-template-columns: 1fr; }}
  }}

  .viewport-head {{
    padding: 11px 16px;
    border-bottom: 1px solid var(--line);
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 10px;
  }}
  .specimen-id {{
    font-family: var(--font-mono);
    font-size: 0.8rem;
    color: var(--ink-soft);
  }}
  .specimen-id strong {{ color: var(--ink); }}

  .view-modes {{
    display: inline-flex;
    background: var(--chassis);
    padding: 2px;
    border-radius: var(--radius);
    border: 1px solid var(--line);
  }}
  .mode-btn {{
    border: none;
    background: transparent;
    color: var(--ink-soft);
    font-size: 0.78rem;
    font-weight: 600;
    padding: 5px 10px;
    border-radius: 3px;
    cursor: pointer;
  }}
  .mode-btn.active {{
    background: var(--elevated);
    color: var(--ink);
  }}

  .optical-stage {{
    background: var(--darkroom);
    padding: 18px;
    display: flex;
    justify-content: center;
  }}
  .compare-frame {{
    position: relative;
    width: min(100%, 420px);
    aspect-ratio: 1 / 1;
    background: #050608;
    border: 1px solid #252a33;
    overflow: hidden;
    user-select: none;
    touch-action: none;
  }}
  .compare-frame img {{
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    object-fit: contain;
    image-rendering: pixelated;
    pointer-events: none;
  }}
  #imgLayerTop {{ clip-path: inset(0 0 0 50%); }}
  .split-divider {{
    position: absolute;
    top: 0;
    bottom: 0;
    left: 50%;
    width: 2px;
    background: var(--accent);
    transform: translateX(-50%);
    pointer-events: none;
  }}
  .split-handle {{
    position: absolute;
    top: 50%;
    left: 50%;
    transform: translate(-50%, -50%);
    width: 28px;
    height: 28px;
    border-radius: 999px;
    background: var(--accent);
    border: 2px solid #ffffff;
    color: #ffffff;
    font-family: var(--font-mono);
    font-size: 11px;
    font-weight: 700;
    display: flex;
    align-items: center;
    justify-content: center;
    cursor: ew-resize;
    pointer-events: auto;
  }}
  .stage-hud {{
    position: absolute;
    left: 10px;
    right: 10px;
    bottom: 10px;
    display: flex;
    justify-content: space-between;
    pointer-events: none;
  }}
  .hud-tag {{
    background: rgba(11, 13, 16, 0.85);
    border: 1px solid #2c333e;
    color: #e5e7eb;
    font-family: var(--font-mono);
    font-size: 0.71rem;
    padding: 3px 8px;
    border-radius: 2px;
  }}
  .hud-tag.accent {{ border-color: var(--accent); color: #ffffff; }}

  .stage-caption {{
    padding: 10px 16px;
    background: var(--surface);
    border-top: 1px solid var(--line);
    border-bottom: 1px solid var(--line);
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 8px;
    font-size: 0.82rem;
  }}
  .stage-caption strong {{ font-family: var(--font-mono); font-size: 0.78rem; }}
  .stage-caption span {{ color: var(--ink-soft); }}

  .filmstrip {{
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
  }}
  @media (max-width: 600px) {{
    .filmstrip {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
  }}
  .film-item {{
    border: none;
    border-right: 1px solid var(--line);
    background: transparent;
    padding: 9px;
    text-align: left;
    cursor: pointer;
    display: flex;
    flex-direction: column;
    gap: 5px;
    position: relative;
  }}
  .film-item:last-child {{ border-right: none; }}
  .film-item:hover {{ background: var(--surface); }}
  .film-item.active {{ background: var(--accent-dim); }}
  .film-item.active::after {{
    content: "";
    position: absolute;
    left: 0;
    right: 0;
    bottom: 0;
    height: 3px;
    background: var(--accent);
  }}
  .film-thumb {{
    width: 100%;
    aspect-ratio: 1 / 1;
    background: var(--darkroom);
    border: 1px solid #22262e;
    border-radius: 2px;
    overflow: hidden;
  }}
  .film-thumb img {{
    width: 100%;
    height: 100%;
    object-fit: cover;
    image-rendering: pixelated;
    display: block;
  }}
  .film-step {{ font-family: var(--font-mono); font-size: 0.68rem; color: var(--ink-soft); }}
  .film-name {{ font-size: 0.77rem; font-weight: 600; color: var(--ink); line-height: 1.2; }}

  /* Right Result + Tuning Column */
  .side-col {{
    display: flex;
    flex-direction: column;
    gap: 14px;
  }}
  .block-sec {{
    padding: 15px 18px;
    border-bottom: 1px solid var(--line);
  }}
  .block-sec:last-child {{ border-bottom: none; }}
  .eyebrow {{
    font-family: var(--font-mono);
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--ink-soft);
    margin-bottom: 10px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
  }}
  .verdict-row {{
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    gap: 12px;
  }}
  .grade-title {{
    font-family: var(--font-display);
    font-size: 1.5rem;
    font-weight: 700;
    line-height: 1.1;
    display: flex;
    align-items: center;
    gap: 8px;
  }}
  .status-dot {{
    width: 10px;
    height: 10px;
    border-radius: 999px;
    background: var(--ok);
  }}
  .verdict-sub {{
    margin-top: 4px;
    font-size: 0.83rem;
    color: var(--ink-soft);
  }}
  .dar-readout {{ text-align: right; flex-shrink: 0; }}
  .dar-num {{
    font-family: var(--font-mono);
    font-size: 1.8rem;
    font-weight: 700;
    line-height: 1;
    font-variant-numeric: tabular-nums;
  }}
  .dar-label {{
    font-family: var(--font-mono);
    font-size: 0.7rem;
    color: var(--ink-soft);
    margin-top: 3px;
  }}

  .ruler-wrap {{ margin-top: 13px; }}
  .ruler-track {{
    height: 8px;
    border-radius: 2px;
    background: linear-gradient(
      to right,
      #16a34a 0%, #16a34a 10%,
      #d97706 10%, #d97706 50%,
      #d92d20 50%, #d92d20 100%
    );
    position: relative;
  }}
  .ruler-needle {{
    position: absolute;
    top: -4px;
    width: 3px;
    height: 16px;
    background: var(--ink);
    border: 1px solid #ffffff;
    transform: translateX(-50%);
    transition: left 200ms ease;
  }}
  .ruler-ticks {{
    position: relative;
    height: 18px;
    font-family: var(--font-mono);
    font-size: 0.68rem;
    color: var(--ink-soft);
    margin-top: 5px;
  }}
  .ruler-ticks span {{ position: absolute; top: 0; white-space: nowrap; }}
  .tick-0 {{ left: 0; }}
  .tick-ab {{ left: 10%; padding-left: 4px; }}
  .tick-bc {{ left: 50%; transform: translateX(-50%); }}
  .tick-max {{ right: 0; }}

  .tele-grid {{
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    border-top: 1px solid var(--line);
  }}
  .tele-cell {{ padding: 10px 14px; border-right: 1px solid var(--line); }}
  .tele-cell:last-child {{ border-right: none; }}
  .tele-k {{ font-family: var(--font-mono); font-size: 0.68rem; color: var(--ink-soft); text-transform: uppercase; }}
  .tele-v {{ font-family: var(--font-mono); font-size: 0.98rem; font-weight: 700; margin-top: 2px; }}

  .slider-row {{ margin-bottom: 12px; }}
  .slider-row:last-child {{ margin-bottom: 0; }}
  .slider-meta {{
    display: flex;
    justify-content: space-between;
    font-size: 0.82rem;
    margin-bottom: 4px;
  }}
  .slider-meta label {{ font-weight: 600; }}
  .slider-meta .val {{ font-family: var(--font-mono); font-weight: 700; }}
  input[type="range"] {{
    -webkit-appearance: none;
    appearance: none;
    width: 100%;
    height: 4px;
    background: var(--line);
    border-radius: 2px;
    cursor: pointer;
  }}
  input[type="range"]::-webkit-slider-thumb {{
    -webkit-appearance: none;
    appearance: none;
    width: 15px;
    height: 15px;
    border-radius: 999px;
    background: var(--ink);
    border: 2px solid #ffffff;
    box-shadow: 0 0 0 1px var(--ink);
  }}
  .link-reset {{
    border: none;
    background: none;
    padding: 0;
    color: var(--accent);
    font-family: var(--font-mono);
    font-size: 0.72rem;
    font-weight: 700;
    cursor: pointer;
    text-transform: uppercase;
    white-space: nowrap;
    flex-shrink: 0;
  }}
  .link-reset:hover {{ text-decoration: underline; }}

  .error-banner {{
    display: none;
    padding: 9px 14px;
    margin-bottom: 12px;
    background: var(--accent-dim);
    border: 1px solid var(--accent);
    border-radius: var(--radius);
    color: var(--crit);
    font-size: 0.83rem;
    font-weight: 600;
  }}
</style>
</head>
<body>

{_render_topbar("try")}

<main class="container">
  <div class="try-head">
    <div>
      <h1>Uji Citra EL Sendiri</h1>
      <p>Unggah citra EL sel surya monokristalin (PNG/JPG), bandingkan citra asli dengan hasil deteksi, dan atur parameter bila perlu.</p>
    </div>
    <a href="/" class="btn">&larr; Kembali ke Contoh Penerapan</a>
  </div>

  <div id="errorBanner" class="error-banner" role="alert"></div>

  <!-- Langkah 1: Sumber Input Terpisah & Jelas -->
  <section class="card input-panel" aria-label="Pilih atau unggah citra">
    <div class="dropzone" id="dropzone" onclick="document.getElementById('fileInput').click()">
      <div>
        <strong>Tarik citra ke sini atau klik untuk memilih berkas</strong>
        <span class="sub">PNG, JPG, JPEG, atau BMP (citra EL monokristalin)</span>
      </div>
      <input type="file" id="fileInput" accept=".png,.jpg,.jpeg,.bmp" hidden>
      <span class="btn btn-primary" style="pointer-events:none; height:32px; flex-shrink:0;">Pilih berkas</span>
    </div>

    <div>
      <div class="quick-tray-label">Atau Uji Cepat Pakai Sampel Bawaan</div>
      <div class="quick-grid" id="quickGrid">
        {quick_buttons}
      </div>
    </div>
  </section>

  <!-- Empty state before an image is chosen -->
  <section id="emptyState" class="empty-state">
    <h2>Belum ada citra yang dipilih</h2>
    <p>Unggah citra EL dari komputer Anda di kotak kiri, atau pilih sampel uji cepat di kanan untuk langsung melihat hasilnya.</p>
    <button type="button" class="btn btn-primary" onclick="loadQuickSample('cell0513')">Uji Cepat dengan cell0513.png</button>
  </section>

  <!-- Area Hasil Analisis (muncul otomatis setelah user upload / pilih uji cepat) -->
  <section id="workspace" class="workspace" aria-label="Hasil pemeriksaan citra">
    <div class="card">
      <div class="viewport-head">
        <div class="specimen-id">Citra diuji: <strong id="specimenName">-</strong></div>
        <div class="view-modes" role="tablist">
          <button type="button" id="modeSplitBtn" class="mode-btn active" onclick="setViewMode('split')">Bandingkan Split</button>
          <button type="button" id="modeStageBtn" class="mode-btn" onclick="setViewMode('stage')">Lihat Per Tahap</button>
        </div>
      </div>

      <div class="optical-stage">
        <div class="compare-frame" id="compareFrame">
          <img id="imgLayerBase" src="" alt="Citra asli">
          <img id="imgLayerTop" src="" alt="Overlay Deteksi Retak">
          <div id="splitDivider" class="split-divider">
            <div id="splitHandle" class="split-handle" title="Geser ke kiri atau kanan">&#8596;</div>
          </div>
          <div class="stage-hud">
            <span id="hudLeft" class="hud-tag">01 ASLI</span>
            <span id="hudRight" class="hud-tag accent">05 DETEKSI</span>
          </div>
        </div>
      </div>

      <div class="stage-caption">
        <strong id="activeStageTitle">Mode bandingkan: citra asli (kiri) dan hasil deteksi (kanan)</strong>
        <span id="activeStageDesc">Geser garis merah untuk membandingkan posisi garis retak.</span>
      </div>

      <div class="filmstrip" id="filmstrip" role="listbox" aria-label="Pilih Tahap"></div>
    </div>

    <aside class="side-col">
      <div class="card">
        <div class="block-sec">
          <div class="eyebrow">
            <span>Hasil Keputusan Mutu</span>
            <span id="elapsedTag">0.00 ms CPU</span>
          </div>
          <div class="verdict-row">
            <div>
              <div class="grade-title">
                <span id="statusDot" class="status-dot"></span>
                <span id="gradeText">-</span>
              </div>
              <div id="rekomText" class="verdict-sub">-</div>
            </div>
            <div class="dar-readout">
              <div id="darValue" class="dar-num">0.00%</div>
              <div class="dar-label">DAR% AREA RUSAK</div>
            </div>
          </div>

          <div class="ruler-wrap">
            <div class="ruler-track">
              <div id="rulerNeedle" class="ruler-needle" style="left: 0%;"></div>
            </div>
            <div class="ruler-ticks">
              <span class="tick-0">0%</span>
              <span class="tick-ab">0,5% A|B</span>
              <span class="tick-bc">2,5% B|C</span>
              <span class="tick-max">&ge; 5%</span>
            </div>
          </div>
        </div>

        <div class="tele-grid">
          <div class="tele-cell"><div class="tele-k">Piksel Retak</div><div id="telePixels" class="tele-v">0 px</div></div>
          <div class="tele-cell"><div class="tele-k">Segmen retak</div><div id="teleSegments" class="tele-v">0</div></div>
          <div class="tele-cell"><div class="tele-k">Area Aktif</div><div id="teleActive" class="tele-v">0 px</div></div>
        </div>
      </div>

      <div class="card">
        <div class="block-sec">
          <div class="eyebrow">
            <span>Kalibrasi Parameter</span>
            <button type="button" class="link-reset" onclick="resetDefaults()">Reset Default</button>
          </div>
          <div class="slider-row">
            <div class="slider-meta"><label for="clipRange">Kontras CLAHE</label><span id="clipVal" class="val">2.0</span></div>
            <input type="range" id="clipRange" min="1.0" max="5.0" step="0.5" value="2.0" oninput="onSliderChange()">
          </div>
          <div class="slider-row">
            <div class="slider-meta"><label for="radiusRange">Radius Black Top-Hat</label><span id="radiusVal" class="val">4 px</span></div>
            <input type="range" id="radiusRange" min="2" max="8" step="1" value="4" oninput="onSliderChange()">
          </div>
          <div class="slider-row">
            <div class="slider-meta"><label for="areaRange">Luas Minimum Objek CCL</label><span id="areaVal" class="val">15 px</span></div>
            <input type="range" id="areaRange" min="5" max="50" step="5" value="15" oninput="onSliderChange()">
          </div>
        </div>
        <div class="block-sec" style="display:flex; justify-content:space-between; align-items:center; gap:10px;">
          <span style="font-size:0.82rem; color:var(--ink-soft);">Simpan gambar overlay merah</span>
          <a id="downloadLink" class="btn btn-primary" download="hasil_deteksi_retak.png" href="#">Unduh Hasil PNG</a>
        </div>
      </div>
    </aside>
  </section>
</main>

<script>
let activePreset = null;
let activeFile = null;
let sliderTimer = null;
let latestStages = [];
let selectedStageIdx = 4;
let viewMode = 'split';
let splitPos = 50;
let isDragging = false;

const fileInput = document.getElementById('fileInput');
const dropzone = document.getElementById('dropzone');
const compareFrame = document.getElementById('compareFrame');
const splitHandle = document.getElementById('splitHandle');

fileInput.addEventListener('change', (e) => {{
  const file = e.target.files[0];
  if (file) useUploadedFile(file);
}});

['dragenter', 'dragover'].forEach((evt) => {{
  dropzone.addEventListener(evt, (e) => {{ e.preventDefault(); dropzone.classList.add('dragover'); }});
}});
['dragleave', 'drop'].forEach((evt) => {{
  dropzone.addEventListener(evt, (e) => {{ e.preventDefault(); dropzone.classList.remove('dragover'); }});
}});
dropzone.addEventListener('drop', (e) => {{
  const file = e.dataTransfer.files[0];
  if (file) useUploadedFile(file);
}});

function useUploadedFile(file) {{
  activeFile = file;
  activePreset = null;
  document.querySelectorAll('#quickGrid .quick-btn').forEach((b) => b.classList.remove('active'));
  analyzeCurrent();
}}

function loadQuickSample(key) {{
  activePreset = key;
  activeFile = null;
  fileInput.value = '';
  document.querySelectorAll('#quickGrid .quick-btn').forEach((b) => {{
    b.classList.toggle('active', b.dataset.preset === key);
  }});
  analyzeCurrent();
}}

function onSliderChange() {{
  document.getElementById('clipVal').textContent = parseFloat(document.getElementById('clipRange').value).toFixed(1);
  document.getElementById('radiusVal').textContent = document.getElementById('radiusRange').value + ' px';
  document.getElementById('areaVal').textContent = document.getElementById('areaRange').value + ' px';
  if (!activeFile && !activePreset) return;
  clearTimeout(sliderTimer);
  sliderTimer = setTimeout(analyzeCurrent, 80);
}}

function resetDefaults() {{
  document.getElementById('clipRange').value = '2.0';
  document.getElementById('radiusRange').value = '4';
  document.getElementById('areaRange').value = '15';
  onSliderChange();
}}

function setViewMode(mode) {{
  viewMode = mode;
  document.getElementById('modeSplitBtn').classList.toggle('active', mode === 'split');
  document.getElementById('modeStageBtn').classList.toggle('active', mode === 'stage');
  renderFilmstrip();
  renderViewport();
}}

function selectStage(idx) {{
  selectedStageIdx = idx;
  setViewMode('stage');
}}

function updateSplit(clientX) {{
  const rect = compareFrame.getBoundingClientRect();
  const pct = Math.max(5, Math.min(95, ((clientX - rect.left) / rect.width) * 100));
  splitPos = pct;
  document.getElementById('imgLayerTop').style.clipPath = `inset(0 0 0 ${{pct}}%)`;
  document.getElementById('splitDivider').style.left = `${{pct}}%`;
}}

splitHandle.addEventListener('pointerdown', (e) => {{ isDragging = true; splitHandle.setPointerCapture(e.pointerId); }});
compareFrame.addEventListener('pointerdown', (e) => {{
  if (viewMode !== 'split') return;
  isDragging = true;
  updateSplit(e.clientX);
}});
window.addEventListener('pointermove', (e) => {{ if (isDragging && viewMode === 'split') updateSplit(e.clientX); }});
window.addEventListener('pointerup', () => {{ isDragging = false; }});

function renderViewport() {{
  if (!latestStages.length) return;
  const baseImg = document.getElementById('imgLayerBase');
  const topImg = document.getElementById('imgLayerTop');
  const divider = document.getElementById('splitDivider');
  const hudLeft = document.getElementById('hudLeft');
  const hudRight = document.getElementById('hudRight');

  const chosen = latestStages[selectedStageIdx] || latestStages[4];
  if (viewMode === 'split') {{
    baseImg.src = latestStages[0].image;
    topImg.src = latestStages[4].image;
    topImg.style.display = 'block';
    topImg.style.clipPath = `inset(0 0 0 ${{splitPos}}%)`;
    divider.style.display = 'block';
    divider.style.left = `${{splitPos}}%`;
    hudLeft.style.display = 'inline-block';
    hudLeft.textContent = '01 ASLI';
    hudRight.textContent = '05 DETEKSI';
    document.getElementById('activeStageTitle').textContent = 'Mode bandingkan: citra asli (kiri) dan hasil deteksi (kanan)';
    document.getElementById('activeStageDesc').textContent = 'Geser garis merah untuk membandingkan posisi garis retak.';
  }} else {{
    baseImg.src = chosen.image;
    topImg.style.display = 'none';
    divider.style.display = 'none';
    hudLeft.style.display = 'none';
    hudRight.textContent = chosen.badge;
    document.getElementById('activeStageTitle').textContent = chosen.title;
    document.getElementById('activeStageDesc').textContent = chosen.desc;
  }}
}}

function renderFilmstrip() {{
  const strip = document.getElementById('filmstrip');
  strip.innerHTML = '';
  latestStages.forEach((st, idx) => {{
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'film-item' + (idx === selectedStageIdx && viewMode === 'stage' ? ' active' : '');
    btn.onclick = () => selectStage(idx);
    btn.innerHTML = `
      <div class="film-thumb"><img src="${{st.image}}" alt="${{st.short}}"></div>
      <span class="film-step">${{st.step}}</span>
      <span class="film-name">${{st.short}}</span>
    `;
    strip.appendChild(btn);
  }});
}}

async function analyzeCurrent() {{
  const errBanner = document.getElementById('errorBanner');
  errBanner.style.display = 'none';

  const fd = new FormData();
  fd.append('clip_limit', document.getElementById('clipRange').value);
  fd.append('radius', document.getElementById('radiusRange').value);
  fd.append('min_area', document.getElementById('areaRange').value);
  if (activeFile) {{
    fd.append('image', activeFile);
  }} else {{
    fd.append('preset', activePreset);
  }}

  try {{
    const resp = await fetch('/api/analyze', {{ method: 'POST', body: fd }});
    const data = await resp.json();
    if (!resp.ok || data.error) {{
      errBanner.textContent = data.error || 'Gagal memproses gambar. Pastikan file PNG/JPG valid.';
      errBanner.style.display = 'block';
      return;
    }}

    document.getElementById('emptyState').style.display = 'none';
    document.getElementById('workspace').classList.add('ready');

    latestStages = data.stages;
    document.getElementById('specimenName').textContent = data.source_name;
    document.getElementById('elapsedTag').textContent = data.elapsed_ms.toFixed(2) + ' ms CPU';

    const grade = data.metrics.status_grade;
    const dotColor = grade.includes('Grade A') ? 'var(--ok)' : (grade.includes('Grade B') ? 'var(--warn)' : 'var(--crit)');
    document.getElementById('statusDot').style.background = dotColor;
    document.getElementById('gradeText').textContent = grade.split(' (')[0];
    document.getElementById('rekomText').textContent = data.metrics.rekomendasi;

    const dar = data.metrics.dar_percent;
    document.getElementById('darValue').textContent = dar.toFixed(2) + '%';
    document.getElementById('darValue').style.color = dotColor;

    const needlePct = Math.max(0, Math.min(100, (dar / 5.0) * 100));
    document.getElementById('rulerNeedle').style.left = needlePct + '%';

    document.getElementById('telePixels').textContent = data.metrics.defect_pixels + ' px';
    document.getElementById('teleSegments').textContent = data.defect_count;
    document.getElementById('teleActive').textContent = data.metrics.active_pixels + ' px';
    document.getElementById('downloadLink').href = latestStages[4].image;

    renderFilmstrip();
    renderViewport();
  }} catch (err) {{
    errBanner.textContent = 'Koneksi ke server Flask terputus. Pastikan python app.py masih berjalan.';
    errBanner.style.display = 'block';
  }}
}}
</script>
</body>
</html>
"""
    return Response(html, mimetype="text/html")


@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    clip_limit = _clamp_float(request.form.get("clip_limit"), 1.0, 5.0, 2.0)
    radius = _clamp_int(request.form.get("radius"), 2, 8, 4)
    min_area = _clamp_int(request.form.get("min_area"), 5, 50, 15)

    upload = request.files.get("image")
    if upload and upload.filename:
        raw_bytes = np.frombuffer(upload.read(), dtype=np.uint8)
        img_input = cv2.imdecode(raw_bytes, cv2.IMREAD_UNCHANGED) if raw_bytes.size else None
        if img_input is None:
            return jsonify({"error": "File gambar kosong atau tidak dapat dibaca. Gunakan PNG/JPG/BMP."}), 400
        source_name = upload.filename
    else:
        preset_key = request.form.get("preset", "cell0513")
        try:
            img_input, source_name = _load_preset_image(preset_key)
        except FileNotFoundError as e:
            return jsonify({"error": str(e)}), 500

    pipeline = ClassicalSolarDefectPipeline(
        clip_limit=clip_limit,
        crack_disk_radius=radius,
        min_area=min_area,
    )
    t0 = time.perf_counter()
    res = pipeline.execute_pipeline(img_input)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # Visualisasi tahap 3 (OpenCV BGR): highlight area busbar yang ditutup warna biru gelap
    vis_s2 = cv2.cvtColor(cv2.convertScaleAbs(res["crack_resp"], alpha=3), cv2.COLOR_GRAY2BGR)
    vis_s2[res["mask_busbar"] > 0] = [120, 70, 45]

    stages = [
        {
            "step": "TAHAP 01",
            "short": "Citra EL Asli",
            "badge": "01 CITRA ASLI",
            "title": "Tahap 01: Citra EL Asli (Grayscale)",
            "desc": "Citra keabuan satu kanal; sisi terpanjang diseragamkan ke 300 piksel (skala ELPV).",
            "image": _encode_png_b64(res["img_gray"]),
        },
        {
            "step": "TAHAP 02",
            "short": "Median + CLAHE",
            "badge": "02 PRA-PROSES",
            "title": "Tahap 02: Median 3x3 + Pemerataan Kontras CLAHE",
            "desc": "Median 3×3 menghapus derau impuls; CLAHE meratakan kontras lokal.",
            "image": _encode_png_b64(res["img_clahe"]),
        },
        {
            "step": "TAHAP 03",
            "short": "Busbar + Top-Hat",
            "badge": "03 TOP-HAT",
            "title": "Tahap 03: Masker Busbar dan Black Top-Hat",
            "desc": "Busbar dan tepi sel dimasker (biru); Black Top-Hat mengangkat garis gelap tipis.",
            "image": _encode_png_b64(vis_s2),
        },
        {
            "step": "TAHAP 04",
            "short": "Biner Otsu",
            "badge": "04 BINER OTSU",
            "title": "Tahap 04: Binarisasi Otomatis Otsu (Sebelum CCL)",
            "desc": "Ambang T = max(T Otsu, 15) memisahkan piksel kandidat retak (putih) dari latar.",
            "image": _encode_png_b64(res["raw_binary"]),
        },
        {
            "step": "TAHAP 05",
            "short": "Overlay Akhir",
            "badge": "05 OVERLAY MERAH",
            "title": "Tahap 05: Closing, Penyaringan CCL, dan Overlay Retak",
            "desc": "Closing 3×3 lalu CCL membuang objek kecil atau bulat; retak yang lolos ditandai merah.",
            "image": _encode_png_b64(res["overlay"]),
        },
    ]

    return jsonify(
        {
            "source_name": source_name,
            "elapsed_ms": round(elapsed_ms, 2),
            "defect_count": len(res["defects"]),
            "metrics": res["metrics"],
            "stages": stages,
        }
    )


@app.errorhandler(413)
def too_large(_err):
    return jsonify({"error": "Ukuran file melebihi batas 10 MB."}), 413


@app.errorhandler(500)
def server_error(_err):
    return jsonify({"error": "Terjadi kesalahan saat memproses gambar."}), 500


if __name__ == "__main__":
    port = 5050  # 5000 is taken by AirPlay Receiver on macOS
    url = f"http://127.0.0.1:{port}"
    print(f"Menjalankan aplikasi web Kelompok 9 PCD di {url} ...")
    threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    app.run(host="127.0.0.1", port=port, debug=False)
