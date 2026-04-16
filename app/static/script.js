/**
 * app/static/script.js
 * ─────────────────────
 * Client-side logic for the AI Image Caption Generator demo.
 * Handles: drag & drop, file selection, API call, result display, copy.
 */

'use strict';

// ─── DOM References ──────────────────────────────────────────────────────────
const uploadZone      = document.getElementById('upload-zone');
const fileInput       = document.getElementById('file-input');
const uploadLink      = document.getElementById('upload-link');
const previewWrap     = document.getElementById('preview-wrap');
const previewImg      = document.getElementById('preview-img');
const removeBtn       = document.getElementById('remove-btn');
const strategySelect  = document.getElementById('strategy-select');
const beamWidthGroup  = document.getElementById('beam-width-group');
const beamWidthSelect = document.getElementById('beam-width-select');
const generateBtn     = document.getElementById('generate-btn');
const resultWrap      = document.getElementById('result-wrap');
const resultCaption   = document.getElementById('result-caption');
const resultMeta      = document.getElementById('result-meta');
const errorWrap       = document.getElementById('error-wrap');
const errorMsg        = document.getElementById('error-msg');
const loadingOverlay  = document.getElementById('loading-overlay');
const loadingText     = document.getElementById('loading-text');
const copyBtn         = document.getElementById('copy-btn');
const copyText        = document.getElementById('copy-text');

let selectedFile = null;

// ─── Helpers ─────────────────────────────────────────────────────────────────

function show(el) { el.classList.remove('hidden'); }
function hide(el) { el.classList.add('hidden'); }

function setLoading(on, msg = 'Analyzing image...') {
  if (on) {
    show(loadingOverlay);
    loadingText.textContent = msg;
    generateBtn.classList.add('loading');
    generateBtn.disabled = true;
  } else {
    hide(loadingOverlay);
    generateBtn.classList.remove('loading');
    generateBtn.disabled = selectedFile === null;
  }
}

function showError(msg) {
  hide(resultWrap);
  show(errorWrap);
  errorMsg.textContent = msg;
}

function showResult(caption, strategy, beamWidth, demoMode) {
  hide(errorWrap);
  show(resultWrap);
  // Animate text in character by character
  resultCaption.textContent = '';
  typeText(resultCaption, `"${caption}"`, 28);
  const strategyText =
    strategy === 'beam'
      ? `Strategy: Beam Search  ·  Beam Width: ${beamWidth}`
      : 'Strategy: Greedy Search';
  const demoTag = demoMode
    ? '  ·  <span class="demo-badge">🔬 Demo Mode — train model for real results</span>'
    : '';
  resultMeta.innerHTML = strategyText + demoTag;
}

function typeText(el, text, delay = 30) {
  let i = 0;
  const interval = setInterval(() => {
    el.textContent += text[i];
    i++;
    if (i >= text.length) clearInterval(interval);
  }, delay);
}

// ─── File Selection ───────────────────────────────────────────────────────────

function handleFile(file) {
  if (!file || !file.type.startsWith('image/')) {
    showError('Please select a valid image file (PNG, JPG, JPEG).');
    return;
  }
  if (file.size > 10 * 1024 * 1024) {
    showError('Image is too large. Please use an image under 10 MB.');
    return;
  }

  selectedFile = file;

  const reader = new FileReader();
  reader.onload = (e) => {
    previewImg.src = e.target.result;
    hide(uploadZone);
    show(previewWrap);
    generateBtn.disabled = false;
    hide(resultWrap);
    hide(errorWrap);
  };
  reader.readAsDataURL(file);
}

// Click on upload zone
uploadZone.addEventListener('click', () => fileInput.click());
uploadZone.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' || e.key === ' ') fileInput.click();
});
uploadLink.addEventListener('click', (e) => {
  e.stopPropagation();
  fileInput.click();
});

fileInput.addEventListener('change', (e) => {
  if (e.target.files.length) handleFile(e.target.files[0]);
});

// ─── Drag & Drop ─────────────────────────────────────────────────────────────

uploadZone.addEventListener('dragover', (e) => {
  e.preventDefault();
  uploadZone.classList.add('drag-over');
});
uploadZone.addEventListener('dragleave', () => {
  uploadZone.classList.remove('drag-over');
});
uploadZone.addEventListener('drop', (e) => {
  e.preventDefault();
  uploadZone.classList.remove('drag-over');
  const file = e.dataTransfer.files[0];
  handleFile(file);
});

// ─── Remove Image ─────────────────────────────────────────────────────────────

removeBtn.addEventListener('click', () => {
  selectedFile = null;
  previewImg.src = '';
  fileInput.value = '';
  hide(previewWrap);
  show(uploadZone);
  generateBtn.disabled = true;
  hide(resultWrap);
  hide(errorWrap);
});

// ─── Strategy Toggle ─────────────────────────────────────────────────────────

strategySelect.addEventListener('change', () => {
  if (strategySelect.value === 'beam') {
    show(beamWidthGroup);
  } else {
    hide(beamWidthGroup);
  }
});

// ─── Generate Caption ─────────────────────────────────────────────────────────

generateBtn.addEventListener('click', async () => {
  if (!selectedFile) return;

  hide(resultWrap);
  hide(errorWrap);

  const strategy  = strategySelect.value;
  const beamWidth = parseInt(beamWidthSelect.value, 10);

  const loadingMessages = [
    'Analyzing image...',
    'Extracting visual features...',
    'Running CNN encoder...',
    'Generating caption...',
    'Almost there...',
  ];

  let msgIdx = 0;
  setLoading(true, loadingMessages[0]);

  // Cycle loading messages for UX
  const msgInterval = setInterval(() => {
    msgIdx = (msgIdx + 1) % loadingMessages.length;
    loadingText.textContent = loadingMessages[msgIdx];
  }, 1400);

  try {
    const formData = new FormData();
    formData.append('image', selectedFile);
    formData.append('strategy', strategy);
    formData.append('beam_width', beamWidth);

    const resp = await fetch('/caption', {
      method: 'POST',
      body: formData,
    });

    const data = await resp.json();

    if (!resp.ok) {
      throw new Error(data.error || `Server error: ${resp.status}`);
    }

    showResult(data.caption, data.strategy, data.beam_width, data.demo_mode);

  } catch (err) {
    if (err.message.includes('Failed to fetch') || err.message.includes('NetworkError')) {
      showError('Cannot connect to the server. Make sure Flask is running: python app/app.py');
    } else {
      showError(err.message);
    }
  } finally {
    clearInterval(msgInterval);
    setLoading(false);
  }
});

// ─── Copy Caption ─────────────────────────────────────────────────────────────

copyBtn.addEventListener('click', async () => {
  const text = resultCaption.textContent.replace(/^"|"$/g, '');
  try {
    await navigator.clipboard.writeText(text);
    copyBtn.classList.add('copied');
    copyText.textContent = 'Copied!';
    setTimeout(() => {
      copyBtn.classList.remove('copied');
      copyText.textContent = 'Copy';
    }, 2000);
  } catch {
    copyText.textContent = 'Failed';
    setTimeout(() => { copyText.textContent = 'Copy'; }, 2000);
  }
});

// ─── Smooth Nav Active State ──────────────────────────────────────────────────

const navLinks = document.querySelectorAll('.nav-pill');
const sections = ['demo', 'about', 'tech'].map((id) => document.getElementById(id));

const observer = new IntersectionObserver(
  (entries) => {
    entries.forEach((entry) => {
      if (entry.isIntersecting) {
        navLinks.forEach((link) => link.classList.remove('active'));
        const activeLink = document.getElementById(`nav-${entry.target.id}`);
        if (activeLink) activeLink.classList.add('active');
      }
    });
  },
  { rootMargin: '-40% 0px -50% 0px' }
);

sections.forEach((s) => s && observer.observe(s));

// ─── Paste Image Support ──────────────────────────────────────────────────────

document.addEventListener('paste', (e) => {
  const items = (e.clipboardData || e.originalEvent.clipboardData).items;
  for (const item of items) {
    if (item.type.startsWith('image/')) {
      const file = item.getAsFile();
      handleFile(file);
      break;
    }
  }
});

console.log('%c👁️ AI Image Caption Generator', 'color:#8b5cf6;font-size:1.2rem;font-weight:700');
console.log('%cPaste an image with Ctrl+V, drag & drop, or browse to get started!', 'color:#94a3b8');
