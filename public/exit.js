/**
 * AutoGate — Exit Gate Client Logic
 * ===================================
 * Responsibilities:
 *  - Camera stream lifecycle
 *  - Plate localization + OCR via shared PlateOCR module
 *  - POST detected plates to /api/exit on the central server
 *  - Receive itemized receipt (entry time, exit time, duration, fare) from server
 *  - SSE listener for live stats sync and parked vehicle list
 *  - Manual exit fallback — click a parked vehicle from the list to trigger exit
 */

(function () {
  'use strict';

  // Browsers block camera on http://LAN-IP — always use 127.0.0.1 for gate terminals.
  (function redirectLanIpToLocalhost() {
    const { hostname, port, protocol, pathname, search, hash } = window.location;
    const onLocalhost = hostname === 'localhost' || hostname === '127.0.0.1';
    const onLanIp = /^\d+\.\d+\.\d+\.\d+$/.test(hostname) && !onLocalhost;
    if (onLanIp && protocol === 'http:') {
      const p = port || '3000';
      window.location.replace(`http://127.0.0.1:${p}${pathname}${search}${hash}`);
    }
  })();

  // ─── State ─────────────────────────────────────────────────────────────────
  let stream = null;
  let autoScanEnabled = true;
  let scanBusy = false;
  let scanLoopHandle = null;
  let lastCandidate = null;
  let candidateCount = 0;
  const STABLE_HITS_NEEDED = 2;
  const cooldown = new Map();

  // ─── DOM refs ──────────────────────────────────────────────────────────────
  const $ = id => document.getElementById(id);
  const video       = $('video');
  const camOff      = $('camOff');
  const startCamBtn = $('startCam');
  const stopCamBtn  = $('stopCam');
  const pauseBtn    = $('pauseBtn');
  const manualBtn   = $('manualBtn');
  const scene       = $('scene');
  const guideWrap   = $('guideWrap');
  const detectBox   = $('detectBox');
  const detectTag   = $('detectTag');
  const arm         = $('arm');
  const lampRed     = $('lampRed');
  const scanDot     = $('scanDot');
  const scanStatusText = $('scanStatusText');
  const ledStatus   = $('ledStatus');
  const ledPlate    = $('ledPlate');
  const ledMeta     = $('ledMeta');
  const confBarFill = $('confBarFill');
  const confirmRow  = $('confirmRow');
  const plateInput  = $('plateInput');
  const confirmBtn  = $('confirmBtn');
  const ticketBox   = $('ticketBox');
  const toastStack  = $('toastStack');
  const statParked  = $('statParked');
  const statEntries = $('statEntries');
  const statExits   = $('statExits');
  const statRevenue = $('statRevenue');
  const serverBadge = $('serverBadge');
  const parkedList  = $('parkedList');
  const vipOverlay  = $('vipOverlay');
  const vipName     = $('vipName');
  const vipRole     = $('vipRole');

  // ─── Clock ─────────────────────────────────────────────────────────────────
  function tickClock() { $('clock').textContent = new Date().toLocaleTimeString(); }
  setInterval(tickClock, 1000); tickClock();

  // ─── Toasts ────────────────────────────────────────────────────────────────
  function showToast(type, title, body) {
    const el = document.createElement('div');
    el.className = 'toast ' + type;
    el.innerHTML = `<div class="t-title">${title}</div><div class="t-body">${body}</div>`;
    toastStack.appendChild(el);
    setTimeout(() => { el.classList.add('leaving'); setTimeout(() => el.remove(), 280); }, 3500);
  }

  // ─── Stats ─────────────────────────────────────────────────────────────────
  function bump(el) { el.parentElement.classList.remove('bump'); void el.parentElement.offsetWidth; el.parentElement.classList.add('bump'); }

  function applyStats(stats) {
    if (!stats) return;
    if (statParked.textContent != stats.parked) bump(statParked);
    if (statEntries.textContent != stats.entries) bump(statEntries);
    if (statExits.textContent != stats.exits) bump(statExits);
    statParked.textContent = stats.parked;
    statEntries.textContent = stats.entries;
    statExits.textContent = stats.exits;
    statRevenue.textContent = '₹' + (stats.revenue || 0);
    renderParkedList(stats.parkedList || []);
  }

  function renderParkedList(list) {
    if (!list || list.length === 0) {
      parkedList.innerHTML = '<div class="empty-parked">No vehicles awaiting exit.</div>';
      return;
    }
    parkedList.innerHTML = list.map(v => {
      const entryTime = v.entryTime ? new Date(v.entryTime) : null;
      const t = entryTime ? entryTime.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }) : '—';
      const mins = entryTime ? Math.max(1, Math.round((Date.now() - entryTime) / 60000)) : 0;
      const dur = mins < 60 ? mins + 'm' : Math.floor(mins / 60) + 'h ' + (mins % 60) + 'm';
      return `<div class="parked-item" data-plate="${v.plate}" title="Click to manually log exit for ${v.plate}">
        <span class="plate-txt">${v.plate}</span>
        <span class="time-txt">IN ${t} · ${dur} ago</span>
      </div>`;
    }).join('');
    // Click-to-exit from list
    parkedList.querySelectorAll('.parked-item').forEach(item => {
      item.onclick = () => {
        const plate = item.dataset.plate;
        if (plate) { cooldown.set(plate, Date.now() + 15000); logExit(plate); }
      };
    });
  }

  // ─── SSE connection ────────────────────────────────────────────────────────
  function connectSSE() {
    const evtSource = new EventSource('/api/events');
    evtSource.onopen = () => {
      serverBadge.textContent = '✓ SERVER: ONLINE';
      serverBadge.className = 'server-badge connected';
    };
    evtSource.addEventListener('stats', e => { try { applyStats(JSON.parse(e.data)); } catch (_) {} });
    evtSource.addEventListener('entry', e => { try { const d = JSON.parse(e.data); applyStats(d.stats); } catch (_) {} });
    evtSource.addEventListener('exit', e => { try { const d = JSON.parse(e.data); applyStats(d.stats); } catch (_) {} });
    evtSource.onerror = () => {
      serverBadge.textContent = '✗ SERVER: OFFLINE';
      serverBadge.className = 'server-badge disconnected';
      setTimeout(connectSSE, 3000);
      evtSource.close();
    };
  }
  connectSSE();

  // ─── Camera ────────────────────────────────────────────────────────────────
  async function startCamera() {
    try {
      if (!navigator.mediaDevices?.getUserMedia) {
        throw new Error('Camera unavailable — open this page at http://127.0.0.1:3000/exit (not a LAN IP).');
      }
      try { stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment' } }); }
      catch (_) { stream = await navigator.mediaDevices.getUserMedia({ video: true }); }
      video.srcObject = stream;
      camOff.style.display = 'none';
      pauseBtn.disabled = false;
      manualBtn.disabled = false;
      stopCamBtn.disabled = false;
      autoScanEnabled = true;
      updateScanStatus();
      setTimeout(startScanLoop, 600);
    } catch (err) {
      showToast('error', 'Camera error', err.message);
      alert('Camera error: ' + err.message + '\n\nUse http://127.0.0.1:3000/exit — Chrome blocks camera on http://LAN-IP.');
    }
  }

  function stopCamera() {
    stopScanLoop();
    if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; }
    video.srcObject = null;
    camOff.style.display = 'flex';
    pauseBtn.disabled = true;
    manualBtn.disabled = true;
    stopCamBtn.disabled = true;
    hideManualEntry(); resetLed(); updateScanStatus();
  }

  startCamBtn.onclick = startCamera;
  stopCamBtn.onclick = stopCamera;

  pauseBtn.onclick = () => {
    autoScanEnabled = !autoScanEnabled;
    pauseBtn.textContent = autoScanEnabled ? '⏸ Pause Auto-Scan' : '▶ Resume Auto-Scan';
    pauseBtn.classList.toggle('active', !autoScanEnabled);
    updateScanStatus();
    if (!autoScanEnabled) ledStatus.textContent = 'AUTO-SCAN PAUSED';
    else { lastCandidate = null; candidateCount = 0; }
  };

  function updateScanStatus() {
    if (!stream) { scanDot.className = 'dot'; scanStatusText.textContent = 'Camera off'; return; }
    if (!autoScanEnabled) { scanDot.className = 'dot paused'; scanStatusText.textContent = 'Auto-scan paused'; return; }
    scanDot.className = 'dot live'; scanStatusText.textContent = 'Auto-scanning for plates…';
  }

  // ─── Manual override ───────────────────────────────────────────────────────
  function showManualEntry() { confirmRow.classList.add('show'); plateInput.value = ''; plateInput.focus(); }
  function hideManualEntry() { confirmRow.classList.remove('show'); }
  manualBtn.onclick = () => { if (confirmRow.classList.contains('show')) hideManualEntry(); else showManualEntry(); };

  // ─── Boom barrier ──────────────────────────────────────────────────────────
  function openBarrier() { arm.classList.add('open'); lampRed.classList.remove('on-red'); lampRed.classList.add('on-green'); }
  function closeBarrier() { arm.classList.remove('open'); lampRed.classList.remove('on-green'); lampRed.classList.add('on-red'); }
  function idleBarrier() { arm.classList.remove('open'); lampRed.classList.remove('on-green', 'on-red'); }
  idleBarrier();

  function resetLed() {
    ledStatus.textContent = stream ? (autoScanEnabled ? 'SCANNING…' : 'AUTO-SCAN PAUSED') : 'STANDING BY';
    ledPlate.textContent = '— — — — —';
    ledMeta.innerHTML = '&nbsp;';
    confBarFill.style.width = '0%';
    detectBox.classList.remove('show', 'locked');
    guideWrap.classList.remove('locked');
  }

  // ─── Detection box overlay ─────────────────────────────────────────────────
  function showDetectBoxForRect(canvas, rect, state) {
    const sceneRect = scene.getBoundingClientRect();
    const cw = canvas.width, ch = canvas.height;
    const stageAR = sceneRect.width / sceneRect.height;
    const imgAR = cw / ch;
    let drawW, drawH, offsetX = 0, offsetY = 0;
    if (imgAR > stageAR) { drawH = sceneRect.height; drawW = drawH * imgAR; offsetX = (drawW - sceneRect.width) / 2; }
    else { drawW = sceneRect.width; drawH = drawW / imgAR; offsetY = (drawH - sceneRect.height) / 2; }
    const scale = drawW / cw;
    detectBox.style.left  = (rect.x * scale - offsetX) + 'px';
    detectBox.style.top   = (rect.y * scale - offsetY) + 'px';
    detectBox.style.width  = (rect.w * scale) + 'px';
    detectBox.style.height = (rect.h * scale) + 'px';
    detectBox.classList.add('show');
    detectBox.classList.toggle('fallback', state === 'fallback');
    detectTag.textContent = state === 'fallback' ? 'SEARCHING…' : state === 'locked' ? 'PLATE LOCKED' : 'PLATE DETECTED';
  }

  // ─── VIP QR / RFID Bypass ──────────────────────────────────────────────────
  const vipCooldown = new Map();

  let rfidBuffer = '';
  let rfidLastKeyTime = 0;

  document.addEventListener('keydown', async (e) => {
    const now = Date.now();
    // Allow up to 5 seconds to type the 10 digits manually for testing
    if (now - rfidLastKeyTime > 5000) {
      rfidBuffer = ''; 
    }
    rfidLastKeyTime = now;

    if (e.key === 'Enter') {
      if (rfidBuffer.length >= 8 && rfidBuffer.length <= 15) {
        const uid = rfidBuffer;
        rfidBuffer = '';
        if (document.activeElement && document.activeElement.tagName === 'INPUT') {
          document.activeElement.value = ''; // clear if it typed into an input
          document.activeElement.blur();
        }
        
        if (vipCooldown.has(uid) && Date.now() < vipCooldown.get(uid)) return;
        vipCooldown.set(uid, Date.now() + 5000);

        try {
          const res = await fetch(`/api/rfid/${uid}`);
          const data = await res.json();
          if (data.success && data.vip) {
            showVipAccess(data.vip);
          } else {
            showToast('error', 'Access Denied', 'Unrecognized Card');
          }
        } catch (err) {
          showToast('error', 'RFID Error', err.message);
        }
      }
      rfidBuffer = '';
    } else if (/^[a-zA-Z0-9]$/.test(e.key)) {
      rfidBuffer += e.key;
    }
  });
  function showVipAccess(vip) {
    vipName.textContent = vip.name || vip.id || 'VIP';
    vipRole.textContent = vip.role || 'AUTHORISED';
    vipOverlay.classList.add('visible');
    openBarrier();
    ledStatus.textContent = '✅ VIP EXIT — BARRIER OPEN';
    ledPlate.textContent = vip.name || vip.id;
    ledMeta.textContent = `Role: ${vip.role || 'VIP'} · No fare charged`;
    showToast('success', 'VIP Exit Granted', `${vip.name || vip.id} (${vip.role || 'VIP'})`);
    setTimeout(() => {
      vipOverlay.classList.remove('visible');
      closeBarrier();
      resetLed();
    }, 2000);
  }



  // ─── Scan loop ─────────────────────────────────────────────────────────────
  function startScanLoop() { if (!scanLoopHandle) scanTick(); }
  function stopScanLoop() { if (scanLoopHandle) { clearTimeout(scanLoopHandle); scanLoopHandle = null; } }

  async function scanTick() {
    if (!stream) { scanLoopHandle = null; return; }
    if (!autoScanEnabled || scanBusy || confirmRow.classList.contains('show')) {
      scanLoopHandle = setTimeout(scanTick, 500); return;
    }
    scanBusy = true;
    try { await runOneScan(); } catch (_) {}
    scanBusy = false;
    scanLoopHandle = setTimeout(scanTick, 450);
  }

  async function runOneScan() {
    if (video.readyState < 2) return;
    const canvas = document.createElement('canvas');
    canvas.width = video.videoWidth || 640;
    canvas.height = video.videoHeight || 480;
    if (canvas.width < 2 || canvas.height < 2) return;
    canvas.getContext('2d').drawImage(video, 0, 0, canvas.width, canvas.height);

    const b64 = canvas.toDataURL('image/jpeg', 0.8);
    let plate = '';
    let conf = 0;
    let corrected = false;
    let usedFallback = true;
    let detectedBoxes = [];
    
    try {
      const res = await fetch('/api/ocr', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ image_base64: b64 })
      });
      const data = await res.json();
      if (data.success) {
        plate = data.plate;
        conf = data.confidence;
        detectedBoxes = data.boxes || [];
      }
    } catch(e) {}
    
    confBarFill.style.width = Math.min(100, conf) + '%';
    
    // Draw bounding box if we have one
    if (detectedBoxes.length > 0) {
      const box = detectedBoxes[0];
      let minX = Math.min(...box.map(p => p[0]));
      let maxX = Math.max(...box.map(p => p[0]));
      let minY = Math.min(...box.map(p => p[1]));
      let maxY = Math.max(...box.map(p => p[1]));
      let rect = { x: minX, y: minY, w: maxX - minX, h: maxY - minY };
      showDetectBoxForRect(canvas, rect, candidateCount >= STABLE_HITS_NEEDED ? 'locked' : 'detect');
    } else {
      detectBox.classList.remove('show');
    }

    if (!plate || plate.length < 6 || conf < 35) {
      lastCandidate = null; candidateCount = 0;
      ledStatus.textContent = usedFallback ? 'SEARCHING FOR A PLATE…' : 'PLATE REGION FOUND — READING…';
      ledPlate.textContent = '— — — — —'; ledMeta.textContent = ''; return;
    }

    const cd = cooldown.get(plate);
    if (cd && Date.now() < cd) {
      ledStatus.textContent = 'RECENTLY LOGGED — WAITING FOR NEXT VEHICLE';
      ledPlate.textContent = plate; ledMeta.textContent = ''; return;
    }

    if (plate === lastCandidate) candidateCount++; else { lastCandidate = plate; candidateCount = 1; }
    ledPlate.textContent = plate;
    ledMeta.textContent = `confidence ${conf}% ${corrected ? '· auto-corrected' : ''} · lock ${candidateCount}/${STABLE_HITS_NEEDED}`;

    if (candidateCount >= STABLE_HITS_NEEDED) {
      ledStatus.textContent = 'PLATE LOCKED ✓';
      detectBox.classList.add('locked'); guideWrap.classList.add('locked');
      cooldown.set(plate, Date.now() + 15000);
      lastCandidate = null; candidateCount = 0;
      await logExit(plate);
      setTimeout(() => { detectBox.classList.remove('locked'); guideWrap.classList.remove('locked'); }, 1400);
    } else {
      ledStatus.textContent = 'CANDIDATE DETECTED — HOLDING STEADY…';
    }
  }

  // ─── Log exit to server ────────────────────────────────────────────────────
  async function logExit(plate) {
    try {
      const res = await fetch('/api/exit', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ plate }),
      });
      const data = await res.json();
      if (!res.ok) {
        showToast('error', 'Exit rejected', data.error || res.statusText);
        scene.classList.add('flash-err'); setTimeout(() => scene.classList.remove('flash-err'), 650);
        return;
      }
      const rec = data.record;
      openBarrier(); setTimeout(closeBarrier, 2500);
      renderReceiptExit(rec);
      showToast('exit', 'Vehicle exited', `${plate} — ${rec.durationLabel} · ₹${rec.fare}`);
      scene.classList.add('flash-ok'); setTimeout(() => scene.classList.remove('flash-ok'), 650);
      applyStats(data.stats);
      setTimeout(resetLed, 1800);
    } catch (e) {
      showToast('error', 'Server error', 'Could not reach the central server: ' + e.message);
    }
  }

  // ─── Manual confirm ────────────────────────────────────────────────────────
  confirmBtn.onclick = async () => {
    const plate = plateInput.value.replace(/[^a-zA-Z0-9]/g, '').toUpperCase();
    if (!plate) { showToast('error', 'Missing plate', 'Enter a valid plate number.'); return; }
    cooldown.set(plate, Date.now() + 15000);
    await logExit(plate);
    hideManualEntry();
  };

  // ─── Ticket rendering ──────────────────────────────────────────────────────
  function fmtTime(d) { return new Date(d).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' }); }

  function renderReceiptExit(rec) {
    const fareBreakdown = rec.durationMins <= 15
      ? 'Grace period (≤15 min) — ₹0'
      : rec.durationMins <= 120
      ? 'Flat rate (up to 2 hrs) — ₹30'
      : `₹30 base + ₹${rec.fare - 30} extra hours`;

    ticketBox.innerHTML = `
      <div class="ticket ticket-anim">
        <div class="row"><span>Plate</span><span>${rec.plate}</span></div>
        <div class="row"><span>Entry</span><span>${fmtTime(rec.entryTime)}</span></div>
        <div class="row"><span>Exit</span><span>${fmtTime(rec.exitTime)}</span></div>
        <div class="row"><span>Duration</span><span>${rec.durationLabel}</span></div>
        <div class="row"><span>Record ID</span><span style="font-size:10px;color:var(--text-dim)">${rec.id || '—'}</span></div>
      </div>
      <div class="fare-summary">
        <div class="fare-label">Total Parking Fare</div>
        <div class="fare-amount">₹${rec.fare}</div>
        <div class="fare-sub">${fareBreakdown}</div>
      </div>`;
  }
})();
