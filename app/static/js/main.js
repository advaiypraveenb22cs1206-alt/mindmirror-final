document.addEventListener('DOMContentLoaded', () => {
    const TARGET_SECONDS = 300; // 5 minute recommended session

    const els = {
        hr: document.getElementById('hr'),
        emo: document.getElementById('emo'),
        baseline: document.getElementById('baseline'),
        spike: document.getElementById('spike'),
        variance: document.getElementById('variance'),
        stressCard: document.getElementById('stressCard'),
        startBtn: document.getElementById('startBtn'),
        stopBtn: document.getElementById('stopBtn'),
        videoOverlay: document.getElementById('videoOverlay'),
        toastContainer: document.getElementById('toastContainer'),
        sqiBadge: document.getElementById('sqiBadge'),
        trainBadge: document.getElementById('trainBadge'),
        sqiPanel: document.getElementById('sqiPanel'),
        confidenceVal: document.getElementById('confidenceVal'),
        confidenceFill: document.getElementById('confidenceFill'),

        // Training session elements
        physicalHrInput: document.getElementById('physicalHrInput'),
        startTrainBtn: document.getElementById('startTrainBtn'),
        stopTrainBtn: document.getElementById('stopTrainBtn'),
        trainPreSession: document.getElementById('trainPreSession'),
        trainActiveSession: document.getElementById('trainActiveSession'),
        trainTimer: document.getElementById('trainTimer'),
        trainProgressFill: document.getElementById('trainProgressFill'),
        trainStatusText: document.getElementById('trainStatusText'),
        updateHrInput: document.getElementById('updateHrInput'),
        updateHrBtn: document.getElementById('updateHrBtn'),
        currentGtDisplay: document.getElementById('currentGtDisplay')
    };

    // Training session state
    let sessionActive = false;
    let sessionStartTime = null;
    let sessionTimerInterval = null;
    let currentGt = null;

    function showToast(message, type = 'info') {
        const toast = document.createElement('div');
        toast.className = `toast ${type}`;
        toast.textContent = message;
        toast.style.borderLeft = `4px solid ${type === 'error' ? 'var(--accent-warn)' : (type === 'success' ? 'var(--accent-success)' : 'var(--accent-warning)')}`;
        els.toastContainer.appendChild(toast);
        setTimeout(() => { toast.classList.add('hide'); setTimeout(() => toast.remove(), 300); }, 4000);
    }

    function formatTime(seconds) {
        const m = Math.floor(seconds / 60);
        const s = seconds % 60;
        return `${m}:${s.toString().padStart(2, '0')}`;
    }

    function tickTimer() {
        const elapsed = Math.floor((Date.now() - sessionStartTime) / 1000);
        els.trainTimer.textContent = formatTime(elapsed);

        const pct = Math.min((elapsed / TARGET_SECONDS) * 100, 100);
        els.trainProgressFill.style.width = `${pct}%`;

        if (elapsed >= TARGET_SECONDS) {
            els.trainProgressFill.style.background = 'var(--accent-success)';
            els.trainStatusText.textContent = '✅ Recommended duration reached! You can end or keep going.';
        } else {
            const remaining = TARGET_SECONDS - elapsed;
            els.trainStatusText.textContent = `🔴 Logging... ${formatTime(remaining)} remaining to reach 5 min target.`;
        }
    }

    async function pushHrToBackend(val) {
        const res = await fetch('/set_physical_hr', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({hr: val})
        });
        return res.json();
    }

    // Start session
    els.startTrainBtn.addEventListener('click', async () => {
        const val = parseFloat(els.physicalHrInput.value);
        if (isNaN(val) || val < 30 || val > 200) {
            showToast('Please enter a valid starting BPM from your monitor!', 'error'); return;
        }
        const js = await pushHrToBackend(val);
        if (!js.ok) { showToast('Server error starting session.', 'error'); return; }

        currentGt = val;
        sessionActive = true;
        sessionStartTime = Date.now();

        els.trainPreSession.style.display = 'none';
        els.trainActiveSession.style.display = 'block';
        els.currentGtDisplay.textContent = `${val} BPM`;
        els.updateHrInput.value = '';

        sessionTimerInterval = setInterval(tickTimer, 1000);
        tickTimer();
        showToast(`Session started @ ${val} BPM. Collecting data...`, 'warning');
    });

    // Update HR mid-session (no need to stop)
    els.updateHrBtn.addEventListener('click', async () => {
        const val = parseFloat(els.updateHrInput.value);
        if (isNaN(val) || val < 30 || val > 200) {
            showToast('Enter a valid BPM to update!', 'error'); return;
        }
        const js = await pushHrToBackend(val);
        if (js.ok) {
            currentGt = val;
            els.currentGtDisplay.textContent = `${val} BPM`;
            els.updateHrInput.value = '';
            showToast(`Ground truth updated → ${val} BPM`, 'warning');
        }
    });

    // Allow pressing Enter in update field
    els.updateHrInput.addEventListener('keydown', (e) => {
        if (e.key === 'Enter') els.updateHrBtn.click();
    });

    // End session
    els.stopTrainBtn.addEventListener('click', async () => {
        const elapsed = Math.floor((Date.now() - sessionStartTime) / 1000);
        clearInterval(sessionTimerInterval);
        sessionActive = false;

        await pushHrToBackend(null); // Stop logging

        els.trainActiveSession.style.display = 'none';
        els.trainPreSession.style.display = 'block';
        els.physicalHrInput.value = '';

        const msg = elapsed >= TARGET_SECONDS
            ? `✅ Great session! ${formatTime(elapsed)} logged. Run python train_dl_model.py to build your model.`
            : `Session ended (${formatTime(elapsed)}). For best results, aim for 5 min. Run train_dl_model.py when ready.`;
        showToast(msg, elapsed >= TARGET_SECONDS ? 'success' : 'info');
    });

    // Status polling
    async function updateStatus() {
        try {
            const res = await fetch('/status');
            const data = await res.json();

            if (data.sqi_active) {
                els.sqiBadge.style.display = 'inline-block';
                els.sqiPanel.style.display = 'block';
                const confidence = Math.round((data.sqi || 0) * 100);
                els.confidenceVal.textContent = `${confidence}%`;
                els.confidenceFill.style.width = `${confidence}%`;
                els.confidenceFill.style.background = confidence < 40 ? 'var(--accent-warn)' : confidence < 70 ? 'var(--accent-warning)' : 'var(--accent-success)';
            } else {
                els.sqiBadge.style.display = 'none';
                els.sqiPanel.style.display = 'none';
            }

            // Training badge follows backend state
            els.trainBadge.style.display = data.training_active ? 'inline-block' : 'none';

            if (data.hr !== null) {
                els.hr.textContent = data.hr;
                els.hr.style.fontSize = '';
                els.hr.classList.add('pulsing');
            } else if (data.processing) {
                els.hr.textContent = 'Warming Up...';
                els.hr.classList.remove('pulsing');
                els.hr.style.fontSize = '1.5rem';
            } else {
                els.hr.textContent = '--';
                els.hr.style.fontSize = '';
                els.hr.classList.remove('pulsing');
            }

            els.emo.textContent = data.emotion || '--';
            if (els.baseline) els.baseline.textContent = data.baseline !== null ? data.baseline : '--';

            if (data.spike) {
                els.spike.textContent = 'ELEVATED';
                els.stressCard.classList.add('spike');
                let v = (data.delta > 0 ? '+' : '') + data.delta + ' bpm';
                if (data.delta_pct !== null) v += ` (${(data.delta_pct * 100).toFixed(1)}%)`;
                els.variance.textContent = v;
            } else {
                els.spike.textContent = 'Normal';
                els.stressCard.classList.remove('spike');
                els.variance.textContent = data.delta !== null ? data.delta + ' bpm' : '--';
            }

            els.startBtn.disabled = data.processing;
            els.stopBtn.disabled = !data.processing;
            els.videoOverlay.classList.toggle('active', !data.processing);

        } catch (e) {
            console.error('Polling error:', e);
        } finally {
            setTimeout(updateStatus, 1000);
        }
    }

    els.startBtn.addEventListener('click', async () => await fetch('/start', {method: 'POST'}));
    els.stopBtn.addEventListener('click', async () => await fetch('/stop', {method: 'POST'}));

    updateStatus();
});
