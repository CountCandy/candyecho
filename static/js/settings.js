// Advanced generation controls and best-of-N verification.

// --- Advanced generation controls (Echo-TTS sampler knobs) ---
const advSteps = document.getElementById('advSteps');
const advCfgText = document.getElementById('advCfgText');
const advCfgSpeaker = document.getElementById('advCfgSpeaker');
const advSeed = document.getElementById('advSeed');
const advStepsVal = document.getElementById('advStepsVal');
const advCfgTextVal = document.getElementById('advCfgTextVal');
const advCfgSpeakerVal = document.getElementById('advCfgSpeakerVal');
const advSeedLast = document.getElementById('advSeedLast');
const advReset = document.getElementById('advReset');
const ADV_DEFAULTS = { steps: 40, cfgText: 3, cfgSpeaker: 8 };

function syncAdvOutputs() {
    if (advStepsVal) advStepsVal.textContent = String(advSteps.value);
    if (advCfgTextVal) advCfgTextVal.textContent = Number(advCfgText.value).toFixed(1);
    if (advCfgSpeakerVal) advCfgSpeakerVal.textContent = Number(advCfgSpeaker.value).toFixed(1);
}
[advSteps, advCfgText, advCfgSpeaker].forEach((el) => el && el.addEventListener('input', syncAdvOutputs));
syncAdvOutputs();

if (advReset) {
    advReset.addEventListener('click', () => {
        advSteps.value = ADV_DEFAULTS.steps;
        advCfgText.value = ADV_DEFAULTS.cfgText;
        advCfgSpeaker.value = ADV_DEFAULTS.cfgSpeaker;
        advSeed.value = '';
        syncAdvOutputs();
    });
}

if (advSeedLast) {
    advSeedLast.addEventListener('click', () => {
        const s = advSeedLast.dataset.seed;
        if (s) { advSeed.value = s; showToast(`Seed ${s} locked in — next run will match`, 'info'); }
    });
}

// Show the seed a run actually used, so a lucky random take can be reproduced.
function showUsedSeed(seed) {
    if (!advSeedLast || seed == null) return;
    advSeedLast.dataset.seed = String(seed);
    advSeedLast.textContent = `🎲 last run used seed ${seed} — click to reuse`;
    advSeedLast.hidden = false;
}

function readAdvancedParams() {
    const p = {
        steps: advSteps ? parseInt(advSteps.value, 10) : undefined,
        cfg_text: advCfgText ? parseFloat(advCfgText.value) : undefined,
        cfg_speaker: advCfgSpeaker ? parseFloat(advCfgSpeaker.value) : undefined,
        verify: !!(advVerify && advVerify.checked),
        candidates: advCandidates ? parseInt(advCandidates.value, 10) : 3,
        max_rounds: advRounds ? parseInt(advRounds.value, 10) : 2,
    };
    if (advTruncation) p.truncation = parseFloat(advTruncation.value);
    // 1.0 means "off" for speaker forcing; only send it when actually engaged.
    if (advSpeakerForce && parseFloat(advSpeakerForce.value) > 1.0) {
        p.speaker_force = parseFloat(advSpeakerForce.value);
    }
    if (advSeed && advSeed.value.trim() !== '') {
        const s = parseInt(advSeed.value, 10);
        if (Number.isFinite(s) && s >= 0) p.seed = s;
    }
    return p;
}

// --- Best-of-N take verification ---
const advVerify = document.getElementById('advVerify');
const advCandidates = document.getElementById('advCandidates');
const advRounds = document.getElementById('advRounds');
const advCandidatesVal = document.getElementById('advCandidatesVal');
const advRoundsVal = document.getElementById('advRoundsVal');
const genVerify = document.getElementById('genVerify');

const advTruncation = document.getElementById('advTruncation');
const advSpeakerForce = document.getElementById('advSpeakerForce');
const advTruncationVal = document.getElementById('advTruncationVal');
const advSpeakerForceVal = document.getElementById('advSpeakerForceVal');
const verifyModels = document.getElementById('verifyModels');

function syncVerifyOutputs() {
    if (advCandidatesVal && advCandidates) advCandidatesVal.textContent = String(advCandidates.value);
    if (advRoundsVal && advRounds) advRoundsVal.textContent = String(advRounds.value);
    if (advTruncationVal && advTruncation) {
        advTruncationVal.textContent = Number(advTruncation.value).toFixed(2);
    }
    if (advSpeakerForceVal && advSpeakerForce) {
        const v = Number(advSpeakerForce.value);
        advSpeakerForceVal.textContent = v <= 1.0 ? 'off' : v.toFixed(1);
    }
    // The take/round sliders only do anything when verification is on.
    const on = !!(advVerify && advVerify.checked);
    [advCandidates, advRounds].forEach((el) => { if (el) el.disabled = !on; });
}
[advCandidates, advRounds, advVerify, advTruncation, advSpeakerForce]
    .forEach((el) => el && el.addEventListener('input', syncVerifyOutputs));
if (advVerify) advVerify.addEventListener('change', syncVerifyOutputs);
syncVerifyOutputs();

// Name the actual ASR models in the panel, and say plainly when one of them
// failed to load - otherwise a silently degraded ensemble looks like a working one.
function renderVerifyModels(info) {
    if (!verifyModels) return;
    verifyModels.textContent = '';

    const configured = (info && info.configured) || {};
    const loaded = (info && info.loaded) || [];

    // These listen to the output; they have nothing to do with the voice being
    // generated, which comes from your own .wav in the voice library.
    const caption = document.createElement('div');
    caption.className = 'verify-caption';
    caption.textContent = info && info.ready
        ? 'Checking models (these judge the audio — they do not produce the voice):'
        : 'Checking models — load on first use (these judge the audio, they do not produce the voice):';
    verifyModels.appendChild(caption);

    const rows = [
        ['Transcriber', configured.whisper],
        ['Cross-check', configured.ctc],
        ['Voice match', configured.speaker],
    ];

    for (const [label, model] of rows) {
        const row = document.createElement('div');
        row.className = 'verify-model-row';
        const name = document.createElement('span');
        name.className = 'verify-model-name';
        name.textContent = label + ':';
        const value = document.createElement('code');
        value.textContent = model || 'disabled';
        row.append(name, value);

        if (info && info.ready && model) {
            const short = model.split('/').pop();
            const ok = label === 'Voice match' ? info.speaker_loaded : loaded.includes(short);
            const badge = document.createElement('span');
            badge.className = 'verify-badge ' + (ok ? 'ok' : 'bad');
            badge.textContent = ok ? 'loaded' : 'failed to load';
            row.appendChild(badge);
        }
        verifyModels.appendChild(row);
    }

    if (info && info.ready && loaded.length === 1) {
        const warn = document.createElement('p');
        warn.className = 'verify-warn';
        warn.textContent =
            'Only one ASR loaded — cross-family ranking is off, so takes are ' +
            'judged by a single model. Check the console for why.';
        verifyModels.appendChild(warn);
    }
}

async function loadVerifyModels() {
    try {
        const resp = await fetch('/verification-models');
        renderVerifyModels(await resp.json());
    } catch (e) {
        console.error('Could not read verification models:', e);
        if (verifyModels) verifyModels.textContent = 'Could not read verification model settings.';
    }
}

let verifyStats = { chunks: 0, retakes: 0, worst: 0 };

function resetVerifyReport() {
    verifyStats = { chunks: 0, retakes: 0, worst: 0 };
    if (genVerify) { genVerify.hidden = true; genVerify.textContent = ''; }
}

// Show which take won each chunk, so a persistently shaky passage is visible.
function reportVerification(data) {
    if (!genVerify) return;
    const best = (data.candidates || []).find((c) => c.index === data.winner);
    if (!best) return;

    verifyStats.chunks += 1;
    if (data.winner !== 0) verifyStats.retakes += 1;
    verifyStats.worst = Math.max(verifyStats.worst, best.wer || 0);

    const total = (data.candidates || []).length;
    const wer = ((best.wer || 0) * 100).toFixed(1);
    const flag = data.acceptable ? '' : ' ⚠️';
    genVerify.hidden = false;
    genVerify.textContent =
        `🎧 chunk ${data.chunk + 1}: kept take ${data.winner + 1}/${total} · ${wer}% word error${flag}` +
        (verifyStats.retakes ? ` · ${verifyStats.retakes}/${verifyStats.chunks} chunks improved by a retake` : '');
}
