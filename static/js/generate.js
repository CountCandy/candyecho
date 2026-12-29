// Running a generation: start, stream, stop.

const form = document.getElementById('generateForm');
const normalizeVolume = document.getElementById('normalizeVolume');
const cleanAudio = document.getElementById('cleanAudio');
const generateBtn = document.getElementById('generateBtn');
const stopBtn = document.getElementById('stopBtn');

let currentAbortController = null;
let currentGenerationId = null;  // Track generation ID for stop requests

// Handle form submission
form.addEventListener('submit', async (e) => {
    e.preventDefault();

    const text = textArea.value.trim();
    const voice = selectedVoice;

    if (!text || !voice) {
        showError('Please enter text and select a voice');
        return;
    }

    // engines.js owns the engine picker; without it everything goes to Echo.
    const engines = window.CandyEngines;
    const blocked = engines && engines.blockedReason();
    if (blocked) {
        showError(blocked);
        return;
    }
    if (engines) await engines.beforeGenerate();

    await runGenerationStream('/generate', { text, ...readGenerationSettings() });
    if (engines) engines.afterGenerate();
    loadJobs();
});

// How to speak a text, from everything set on the page. Shared with the chapter
// queue, so a chapter sounds the way the same text would on the Speak tab.
function readGenerationSettings() {
    const engines = window.CandyEngines;
    return {
        voice: selectedVoice,
        normalize_volume: !!(normalizeVolume && normalizeVolume.checked),
        clean_audio: !!(cleanAudio && cleanAudio.checked),
        cleaning: readCleaningOptions(),
        ...readAdvancedParams(),
        ...(engines ? engines.payload() : {}),
    };
}

// "mina with Fish Audio Drama 3", or null while no voice is chosen.
function describeSpeaker() {
    const picked = document.getElementById('engineSelect').selectedOptions[0];
    return selectedVoice ? `${selectedVoice} with ${picked.textContent.split(' — ')[0]}` : null;
}

function showSpeaker() {
    const speaker = describeSpeaker();
    document.getElementById('speaksAs').textContent = speaker ? `Speaks as ${speaker}` : 'Pick a voice first';
}
document.addEventListener('candy:voice', showSpeaker);
document.addEventListener('candy:engine', showSpeaker);

// Runs a generation stream and plays it back. `payload` is the POST body for a
// fresh generation, or null to resume an existing job (which carries its own
// settings in the manifest).
async function runGenerationStream(url, payload) {
    // Reset all playback state before starting new generation
    resetPlaybackState();

    // Close existing AudioContext if present
    if (audioContext) {
        try {
            audioContext.close();
        } catch (e) {}
    }

    // Reset audio data state
    audioBuffers = [];
    chunkQueue = [];
    processingChunk = false;
    currentJobId = null;
    playerFull = false;

    // Create fresh AudioContext
    audioContext = new (window.AudioContext || window.webkitAudioContext)();

    // Create GainNode for volume control and connect to destination
    gainNode = audioContext.createGain();
    gainNode.connect(audioContext.destination);
    // Apply current volume slider value
    gainNode.gain.value = volumeSlider.value / 100;

    isStreaming = true;

    // Resuming a batch starts here from another tab.
    showTab('speak');

    // Clear UI messages
    progressDiv.classList.remove('visible');
    errorDiv.classList.remove('visible');
    hideGenProgress();
    generateBtn.disabled = true;

    // Start generation
    try {
        currentAbortController = new AbortController();
        const response = await fetch(url, {
            method: 'POST',
            headers: payload ? { 'Content-Type': 'application/json' } : {},
            body: payload ? JSON.stringify(payload) : undefined,
            signal: currentAbortController.signal,
        });
        if (!response.ok) {
            const errorData = await response.json().catch(() => ({}));
            throw new Error(apiError(errorData, `Server error: ${response.status}`));
        }
        stopBtn.disabled = false;

        const reader = response.body.getReader();
        const decoder = new TextDecoder();
        let buffer = '';

        while (true) {
            const { done, value } = await reader.read();
            if (done) break;

            buffer += decoder.decode(value, { stream: true });
            const lines = buffer.split('\n');
            buffer = lines.pop();

            for (const line of lines) {
                if (!line.startsWith('data: ')) continue;
                const data = JSON.parse(line.slice(6));

                if (data.type === 'status') {
                    // Waiting on something before the first chunk: a reference
                    // being transcribed, or an engine server loading its model.
                    showProgress(data.message);
                } else if (data.type === 'start') {
                    progressDiv.classList.remove('visible');
                    currentGenerationId = data.generation_id;
                    currentJobId = data.job_id || null;
                    if (typeof data.seed !== 'undefined') showUsedSeed(data.seed);
                    // Models load lazily, so refresh the panel once we know
                    // what actually came up for this run.
                    if (data.verify) loadVerifyModels();
                    resetVerifyReport();
                    startGenProgress(data.chunks);
                } else if (data.type === 'verification') {
                    reportVerification(data);
                } else if (data.type === 'progress') {
                    // Flavor text carries the running commentary; the bar
                    // advances on each decoded chunk below. Progress events do
                    // carry the pace, which drives the time estimate.
                    setGenEta(data);
                } else if (data.type === 'chunk') {
                    if (typeof data.index === 'number') updateGenProgressFromChunk(data.index);
                    handleAudioChunk(data.data);
                } else if (data.type === 'complete') {
                    currentGenerationId = null;
                    isStreaming = false;
                    finishGenProgress('Fresh batch ready — unwrap it below!');
                    reportVoiceMatch(data.voice_match);
                    generateBtn.disabled = false;
                    stopBtn.disabled = true;
                } else if (data.type === 'error') {
                    currentGenerationId = null;
                    isStreaming = false;
                    hideGenProgress();
                    showError(data.message);
                    generateBtn.disabled = false;
                    stopBtn.disabled = true;
                }
            }
        }
    } catch (error) {
        if (error.name !== 'AbortError') {
            console.error('Generation error:', error);
            hideGenProgress();
            showError(error.message || 'Failed to start generation');
        }
        currentAbortController = null;
        currentGenerationId = null;
        isStreaming = false;
        generateBtn.disabled = false;
        stopBtn.disabled = true;
    }
}

// Stop generation
function stopGeneration() {
    if (currentAbortController) {
        // Request backend to stop this specific generation with timeout
        const controller = new AbortController();
        const timeoutId = setTimeout(() => controller.abort(), 5000);
        const stopUrl = currentGenerationId !== null
            ? `/stop?generation_id=${currentGenerationId}`
            : '/stop';
        fetch(stopUrl, { method: 'POST', signal: controller.signal })
            .catch(e => console.error('Failed to send stop request:', e))
            .finally(() => clearTimeout(timeoutId));
        currentAbortController.abort();
        currentAbortController = null;
        currentGenerationId = null;
        isStreaming = false;
        hideGenProgress();
        showProgress('Batch paused — your half-made candy is under Saved batches');
        generateBtn.disabled = false;
        stopBtn.disabled = true;

        // Stop audio playback but keep buffers for replay
        if (isPlaying) {
            stopPlayback();
        }

        // Reset playback position to beginning for replay
        playbackOffset = 0;
        updateTimeDisplay();

        // Note: We don't clear audioBuffers or hide the player,
        // so the user can still replay what was generated
    }
}

// Stop button click handler
stopBtn.addEventListener('click', stopGeneration);
