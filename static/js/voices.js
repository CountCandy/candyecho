// Voice library: list, favorites, preview, rename, delete, upload, live updates.

const favoriteList = document.getElementById('favoriteList');
const otherVoices = document.getElementById('otherVoices');
const otherPreview = document.getElementById('otherPreview');
const otherRename = document.getElementById('otherRename');
const otherFavorite = document.getElementById('otherFavorite');
const otherDelete = document.getElementById('otherDelete');
const voicePreview = document.getElementById('voicePreview');
const selectedVoiceBadge = document.getElementById('selectedVoiceBadge');
const otherPicker = document.getElementById('otherPicker');

// Voice panel state
let voices = [];
let durations = {};          // voice name -> seconds (or null)
let selectedVoice = null;
let characters = [];         // names, also of those without clips
let characterOf = {};        // voice name -> character, if it has one
const FAVORITES_KEY = 'candyecho.favorites';
let favorites = new Set(loadFavorites());

function loadFavorites() {
    try { return JSON.parse(localStorage.getItem(FAVORITES_KEY) || '[]'); }
    catch (e) { return []; }
}
function saveFavorites() {
    localStorage.setItem(FAVORITES_KEY, JSON.stringify([...favorites]));
}

// --- Voice panel: "Sweet Treats" (favorites, expanded) + "Unwrapped Candy" (dropdown) ---
function fmtDuration(sec) {
    if (sec == null || !isFinite(sec)) return '';
    const m = Math.floor(sec / 60);
    const s = Math.floor(sec % 60);
    return `${m}:${String(s).padStart(2, '0')}`;
}

// "2" before "10", as people number their clips.
const alpha = (list) => [...list].sort((a, b) => a.localeCompare(b, undefined, { numeric: true }));
const favoriteVoices = () => alpha(voices.filter((v) => favorites.has(v)));
const otherVoiceNames = () => alpha(voices.filter((v) => !favorites.has(v)));

// Voices by character, as [character, names] pairs; those without one come last.
function byCharacter(names) {
    const groups = [...characters, ''].map((c) => [c, alpha(names.filter((v) => (characterOf[v] || '') === c))]);
    return groups.filter(([, list]) => list.length);
}

// The same as <optgroup>s, or plain options while nothing is sorted.
function voiceOptions(names, makeOption) {
    const groups = byCharacter(names);
    if (groups.every(([character]) => !character)) return alpha(names).map(makeOption);
    return groups.map(([character, list]) => {
        const group = document.createElement('optgroup');
        group.label = character || 'Unsorted';
        group.append(...list.map(makeOption));
        return group;
    });
}

function setCharacters(data) {
    characters = data.characters;
    characterOf = data.clips;
    renderVoiceList();
}

function renderVoiceList() {
    renderFavorites();
    renderOthers();
    updatePreviewButtons();
    document.dispatchEvent(new CustomEvent('candy:library'));
}

function renderFavorites() {
    favoriteList.textContent = '';
    const favs = favoriteVoices();
    if (favs.length === 0) {
        const empty = document.createElement('div');
        empty.className = 'voice-empty';
        empty.textContent = 'The candy jar is empty. Pick a voice below and tap the star to put it here.';
        favoriteList.appendChild(empty);
        return;
    }
    for (const name of favs) {
        favoriteList.appendChild(makeVoiceRow(name));
    }
}

function makeVoiceRow(name) {
    const row = document.createElement('div');
    row.className = 'voice-row' + (name === selectedVoice ? ' selected' : '');
    row.dataset.voice = name;
    row.setAttribute('role', 'option');
    row.setAttribute('aria-selected', name === selectedVoice ? 'true' : 'false');

    const fav = document.createElement('button');
    fav.type = 'button';
    fav.className = 'voice-star on';
    fav.title = 'Remove from Sweet Treats';
    setIcon(fav, 'star-on');
    fav.addEventListener('click', (e) => { e.stopPropagation(); toggleFavorite(name); });

    const label = document.createElement('span');
    label.className = 'voice-name';
    label.textContent = name;

    const dur = document.createElement('span');
    dur.className = 'voice-duration';
    dur.textContent = fmtDuration(durations[name]);

    const play = document.createElement('button');
    play.type = 'button';
    play.className = 'voice-btn voice-preview';
    play.title = 'Preview this voice';
    setIcon(play, 'play');
    play.addEventListener('click', (e) => { e.stopPropagation(); previewVoice(name); });

    const rename = document.createElement('button');
    rename.type = 'button';
    rename.className = 'voice-btn voice-rename';
    rename.title = 'Rename this voice';
    setIcon(rename, 'edit');
    rename.addEventListener('click', (e) => { e.stopPropagation(); promptRename(name); });

    const del = document.createElement('button');
    del.type = 'button';
    del.className = 'voice-btn voice-delete';
    del.title = 'Delete this voice';
    setIcon(del, 'trash');
    del.addEventListener('click', (e) => { e.stopPropagation(); deleteVoice(name); });

    row.append(fav, label, dur, play, rename, del);
    row.addEventListener('click', () => selectVoice(name));
    return row;
}

function renderOthers() {
    const others = otherVoiceNames();
    otherVoices.textContent = '';
    if (others.length === 0) {
        const opt = document.createElement('option');
        opt.value = '';
        opt.textContent = voices.length ? 'Every flavor’s a favorite' : 'Jar’s empty — add a flavor below';
        otherVoices.appendChild(opt);
    } else {
        const placeholder = document.createElement('option');
        placeholder.value = '';
        placeholder.textContent = 'Select a voice…';
        otherVoices.appendChild(placeholder);
        otherVoices.append(...voiceOptions(others, (name) => {
            const d = fmtDuration(durations[name]);
            return new Option(d ? `${name}  (${d})` : name, name);
        }));
    }
    syncOtherControls();
}

function syncOtherControls() {
    // The dropdown reflects the selected voice only when it is a non-favorite.
    const isOther = selectedVoice && !favorites.has(selectedVoice) && voices.includes(selectedVoice);
    otherVoices.value = isOther ? selectedVoice : '';
    const hasSel = !!otherVoices.value;
    otherPreview.disabled = !hasSel;
    otherRename.disabled = !hasSel;
    otherFavorite.disabled = !hasSel;
    otherDelete.disabled = !hasSel;
    updateSelectedIndicator();
}

// Make it unmistakable which voice is active and which section it lives in.
function updateSelectedIndicator() {
    const hasSel = !!(selectedVoice && voices.includes(selectedVoice));
    const inFav = hasSel && favorites.has(selectedVoice);

    if (selectedVoiceBadge) {
        selectedVoiceBadge.textContent = '';
        if (hasSel) {
            const strong = document.createElement('strong');
            strong.textContent = selectedVoice;
            selectedVoiceBadge.append(strong,
                document.createTextNode(inFav ? ' · Sweet Treats' : ' · Unwrapped Candy'));
            selectedVoiceBadge.classList.add('has-voice');
        } else {
            const none = document.createElement('span');
            none.className = 'selected-voice-none';
            none.textContent = 'none selected';
            selectedVoiceBadge.appendChild(none);
            selectedVoiceBadge.classList.remove('has-voice');
        }
    }

    const favSection = favoriteList && favoriteList.closest('.voice-section');
    const otherSection = otherPicker && otherPicker.closest('.voice-section');
    if (favSection) favSection.classList.toggle('active-section', hasSel && inFav);
    if (otherSection) otherSection.classList.toggle('active-section', hasSel && !inFav);
    if (otherPicker) otherPicker.classList.toggle('active', hasSel && !inFav);
    // Lets engines.js show the right reference transcript.
    document.body.dataset.voice = hasSel ? selectedVoice : '';
    document.dispatchEvent(new CustomEvent('candy:voice', { detail: { voice: hasSel ? selectedVoice : null } }));
}

function selectVoice(name) {
    selectedVoice = name;
    favoriteList.querySelectorAll('.voice-row').forEach((r) => {
        const on = r.dataset.voice === name;
        r.classList.toggle('selected', on);
        r.setAttribute('aria-selected', on ? 'true' : 'false');
    });
    syncOtherControls();
    updatePreviewButtons();
}

function addVoice(name) {
    if (!voices.includes(name)) voices.push(name);
    if (!selectedVoice) selectedVoice = name;
    renderVoiceList();
}

function removeVoice(name) {
    voices = voices.filter((v) => v !== name);
    delete durations[name];
    delete characterOf[name];
    if (favorites.delete(name)) saveFavorites();
    if (selectedVoice === name) selectedVoice = alpha(voices)[0] || null;
    renderVoiceList();
}

function renameVoiceInList(oldName, newName) {
    if (!voices.includes(oldName)) return;  // already applied (e.g. via SSE)
    voices = voices.map((v) => (v === oldName ? newName : v));
    if (oldName in durations) { durations[newName] = durations[oldName]; delete durations[oldName]; }
    if (oldName in characterOf) { characterOf[newName] = characterOf[oldName]; delete characterOf[oldName]; }
    if (favorites.delete(oldName)) { favorites.add(newName); saveFavorites(); }
    if (selectedVoice === oldName) selectedVoice = newName;
    renderVoiceList();
    document.dispatchEvent(new CustomEvent('candy:voice-renamed'));
}

function toggleFavorite(name) {
    if (favorites.has(name)) favorites.delete(name);
    else favorites.add(name);
    saveFavorites();
    renderVoiceList();
}

// Voice preview via a hidden <audio> element
let previewingVoice = null;

function previewVoice(name) {
    if (!name) return;
    if (previewingVoice === name && !voicePreview.paused) {
        voicePreview.pause();
        return;
    }
    previewingVoice = name;
    voicePreview.src = `/voices/${encodeURIComponent(name)}/audio`;
    voicePreview.play().catch((err) => {
        console.error('Preview failed:', err);
        showToast(`Could not play '${name}'`, 'error');
        previewingVoice = null;
        updatePreviewButtons();
    });
}

function updatePreviewButtons() {
    const playingName = (previewingVoice && !voicePreview.paused) ? previewingVoice : null;
    favoriteList.querySelectorAll('.voice-row').forEach((r) => {
        const btn = r.querySelector('.voice-preview');
        if (!btn) return;
        const on = r.dataset.voice === playingName;
        setIcon(btn, on ? 'pause' : 'play');
        btn.classList.toggle('playing', on);
    });
    const otherOn = otherVoices.value && otherVoices.value === playingName;
    setIcon(otherPreview, otherOn ? 'pause' : 'play');
    otherPreview.classList.toggle('playing', !!otherOn);
    document.dispatchEvent(new CustomEvent('candy:preview', { detail: { voice: playingName } }));
}

if (voicePreview) {
    voicePreview.addEventListener('play', updatePreviewButtons);
    voicePreview.addEventListener('pause', updatePreviewButtons);
    voicePreview.addEventListener('ended', () => { previewingVoice = null; updatePreviewButtons(); });
}

async function promptRename(name) {
    if (!name) return;
    const input = window.prompt(`Rename voice "${name}" to:`, name);
    if (input === null) return;
    const newName = input.trim();
    if (!newName || newName === name) return;
    try {
        const resp = await fetch(`/voices/${encodeURIComponent(name)}/rename`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ new_name: newName }),
        });
        const data = await resp.json().catch(() => ({}));
        if (!resp.ok) throw new Error(data.detail || `Rename failed (${resp.status})`);
        renameVoiceInList(name, data.new);
        showToast(`Renamed to '${data.new}'`, 'success');
    } catch (err) {
        console.error('Rename failed:', err);
        showToast(err.message || 'Rename failed', 'error');
    }
}

// "Unwrapped Candy" dropdown + action buttons
otherVoices.addEventListener('change', () => {
    if (otherVoices.value) selectVoice(otherVoices.value);
    else syncOtherControls();
});
otherPreview.addEventListener('click', () => previewVoice(otherVoices.value));
otherRename.addEventListener('click', () => { if (otherVoices.value) promptRename(otherVoices.value); });
otherFavorite.addEventListener('click', () => { if (otherVoices.value) toggleFavorite(otherVoices.value); });
otherDelete.addEventListener('click', () => { if (otherVoices.value) deleteVoice(otherVoices.value); });

async function deleteVoice(name) {
    if (!name) return;
    if (!window.confirm(`Delete voice "${name}"? This removes its .wav for good.`)) return;
    try {
        const resp = await fetch(`/voices/${encodeURIComponent(name)}`, { method: 'DELETE' });
        const data = await resp.json().catch(() => ({}));
        if (!resp.ok) throw new Error(data.detail || `Delete failed (${resp.status})`);
        removeVoice(name);
        showToast(`Deleted '${name}'`, 'info');
    } catch (err) {
        console.error('Delete failed:', err);
        showToast(err.message || 'Delete failed', 'error');
    }
}

// Voice event source for cleanup
let voiceEventSource = null;

// Subscribe to voice events
function subscribeToVoiceEvents() {
    if (voiceEventSource) {
        voiceEventSource.close();
    }
    voiceEventSource = new EventSource('/voice-events');

    voiceEventSource.onmessage = (event) => {
        const data = JSON.parse(event.data);

        if (data.type === 'processing') {
            showToast(`Processing '${data.voice}'...`, 'info');
        } else if (data.type === 'ready') {
            showToast(`Voice '${data.voice}' ready`, 'success');
            addVoice(data.voice);
        } else if (data.type === 'error') {
            showToast(`Failed to load '${data.voice}': ${data.reason}`, 'error');
        } else if (data.type === 'removed') {
            showToast(`Voice '${data.voice}' removed`, 'info');
            removeVoice(data.voice);
        } else if (data.type === 'renamed') {
            renameVoiceInList(data.old, data.new);
        } else if (data.type === 'characters') {
            requestJson('/characters').then(setCharacters).catch(() => {});
        }
    };

    voiceEventSource.onerror = (error) => {
        console.error('Voice events connection error:', error);
        voiceEventSource.close();
        // Reconnect after 5 seconds
        setTimeout(subscribeToVoiceEvents, 5000);
    };
}

// Load voices on page load
async function loadVoices() {
    try {
        const response = await fetch('/voices');
        const data = await response.json();
        const list = Array.isArray(data.voices) ? data.voices : [];
        voices = list.map((v) => v.name);
        durations = {};
        for (const v of list) durations[v.name] = v.duration_seconds;
        characters = data.characters || [];
        characterOf = {};
        for (const v of list) if (v.character) characterOf[v.name] = v.character;

        // Drop favorites for voices that no longer exist
        let changed = false;
        for (const f of [...favorites]) {
            if (!voices.includes(f)) { favorites.delete(f); changed = true; }
        }
        if (changed) saveFavorites();

        if (!selectedVoice || !voices.includes(selectedVoice)) {
            selectedVoice = alpha(voices)[0] || null;
        }
        renderVoiceList();
    } catch (error) {
        console.error('Failed to load voices:', error);
        favoriteList.textContent = '';
        const err = document.createElement('div');
        err.className = 'voice-empty';
        err.textContent = 'Error loading voices';
        favoriteList.appendChild(err);
    }
}

// --- Voice upload (click to browse or drag-and-drop a .wav) ---
const voiceDrop = document.getElementById('voiceDrop');
const voiceFileInput = document.getElementById('voiceFile');
const voiceDropText = document.getElementById('voiceDropText');
let uploadingVoice = false;

async function uploadVoiceFile(file) {
    if (!file || uploadingVoice) return;

    if (!file.name.toLowerCase().endsWith('.wav')) {
        showToast('Only .wav files are supported', 'error');
        return;
    }

    uploadingVoice = true;
    voiceDrop.classList.add('uploading');
    const originalText = voiceDropText.innerHTML;
    voiceDropText.textContent = `Uploading ${file.name}...`;

    try {
        const formData = new FormData();
        formData.append('file', file);

        const response = await fetch('/voices', { method: 'POST', body: formData });
        const data = await response.json().catch(() => ({}));

        if (!response.ok) {
            throw new Error(data.detail || `Upload failed (${response.status})`);
        }

        // Add + select immediately (the /voice-events stream may also deliver a
        // 'ready' event; addVoice is idempotent so this is safe).
        if (data.voice) {
            addVoice(data.voice);
            selectVoice(data.voice);
            showToast(`Voice '${data.voice}' added`, 'success');
        }
    } catch (error) {
        console.error('Voice upload failed:', error);
        showToast(error.message || 'Voice upload failed', 'error');
    } finally {
        uploadingVoice = false;
        voiceDrop.classList.remove('uploading');
        voiceDropText.innerHTML = originalText;
        voiceFileInput.value = '';  // allow re-selecting the same file
    }
}

voiceDrop.addEventListener('click', () => {
    if (!uploadingVoice) voiceFileInput.click();
});

voiceDrop.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        if (!uploadingVoice) voiceFileInput.click();
    }
});

voiceFileInput.addEventListener('change', () => {
    if (voiceFileInput.files.length > 0) {
        uploadVoiceFile(voiceFileInput.files[0]);
    }
});

['dragenter', 'dragover'].forEach((evt) => {
    voiceDrop.addEventListener(evt, (e) => {
        e.preventDefault();
        e.stopPropagation();
        voiceDrop.classList.add('dragover');
    });
});

voiceDrop.addEventListener('dragleave', (e) => {
    e.preventDefault();
    e.stopPropagation();
    // Ignore leave events fired while moving over child elements
    if (voiceDrop.contains(e.relatedTarget)) return;
    voiceDrop.classList.remove('dragover');
});

voiceDrop.addEventListener('drop', (e) => {
    e.preventDefault();
    e.stopPropagation();
    voiceDrop.classList.remove('dragover');
    const files = e.dataTransfer && e.dataTransfer.files;
    if (files && files.length > 0) {
        uploadVoiceFile(files[0]);
    }
});
