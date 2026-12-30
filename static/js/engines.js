// Engine picker: Echo (built in) plus the optional Drama 3 engine.
//
// Loaded after the other panels. generate.js calls into window.CandyEngines when a generation
// starts and announces voice changes with a "candy:voice" event; everything
// else here is self-contained.
(function () {
    'use strict';

    const $ = (id) => document.getElementById(id);
    const engineSelect = $('engineSelect');
    if (!engineSelect) return;
    const textArea = $('text');
    const showToast = (message, type) => {
        if (typeof window.showToast === 'function') window.showToast(message, type);
    };

    const engineBadge = $('engineBadge');
    const nowEngine = $('nowEngine');
    const engineCard = $('engineCard');
    const engineBlurb = $('engineBlurb');
    const engineModelState = $('engineModelState');
    const engineServerState = $('engineServerState');
    const engineDownloadBtn = $('engineDownloadBtn');
    const engineStartBtn = $('engineStartBtn');
    const engineStopBtn = $('engineStopBtn');
    const engineServerRow = $('engineServerRow');
    const engineServerSelect = $('engineServerSelect');
    const engineServerNote = $('engineServerNote');
    const engineBar = $('engineBar');
    const engineBarFill = $('engineBarFill');
    const engineError = $('engineError');
    const engineLicense = $('engineLicense');
    const engineRefresh = $('engineRefresh');
    const echoCard = $('echoCard');
    const echoState = $('echoState');
    const echoToggle = $('echoToggle');
    const extraRefsBox = $('extraRefsBox');
    const extraRefsList = $('extraRefsList');
    const extraRefsNote = $('extraRefsNote');
    const extraRefsSearch = $('extraRefsSearch');
    const extraRefsMatches = $('extraRefsMatches');
    const extraRefsClear = $('extraRefsClear');
    const advTopK = $('advTopK');
    const engineAutostart = $('engineAutostart');
    const auditionBtn = $('auditionBtn');
    const auditionState = $('auditionState');
    const auditionResults = $('auditionResults');
    const auditionClear = $('auditionClear');
    let auditionPlayers = [];       // so clearing can stop whatever is playing

    const transcriptBox = $('transcriptBox');
    const voiceTranscript = $('voiceTranscript');
    const transcriptAuto = $('transcriptAuto');
    const transcriptSave = $('transcriptSave');
    const transcriptState = $('transcriptState');
    const transcriptSeconds = $('transcriptSeconds');

    const enhanceRow = $('enhanceRow');
    const enhanceBtn = $('enhanceBtn');
    const enhanceUndo = $('enhanceUndo');
    const enhancerDownload = $('enhancerDownload');
    const enhancerUnload = $('enhancerUnload');
    const enhanceNotes = $('enhanceNotes');
    const enhanceGuidance = $('enhanceGuidance');
    const enhanceNotesFlag = $('enhanceNotesFlag');
    const enhanceGuidanceCount = $('enhanceGuidanceCount');
    const GUIDANCE_KEY = 'candyecho.enhanceGuidance';
    const enhanceState = $('enhanceState');

    const advEchoOnly = $('advEchoOnly');
    const advDrama = $('advDrama');
    const advTemperature = $('advTemperature');
    const advTopP = $('advTopP');
    const takesNoteEcho = $('advTakesNoteEcho');
    const takesNoteRemote = $('advTakesNoteRemote');

    const ENGINE_KEY = 'candyecho.engine';
    const EXTRA_REFS_KEY = 'candyecho.extraRefs';
    // Status is only polled while something is in progress (a download or an
    // engine loading). Otherwise it is checked on demand: the "Check status"
    // button, switching engine, and after a generation.
    const BUSY_POLL_MS = 2000;

    let engines = {};            // key -> status object from GET /engines
    let enhancer = null;         // enhancer section of GET /engines
    let selected = localStorage.getItem(ENGINE_KEY) || 'echo';
    let pollTimer = null;
    let wasDownloading = {};     // model key -> true while a download was seen running
    let transcriptVoice = null;  // voice whose transcript is in the box
    let transcriptSaved = '';    // last text known to be on the server
    let textBeforeEnhance = null;

    const current = () => engines[selected] || null;
    const isRemote = () => selected !== 'echo';

    function gb(bytes) {
        return (bytes / 1073741824).toFixed(bytes >= 10737418240 ? 0 : 1) + ' GB';
    }

    // ---- status -----------------------------------------------------------

    async function refresh() {
        try {
            const data = await requestJson('/engines');
            const next = {};
            for (const e of data.engines || []) next[e.key] = e;
            engines = next;
            enhancer = data.enhancer || null;
            if (transcriptSeconds && data.reference_seconds) {
                transcriptSeconds.textContent = Math.round(data.reference_seconds);
                for (const el of document.querySelectorAll('.sample-seconds')) {
                    el.textContent = Math.round(data.reference_seconds);
                }
            }
            if (!engines[selected]) selected = 'echo';
            noticeFinishedDownloads();
            render();
        } catch (e) {
            console.error('Failed to load engines:', e);
        }
        schedulePoll();
    }

    function busy() {
        const models = Object.values(engines).map((e) => e.model).filter(Boolean);
        if (enhancer && enhancer.model) models.push(enhancer.model);
        if (models.some((m) => m.state === 'downloading')) return true;
        return Object.values(engines).some((e) => e.server && e.server.state === 'starting');
    }

    function schedulePoll() {
        clearTimeout(pollTimer);
        if (busy()) pollTimer = setTimeout(refresh, BUSY_POLL_MS);
    }

    // When a download that was running in this tab completes, bring the engine
    // up straight away so it is usable without any further clicks or a restart.
    function noticeFinishedDownloads() {
        for (const e of Object.values(engines)) {
            if (!e.model) continue;
            const key = e.model.key;
            if (e.model.state === 'downloading') {
                wasDownloading[key] = true;
            } else if (wasDownloading[key]) {
                wasDownloading[key] = false;
                if (e.model.state === 'ready') {
                    showToast(`${e.label} downloaded`, 'success');
                    if (e.server.state === 'stopped' && e.server.can_start) startEngine(e.key);
                } else if (e.model.state === 'error') {
                    showToast(`${e.label} download failed`, 'error');
                }
            }
        }
        if (enhancer && enhancer.model) {
            const m = enhancer.model;
            if (m.state === 'downloading') {
                wasDownloading[m.key] = true;
            } else if (wasDownloading[m.key]) {
                wasDownloading[m.key] = false;
                showToast(m.state === 'ready' ? 'Tag model downloaded' : 'Tag model download failed',
                    m.state === 'ready' ? 'success' : 'error');
            }
        }
    }

    // ---- rendering --------------------------------------------------------

    // Beside the picker, and in the header where every tab can see it.
    function setBadge(text, kind) {
        const name = engineSelect.selectedOptions[0].textContent.split(' — ')[0];
        for (const [badge, label] of [[engineBadge, text], [nowEngine, `${name}: ${text}`]]) {
            badge.textContent = label;
            badge.dataset.kind = kind || '';
        }
    }

    nowEngine.addEventListener('click', () => {
        $('setup').scrollTop = 0;
        $('engineSection').scrollIntoView({ block: 'nearest' });
        engineSelect.focus();
    });

    function render() {
        engineSelect.value = selected;
        document.dispatchEvent(new CustomEvent('candy:engine'));
        const e = current();
        const remote = isRemote() && e;

        engineCard.hidden = !remote;
        renderEcho();
        renderExtraRefs();
        transcriptBox.hidden = !remote;
        enhanceRow.hidden = !(remote && e.supports_tags);
        if (enhanceNotes) enhanceNotes.hidden = enhanceRow.hidden;
        if (advEchoOnly) advEchoOnly.hidden = !!remote;
        if (advDrama) advDrama.hidden = selected !== 'drama3';
        if (takesNoteEcho) takesNoteEcho.hidden = !!remote;
        if (takesNoteRemote) takesNoteRemote.hidden = !remote;
        for (const [id, key] of [['deliveryEcho', 'echo'], ['deliveryDrama', 'drama3'],
                                 ['sampleEcho', 'echo'], ['sampleDrama', 'drama3']]) {
            const el = $(id);
            if (el) el.hidden = selected !== key;
        }
        const sampleName = $('sampleEngineName');
        if (sampleName) sampleName.textContent = selected === 'drama3' ? 'Drama 3' : 'Echo';

        if (!remote) {
            const unloaded = engines.echo && engines.echo.loaded === false;
            setBadge(unloaded ? 'loads when you generate' : 'ready', unloaded ? 'idle' : 'ready');
            return;
        }

        engineBlurb.textContent = e.blurb;
        const model = e.model;
        const server = e.server;

        // 1 · model files
        engineBar.hidden = true;
        engineDownloadBtn.hidden = true;
        engineDownloadBtn.disabled = false;
        if (model.state === 'ready') {
            engineModelState.textContent = `downloaded (${gb(model.bytes_total)})`;
        } else if (model.state === 'downloading') {
            const pct = model.bytes_total ? Math.floor((model.bytes_done / model.bytes_total) * 100) : 0;
            engineModelState.textContent = model.bytes_total
                ? `downloading… ${gb(model.bytes_done)} of ${gb(model.bytes_total)} (${pct}%)`
                : 'starting download…';
            engineBar.hidden = false;
            engineBar.setAttribute('aria-valuenow', String(pct));
            engineBarFill.style.width = pct + '%';
        } else if (model.state === 'partial' || model.state === 'error') {
            engineModelState.textContent = model.state === 'error'
                ? 'download stopped'
                : `incomplete (${gb(model.bytes_done)} on disk)`;
            engineDownloadBtn.textContent = 'Resume download';
            engineDownloadBtn.hidden = false;
        } else {
            engineModelState.textContent = `not downloaded (about ${Math.round(model.approx_gb)} GB)`;
            engineDownloadBtn.textContent = 'Download';
            engineDownloadBtn.hidden = false;
        }

        // 2 · engine server
        engineStartBtn.hidden = true;
        engineStopBtn.hidden = true;
        engineAutostart.checked = !!e.autostart;
        if (server.state === 'ready') {
            const took = server.managed && server.last_load_seconds
                ? ` · took ${server.last_load_seconds}s to load` : '';
            engineServerState.textContent = server.managed
                ? `running${took}` : 'running (started outside CandyEcho)';
            engineStopBtn.hidden = !server.managed;
        } else if (server.state === 'starting') {
            engineServerState.textContent = `loading the model… ${server.seconds_starting || 0}s`;
            engineStopBtn.hidden = false;
        } else {
            engineServerState.textContent = server.state === 'failed' ? 'failed to start' : 'stopped';
            const startable = server.can_start && model.state === 'ready';
            engineStartBtn.hidden = !startable;
            engineStartBtn.textContent = server.state === 'failed' ? 'Try again' : 'Start';
        }

        renderServerChoice(e);

        const problem = model.error || server.error;
        engineError.hidden = !problem;
        engineError.textContent = problem || '';

        engineLicense.textContent = '';
        engineLicense.append(`Weights: ${model.license}. `);
        const link = document.createElement('a');
        link.href = model.license_url;
        link.target = '_blank';
        link.rel = 'noopener';
        link.textContent = 'Model page';
        engineLicense.append(link, ` · Stored in ${model.path}`);

        if (server.state === 'ready') setBadge('running', 'ready');
        else if (server.state === 'starting') setBadge('loading…', 'busy');
        else if (model.state === 'downloading') setBadge('downloading…', 'busy');
        else if (model.state === 'ready') setBadge('starts when you generate', 'idle');
        else setBadge('needs download', 'warn');

        renderEnhancer();
    }

    // An engine may have a second server, which speaks several lines at once.
    function renderServerChoice(e) {
        const servers = e.servers || [];
        engineServerRow.hidden = servers.length < 2;
        engineServerNote.hidden = engineServerRow.hidden || !(e.parallel > 1);
        engineServerSelect.replaceChildren(...servers.map((s) => new Option(s.label, s.key)));
        engineServerSelect.value = e.server_choice || '';
        engineServerSelect.disabled = switchingServer;
        engineServerNote.textContent = `Speaks up to ${e.parallel} lines at a time. It needs its own `
            + 'one-time setup and about 70 GB of GPU memory, and takes no seed, so the same '
            + 'settings give a new take every time.';
        $('advTopKBox').hidden = !e.params.includes('top_k');
        $('advTakesCost').textContent = e.parallel > 1
            ? 'Every take is a separate request, but several are made at the same time.'
            : 'With this engine every take is a separate request, so three takes take three times as long.';
    }

    let switchingServer = false;
    engineServerSelect.addEventListener('change', async () => {
        const e = current();
        const wanted = e.servers.find((s) => s.key === engineServerSelect.value);
        switchingServer = true;
        engineServerSelect.disabled = true;
        try {
            await requestJson(`/engines/${selected}/server`, {
                method: 'PUT',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ server: wanted.key }),
            });
            showToast(`${e.label} now uses ${wanted.label.split(':')[0].toLowerCase()} speed`, 'success');
        } catch (err) {
            showToast(err.message || 'Could not switch', 'error');
        }
        switchingServer = false;
        refresh();
    });

    function renderEcho() {
        const echo = engines.echo;
        echoCard.hidden = isRemote() || !echo;
        if (!echo) return;
        const loaded = echo.loaded !== false;
        echoState.textContent = loaded ? 'loaded on the GPU' : 'unloaded (VRAM freed)';
        echoToggle.textContent = loaded ? 'Unload' : 'Load now';
    }

    // ---- extra reference clips (engines that accept several) ---------------

    function savedExtras() {
        try {
            return JSON.parse(localStorage.getItem(EXTRA_REFS_KEY) || '{}') || {};
        } catch (e) {
            return {};
        }
    }

    function extrasFor(voice) {
        const list = savedExtras()[voice];
        return Array.isArray(list) ? list : [];
    }

    function setExtrasFor(voice, list) {
        const all = savedExtras();
        if (list.length) all[voice] = list;
        else delete all[voice];
        localStorage.setItem(EXTRA_REFS_KEY, JSON.stringify(all));
    }

    let extraRefsVoice = null;      // voice the picker was built for
    let extraRefsNames = [];        // every voice in the library
    const MATCHES_SHOWN = 8;

    // Selected clips are chips; everything else stays out of sight until it is
    // searched for, so the box is the same size with ten voices or a thousand.
    function extraRefsLimit() {
        const e = current();
        return (isRemote() && e) ? (e.max_extra_references || 0) : 0;
    }

    function chosenExtras(voice) {
        return extrasFor(voice).filter((n) => extraRefsNames.includes(n) && n !== voice);
    }

    // Recordings of one speaker are usually named alike ("mina", "mina 2",
    // "mina_angry"), so those are offered before anything is typed.
    function nameStem(name) {
        return name.toLowerCase().replace(/[\s._-]*(\(?\d+\)?|v\d+)$/, '').split(/[\s._-]+/)[0];
    }

    function extraRefCandidates(voice, query) {
        const chosen = chosenExtras(voice);
        const pool = extraRefsNames.filter((n) => n !== voice && !chosen.includes(n));
        const q = query.trim().toLowerCase();
        if (q) {
            const starts = pool.filter((n) => n.toLowerCase().startsWith(q));
            const inside = pool.filter((n) => !n.toLowerCase().startsWith(q)
                && (n.toLowerCase().includes(q) || (characterOf[n] || '').toLowerCase().includes(q)));
            return { names: starts.concat(inside), suggested: false };
        }
        // Clips filed under the same character are the surest guess.
        const siblings = characterOf[voice] ? alpha(pool.filter((n) => characterOf[n] === characterOf[voice])) : [];
        if (siblings.length) return { names: siblings, suggested: true };
        const stem = nameStem(voice);
        const alike = stem.length >= 3 ? pool.filter((n) => nameStem(n) === stem) : [];
        return { names: alike, suggested: true };
    }

    function addExtraRef(voice, name) {
        const now = chosenExtras(voice);
        if (now.includes(name) || now.length >= extraRefsLimit()) return;
        setExtrasFor(voice, now.concat(name));
        extraRefsSearch.value = '';
        renderExtraRefs();
    }

    function renderExtraMatches(voice) {
        const limit = extraRefsLimit();
        const full = chosenExtras(voice).length >= limit;
        const { names, suggested } = extraRefCandidates(voice, extraRefsSearch.value);
        extraRefsMatches.textContent = '';
        extraRefsMatches.hidden = full || (!names.length && suggested);
        if (extraRefsMatches.hidden) return;
        if (!names.length) {
            extraRefsMatches.textContent = 'No clip with that name.';
            return;
        }
        if (suggested) {
            const hint = document.createElement('span');
            hint.className = 'extra-refs-hint';
            hint.textContent = characterOf[voice] ? `More of ${characterOf[voice]}:` : 'Named alike:';
            extraRefsMatches.appendChild(hint);
        }
        for (const name of names.slice(0, MATCHES_SHOWN)) {
            const btn = document.createElement('button');
            btn.type = 'button';
            btn.className = 'extra-ref-match';
            btn.textContent = '+ ' + name;
            btn.title = 'Add ' + name;
            btn.addEventListener('click', () => addExtraRef(voice, name));
            extraRefsMatches.appendChild(btn);
        }
        if (names.length > MATCHES_SHOWN) {
            const more = document.createElement('span');
            more.className = 'extra-refs-hint';
            more.textContent = `…and ${names.length - MATCHES_SHOWN} more. Keep typing to narrow it down.`;
            extraRefsMatches.appendChild(more);
        }
    }

    function renderExtraRefs() {
        const limit = extraRefsLimit();
        const voice = activeVoice();
        extraRefsBox.hidden = !(limit > 0 && voice);
        if (extraRefsBox.hidden) return;

        const chosen = chosenExtras(voice);
        const others = extraRefsNames.filter((n) => n !== voice);
        extraRefsList.textContent = '';
        for (const name of chosen) {
            const chip = document.createElement('span');
            chip.className = 'extra-ref-chip';
            const text = document.createElement('span');
            text.textContent = name;
            const remove = document.createElement('button');
            remove.type = 'button';
            remove.className = 'extra-ref-remove';
            setIcon(remove, 'close');
            remove.title = 'Remove ' + name;
            remove.setAttribute('aria-label', 'Remove ' + name);
            remove.addEventListener('click', () => {
                setExtrasFor(voice, chosenExtras(voice).filter((n) => n !== name));
                renderExtraRefs();
            });
            chip.append(text, remove);
            extraRefsList.appendChild(chip);
        }
        extraRefsList.hidden = !chosen.length;
        extraRefsClear.hidden = chosen.length < 2;

        const full = chosen.length >= limit;
        extraRefsSearch.disabled = full || !others.length;
        extraRefsSearch.placeholder = !others.length
            ? 'No other clips in the voice library yet'
            : full ? `That is the most this engine takes (${limit})`
                : `Type to find a clip to add (${others.length - chosen.length} available)…`;
        renderExtraMatches(voice);

        if (!others.length) {
            extraRefsNote.textContent = 'Add more recordings of this speaker to the voice library to use them here.';
        } else {
            extraRefsNote.textContent = chosen.length
                ? `${chosen.length} extra clip${chosen.length === 1 ? '' : 's'} selected (up to ${limit}).`
                : `None selected. Up to ${limit}.`;
        }
        auditionBtn.disabled = auditionRunning || chosen.length === 0;
        if (!auditionRunning && !chosen.length) {
            auditionState.textContent = 'Add at least one extra clip to compare.';
        } else if (!auditionRunning && auditionState.textContent.startsWith('Add at least')) {
            auditionState.textContent = '';
        }
        extraRefsVoice = voice;
    }

    if (extraRefsSearch) {
        extraRefsSearch.addEventListener('input', () => renderExtraMatches(activeVoice()));
        extraRefsSearch.addEventListener('keydown', (ev) => {
            if (ev.key !== 'Enter') return;
            ev.preventDefault();        // never submit the generate form
            const voice = activeVoice();
            const { names } = extraRefCandidates(voice, extraRefsSearch.value);
            if (extraRefsSearch.value.trim() && names.length) addExtraRef(voice, names[0]);
        });
        extraRefsClear.addEventListener('click', () => {
            setExtrasFor(activeVoice(), []);
            renderExtraRefs();
        });
    }

    // ---- audition: which clips clone this speaker best ----------------------

    const AUDITION_MAX = 6;
    let auditionRunning = false;

    function auditionRow(trial) {
        const row = document.createElement('div');
        row.className = 'audition-row';
        row.dataset.score = String(trial.score);

        const pct = (trial.score * 100).toFixed(1);
        const label = document.createElement('span');
        label.className = 'audition-label';
        label.textContent = trial.label;
        label.title = trial.voices.join(' + ');

        const score = document.createElement('span');
        score.className = 'audition-score';
        score.textContent = `${pct}%`;
        score.title = `Voice match, averaged over ${trial.takes.length} take(s): ` +
            trial.takes.map((t) => (t * 100).toFixed(1) + '%').join(', ');

        const play = document.createElement('button');
        play.type = 'button';
        play.className = 'mini-btn icon-only';
        setIcon(play, 'play');
        play.title = 'Play the best take of this trial';
        const player = new Audio(`data:audio/wav;base64,${trial.audio}`);
        auditionPlayers.push(player);
        player.addEventListener('ended', () => { setIcon(play, 'play'); });
        play.addEventListener('click', () => {
            if (!player.paused) { player.pause(); setIcon(play, 'play'); return; }
            player.currentTime = 0;
            player.play().catch(() => {});
            setIcon(play, 'pause');
        });

        const use = document.createElement('button');
        use.type = 'button';
        use.className = 'mini-btn';
        use.textContent = 'Use this set';
        use.title = 'Select these clips as the voice and its extra references';
        use.addEventListener('click', () => {
            const [main, ...rest] = trial.voices;
            setExtrasFor(main, rest);
            if (typeof window.selectVoice === 'function') window.selectVoice(main);
            renderExtraRefs();
            showToast(`Using ${trial.label.toLowerCase()}`, 'success');
        });

        row.append(label, score, play, use);
        return row;
    }

    // Audition results are a scratch pad: useful until a clip set is chosen,
    // clutter afterwards. Each row also holds its take's audio in memory.
    function clearAudition() {
        if (auditionRunning) return;
        for (const player of auditionPlayers) {
            player.pause();
            player.removeAttribute('src');
        }
        auditionPlayers = [];
        auditionResults.textContent = '';
        auditionResults.hidden = true;
        auditionClear.hidden = true;
        if (/^(Done|Audition failed)/.test(auditionState.textContent)) auditionState.textContent = '';
    }

    auditionClear.addEventListener('click', clearAudition);

    async function runAudition() {
        const voice = activeVoice();
        if (!voice || auditionRunning) return;
        clearAudition();
        const voices = [voice, ...extrasFor(voice).filter((n) => n !== voice && extraRefsNames.includes(n))]
            .slice(0, AUDITION_MAX);
        if (voices.length < 2) return;

        auditionRunning = true;
        auditionBtn.disabled = true;
        auditionResults.hidden = false;
        auditionResults.textContent = '';
        auditionState.textContent = 'Starting…';
        let failed = null;
        try {
            const resp = await fetch('/audition', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ engine: selected, voices }),
            });
            if (!resp.ok) {
                const data = await resp.json().catch(() => ({}));
                throw new Error(data.detail || `Server error: ${resp.status}`);
            }
            const reader = resp.body.getReader();
            const decoder = new TextDecoder();
            let buffer = '';
            for (;;) {
                const { done, value } = await reader.read();
                if (done) break;
                buffer += decoder.decode(value, { stream: true });
                const lines = buffer.split('\n');
                buffer = lines.pop();
                for (const line of lines) {
                    if (!line.startsWith('data: ')) continue;
                    const data = JSON.parse(line.slice(6));
                    if (data.type === 'status') {
                        auditionState.textContent = data.message;
                    } else if (data.type === 'trial') {
                        auditionResults.appendChild(auditionRow(data));
                    } else if (data.type === 'complete') {
                        // Best first, and mark the winner.
                        const rows = Array.from(auditionResults.querySelectorAll('.audition-row'));
                        rows.sort((a, b) => parseFloat(b.dataset.score) - parseFloat(a.dataset.score));
                        for (const r of rows) auditionResults.appendChild(r);
                        if (rows[0]) rows[0].classList.add('best');
                        const note = document.createElement('p');
                        note.className = 'adv-hint';
                        note.textContent = 'Scores are an automatic measure of how close each result sounds ' +
                            'to the speaker across all the clips. Differences under about one point are ' +
                            'noise, so listen before deciding.';
                        auditionResults.appendChild(note);
                    } else if (data.type === 'error') {
                        failed = data.message;
                    }
                }
            }
        } catch (e) {
            failed = e.message;
        }
        auditionRunning = false;
        auditionState.textContent = failed ? `Audition failed: ${failed}` : 'Done. Best match is at the top.';
        auditionClear.hidden = !auditionResults.querySelector('.audition-row');
        renderExtraRefs();
        loadTranscript(true);
    }
    auditionBtn.addEventListener('click', runAudition);

    async function loadVoiceNames() {
        try {
            const data = await requestJson('/voices');
            extraRefsNames = (data.voices || []).map((v) => (typeof v === 'string' ? v : v.name));
        } catch (e) {
            extraRefsNames = [];
        }
        renderExtraRefs();
    }

    function renderEnhancer() {
        if (!enhancer || enhanceRow.hidden) return;
        const m = enhancer.model;
        enhancerDownload.hidden = true;
        // Offered only while the model is actually sitting in VRAM.
        enhancerUnload.hidden = !(enhancer.loaded && enhancer.can_unload);
        enhancerUnload.title = 'Take the tag model out of VRAM now. It loads again the next time you add tags.'
            + (enhancer.idle_minutes ? ` It also unloads by itself after ${enhancer.idle_minutes} minutes unused.` : '');
        enhanceBtn.disabled = false;
        if (!m) return;                       // external endpoint: nothing to download
        if (m.state === 'ready') return;
        enhanceBtn.disabled = true;
        if (m.state === 'downloading') {
            const pct = m.bytes_total ? Math.floor((m.bytes_done / m.bytes_total) * 100) : 0;
            enhanceState.textContent = `Downloading tag model… ${pct}%`;
        } else {
            enhancerDownload.hidden = false;
            enhancerDownload.textContent = m.state === 'missing'
                ? `Download tag model (about ${Math.round(m.approx_gb)} GB)`
                : 'Resume tag model download';
            enhanceState.textContent = m.error || 'Needs a one-time download.';
        }
    }

    // ---- actions ----------------------------------------------------------

    async function downloadModel(key) {
        try {
            await requestJson(`/models/${encodeURIComponent(key)}/download`, { method: 'POST' });
            wasDownloading[key] = true;
        } catch (e) {
            showToast(e.message, 'error');
        }
        refresh();
    }

    async function startEngine(key) {
        try {
            await requestJson(`/engines/${encodeURIComponent(key)}/start`, { method: 'POST' });
        } catch (e) {
            showToast(e.message, 'error');
        }
        refresh();
    }

    async function stopEngine(key) {
        try {
            await requestJson(`/engines/${encodeURIComponent(key)}/stop`, { method: 'POST' });
        } catch (e) {
            showToast(e.message, 'error');
        }
        refresh();
    }

    engineSelect.addEventListener('change', () => {
        selected = engineSelect.value;
        localStorage.setItem(ENGINE_KEY, selected);
        render();
        refresh();
        loadTranscript(true);
        loadVoiceNames();
    });
    engineRefresh.addEventListener('click', async () => {
        engineRefresh.disabled = true;
        await refresh();
        engineRefresh.disabled = false;
    });
    echoToggle.addEventListener('click', async () => {
        const loaded = !engines.echo || engines.echo.loaded !== false;
        echoToggle.disabled = true;
        echoState.textContent = loaded ? 'unloading…' : 'loading…';
        try {
            await requestJson(loaded ? '/engines/echo/unload' : '/engines/echo/load', { method: 'POST' });
        } catch (e) {
            showToast(e.message, 'error');
        }
        echoToggle.disabled = false;
        refresh();
    });
    engineDownloadBtn.addEventListener('click', () => {
        const e = current();
        if (!e) return;
        engineDownloadBtn.disabled = true;
        downloadModel(e.model.key);
    });
    engineAutostart.addEventListener('change', async () => {
        if (!current()) return;
        try {
            await requestJson(`/engines/${encodeURIComponent(selected)}/autostart`, {
                method: 'PUT',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ enabled: engineAutostart.checked }),
            });
        } catch (e) {
            showToast(e.message, 'error');
        }
        refresh();
    });
    engineStartBtn.addEventListener('click', () => { if (current()) startEngine(selected); });
    engineStopBtn.addEventListener('click', () => { if (current()) stopEngine(selected); });
    enhancerDownload.addEventListener('click', () => {
        enhancerDownload.hidden = true;
        downloadModel('enhancer');
    });

    // ---- reference transcript ---------------------------------------------

    function activeVoice() {
        return document.body.dataset.voice || null;
    }

    async function loadTranscript(force) {
        const voice = activeVoice();
        if (!isRemote() || !voice) return;
        if (!force && voice === transcriptVoice) return;
        transcriptVoice = voice;
        voiceTranscript.value = '';
        transcriptSaved = '';
        transcriptState.textContent = '';
        try {
            const data = await requestJson(`/voices/${encodeURIComponent(voice)}/transcript`);
            if (voice !== transcriptVoice) return;      // selection moved on
            transcriptSaved = data.transcript || '';
            voiceTranscript.value = transcriptSaved;
            transcriptState.textContent = transcriptSaved ? '' : 'Not transcribed yet.';
        } catch (e) {
            transcriptState.textContent = e.message;
        }
    }

    async function saveTranscript(quiet) {
        const voice = transcriptVoice;
        const text = voiceTranscript.value.trim();
        if (!voice || text === transcriptSaved) return;
        try {
            const data = await requestJson(`/voices/${encodeURIComponent(voice)}/transcript`, {
                method: 'PUT',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ text }),
            });
            transcriptSaved = data.transcript || '';
            if (!quiet) transcriptState.textContent = 'Saved.';
        } catch (e) {
            transcriptState.textContent = e.message;
        }
    }

    transcriptSave.addEventListener('click', () => saveTranscript(false));
    voiceTranscript.addEventListener('change', () => saveTranscript(true));
    transcriptAuto.addEventListener('click', async () => {
        const voice = transcriptVoice || activeVoice();
        if (!voice) return;
        transcriptAuto.disabled = true;
        transcriptState.textContent = 'Listening… (the first run downloads a speech-recognition model)';
        try {
            const data = await requestJson(`/voices/${encodeURIComponent(voice)}/transcribe`, { method: 'POST' });
            if (voice === transcriptVoice) {
                transcriptSaved = data.transcript || '';
                voiceTranscript.value = transcriptSaved;
                transcriptState.textContent = 'Transcribed. Check it against the clip and fix any mistakes.';
            }
        } catch (e) {
            transcriptState.textContent = e.message;
        }
        transcriptAuto.disabled = false;
    });
    document.addEventListener('candy:voice', () => {
        loadTranscript(false);
        if (isRemote() && activeVoice() !== extraRefsVoice) loadVoiceNames();
    });

    // Clips were added, removed or sorted differently.
    document.addEventListener('candy:library', () => {
        extraRefsNames = [...voices];
        renderExtraRefs();
    });

    // ---- tag enhancer -----------------------------------------------------

    // Tagged text (null if nothing changed) and a sentence on what was done.
    async function requestTags(text) {
        const data = await requestJson('/enhance-text', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ text, guidance: guidanceText() }),
        });
        const parts = [];
        if (data.enhanced > 0) parts.push(`Added ${data.tags_added} tag${data.tags_added === 1 ? '' : 's'}.`);
        if (data.unchanged > 0) {
            parts.push(`${data.unchanged} passage${data.unchanged === 1 ? ' was' : 's were'} left as written.`);
        }
        return {
            text: data.enhanced > 0 ? data.text : null,
            summary: parts.join(' ') || 'Nothing to tag.',
            notes: (data.notes || []).join('\n'),
        };
    }

    enhanceBtn.addEventListener('click', async () => {
        const text = textArea.value;
        if (!text.trim()) {
            enhanceState.textContent = 'Write something first.';
            return;
        }
        enhanceBtn.disabled = true;
        enhanceState.textContent = 'Writing directions… (the first run loads the language model)';
        try {
            const result = await requestTags(text);
            if (result.text !== null) {
                textBeforeEnhance = text;
                textArea.value = result.text;
                enhanceUndo.hidden = false;
            }
            enhanceState.textContent = result.summary;
            enhanceState.title = result.notes;
        } catch (e) {
            enhanceState.textContent = e.message;
        }
        enhanceBtn.disabled = false;
        refresh();          // the model is loaded now: show the unload button
    });

    // The user's own notes on how to tag, kept between visits.
    function guidanceText() {
        return enhanceGuidance ? enhanceGuidance.value.trim() : '';
    }

    function guidanceChanged() {
        const text = guidanceText();
        try {
            if (text) localStorage.setItem(GUIDANCE_KEY, enhanceGuidance.value);
            else localStorage.removeItem(GUIDANCE_KEY);
        } catch (e) { /* private browsing: notes just are not remembered */ }
        enhanceNotesFlag.textContent = text ? '· in use' : '';
        enhanceGuidanceCount.textContent = text ? `${enhanceGuidance.value.length} / ${enhanceGuidance.maxLength}` : '';
    }

    if (enhanceGuidance) {
        try {
            enhanceGuidance.value = localStorage.getItem(GUIDANCE_KEY) || '';
        } catch (e) { /* ignore */ }
        guidanceChanged();
        enhanceGuidance.addEventListener('input', guidanceChanged);
        for (const chip of enhanceNotes.querySelectorAll('[data-note]')) {
            chip.addEventListener('click', () => {
                const current = enhanceGuidance.value.trim();
                const room = enhanceGuidance.maxLength - current.length - 1;
                if (chip.dataset.note.length > room) return;
                enhanceGuidance.value = (current ? current + '\n' : '') + chip.dataset.note;
                guidanceChanged();
                enhanceGuidance.focus();
            });
        }
        $('enhanceGuidanceClear').addEventListener('click', () => {
            enhanceGuidance.value = '';
            guidanceChanged();
        });
    }

    enhancerUnload.addEventListener('click', async () => {
        enhancerUnload.disabled = true;
        try {
            await requestJson('/enhancer/unload', { method: 'POST' });
            enhanceState.textContent = 'Tag model unloaded.';
        } catch (e) {
            showToast(e.message, 'error');
        }
        enhancerUnload.disabled = false;
        refresh();
    });
    enhanceUndo.addEventListener('click', () => {
        if (textBeforeEnhance !== null) textArea.value = textBeforeEnhance;
        textBeforeEnhance = null;
        enhanceUndo.hidden = true;
        enhanceState.textContent = 'Tags removed.';
    });

    // ---- per-engine controls ----------------------------------------------

    function bindOutput(input, outputId, digits) {
        const out = $(outputId);
        if (!input || !out) return;
        const sync = () => { out.textContent = parseFloat(input.value).toFixed(digits); };
        input.addEventListener('input', sync);
        sync();
    }
    bindOutput(advTemperature, 'advTemperatureVal', 2);
    bindOutput(advTopP, 'advTopPVal', 2);
    bindOutput(advTopK, 'advTopKVal', 0);

    // ---- hooks for the other panels ---------------------------------------

    window.CandyEngines = {
        // A reason generation cannot start, or null when it can.
        blockedReason() {
            if (!isRemote()) return null;
            const e = current();
            if (!e) return 'That engine is not available.';
            if (e.server.state === 'ready') return null;
            if (e.model.state === 'downloading') return `${e.label} is still downloading.`;
            if (e.model.state !== 'ready') {
                return `${e.label} is not downloaded yet. Press Download in the Engine section.`;
            }
            return null;    // downloaded: the server is started on demand
        },
        // Flush an edited transcript so the run uses what is on screen.
        async beforeGenerate() {
            // Starting a real run means the audition has served its purpose.
            clearAudition();
            if (isRemote()) await saveTranscript(true);
        },
        // A run may have transcribed the reference or started the server.
        afterGenerate() {
            if (isRemote()) loadTranscript(true);
            refresh();
        },
        payload() {
            if (!isRemote()) return { engine: 'echo' };
            const p = { engine: selected };
            if (selected === 'drama3') {
                if (advTemperature) p.temperature = parseFloat(advTemperature.value);
                if (advTopP) p.top_p = parseFloat(advTopP.value);
                if (advTopK) p.top_k = parseInt(advTopK.value, 10);
            }
            const e = current();
            const voice = activeVoice();
            if (e && e.max_extra_references > 0 && voice) {
                const extras = extrasFor(voice)
                    .filter((n) => n !== voice && extraRefsNames.includes(n))
                    .slice(0, e.max_extra_references);
                if (extras.length) p.extra_voices = extras;
            }
            return p;
        },
        // Select a voice made of several clips, with the engine it was made for.
        useVoices(engineKey, [main, ...rest]) {
            if (engines[engineKey] && engineSelect.value !== engineKey) {
                engineSelect.value = engineKey;
                engineSelect.dispatchEvent(new Event('change'));
            }
            extraRefsNames = [...new Set([...extraRefsNames, main, ...rest])];
            setExtrasFor(main, rest);
            window.selectVoice(main);
            renderExtraRefs();
        },
        supportsTags() {
            const e = current();
            return !!(isRemote() && e && e.supports_tags);
        },
        // For chapter scripts: same model and tagging notes as the text box.
        async enhance(text) {
            const result = await requestTags(text);
            refresh();
            return result;
        },
        refresh,
    };

    render();
    refresh();
    loadVoiceNames();
})();
