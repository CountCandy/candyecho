// The clip finder: upload recordings, follow the search, pick a winner by ear.
(function () {
    'use strict';

    const $ = (id) => document.getElementById(id);
    const list = $('clipSearches');
    const results = $('clipResults');
    const POLL_MS = 3000;
    const LETTERS = 'ABCDEFGH';

    let files = [];             // chosen but not uploaded yet
    let search = null;          // the one on screen, from GET /clip-finder/{id}
    let shown = '';             // what the results were last drawn from
    let playing = null;         // { audio, button }

    const url = (rest = '') => `/clip-finder/${encodeURIComponent(search.id)}${rest}`;
    const post = (path, body) => requestJson(path, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body || {}),
    });

    function element(tag, className, text) {
        const node = document.createElement(tag);
        if (className) node.className = className;
        if (text !== undefined) node.textContent = text;
        return node;
    }

    function button(text, action, className = 'mini-btn') {
        const node = element('button', className, text);
        node.type = 'button';
        node.addEventListener('click', async () => {
            node.disabled = true;
            try {
                await action(node);
            } catch (error) {
                showToast(error.message, 'error');
            }
            node.disabled = false;
        });
        return node;
    }

    // One thing plays at a time, so options can be compared back to back.
    function playButton(label, source, className) {
        return button(label, async (node) => {
            const same = playing && playing.button === node;
            if (playing) {
                playing.audio.pause();
                playing.button.classList.remove('playing');
                playing = null;
            }
            if (same) return;
            const audio = new Audio(source);
            playing = { audio, button: node };
            node.classList.add('playing');
            audio.addEventListener('ended', () => {
                node.classList.remove('playing');
                if (playing && playing.audio === audio) playing = null;
            });
            await audio.play();
        }, className);
    }

    // ---- clips from the library --------------------------------------------

    const TOO_SHORT = 4;                // seconds; the search leaves these out
    const from = $('clipFrom');
    const ticked = new Set();

    // '' while nothing is chosen, 'c<name>' for a character, 'u' unsorted, '*' for all.
    function offered() {
        const wanted = $('clipFromSearch').value.trim().toLowerCase();
        const whose = from.value;
        if (!whose) return [];
        return alpha(voices.filter((v) => (whose === '*' || (characterOf[v] || '') === (whose === 'u' ? '' : whose.slice(1)))
            && v.toLowerCase().includes(wanted)));
    }

    function fillFrom() {
        const now = from.value;
        const count = (name) => voices.filter((v) => (characterOf[v] || '') === name).length;
        const unsorted = count('');
        from.replaceChildren(
            new Option('Choose whose clips to use…', ''),
            ...characters.filter(count).map((c) => new Option(`${c} (${count(c)})`, `c${c}`)),
            ...(characters.length && unsorted ? [new Option(`Unsorted (${unsorted})`, 'u')] : []),
            new Option(`All clips (${voices.length})`, '*'),
        );
        from.value = now;
        if (!from.value) from.value = '';
    }

    function renderPicker() {
        for (const name of ticked) if (!voices.includes(name)) ticked.delete(name);
        const names = offered();
        $('clipPicker').hidden = $('clipFromSearch').hidden = !from.value;
        const rows = $('clipPickList');
        const scrolled = rows.scrollTop;
        rows.replaceChildren(...names.map((name) => {
            const row = element('label', 'clip');
            row.dataset.voice = name;
            const tick = element('input');
            tick.type = 'checkbox';
            tick.checked = ticked.has(name);
            tick.addEventListener('change', () => {
                if (tick.checked) ticked.add(name);
                else ticked.delete(name);
                countTicks();
            });
            const seconds = durations[name];
            const short = seconds != null && seconds < TOO_SHORT;
            const play = button('', () => previewVoice(name), 'mini-btn icon-only');
            play.title = 'Listen';
            setIcon(play, 'play');
            const remove = button('', () => window.CandyLibrary.remove([name]), 'mini-btn icon-only');
            remove.title = 'Delete this .wav from the library';
            setIcon(remove, 'trash');
            row.append(tick, element('span', 'clip-name', name));
            if (short) row.append(element('span', 'clip-of', `under ${TOO_SHORT} s, will be left out`));
            row.append(element('span', 'voice-duration', fmtDuration(seconds)), play, remove);
            return row;
        }));
        rows.scrollTop = scrolled;
        if (from.value && !names.length) rows.append(element('p', 'library-empty', 'No clips there.'));
        countTicks();
    }

    function countTicks() {
        const names = offered();
        const on = names.filter((name) => ticked.has(name));
        for (const row of $('clipPickList').querySelectorAll('.clip')) {
            row.classList.toggle('ticked', ticked.has(row.dataset.voice));
        }
        $('clipPickAll').checked = on.length > 0 && on.length === names.length;
        $('clipPickAll').indeterminate = on.length > 0 && on.length < names.length;
        $('clipPickCount').textContent = `${on.length} of ${names.length} ticked`;
        $('clipDropTicked').hidden = !on.length;
        // With nothing ticked, "the unticked" would be everything: not worth the risk.
        $('clipDropRest').hidden = !on.length || on.length === names.length;
    }

    // Starts with everything ticked for one character, as they are all the same speaker.
    function choose(whose, names) {
        fillFrom();
        from.value = whose === '*' ? '*' : whose ? `c${whose}` : 'u';
        $('clipFromSearch').value = '';
        ticked.clear();
        for (const name of names) ticked.add(name);
        if (characters.includes(whose)) $('clipName').value = whose;
        renderPicker();
    }

    from.addEventListener('change', () => {
        const character = from.value.startsWith('c') ? from.value.slice(1) : null;
        $('clipFromSearch').value = '';
        ticked.clear();
        if (character) {
            for (const name of offered()) ticked.add(name);
            $('clipName').value = character;
        }
        renderPicker();
    });
    $('clipFromSearch').addEventListener('input', () => {
        const names = offered();
        for (const name of ticked) if (!names.includes(name)) ticked.delete(name);
        renderPicker();
    });
    $('clipPickAll').addEventListener('change', () => {
        for (const name of offered()) ($('clipPickAll').checked ? ticked.add(name) : ticked.delete(name));
        renderPicker();
    });
    for (const [id, wanted] of [['clipDropTicked', true], ['clipDropRest', false]]) {
        $(id).addEventListener('click', async () => {
            try {
                await window.CandyLibrary.remove(offered().filter((name) => ticked.has(name) === wanted));
            } catch (error) {
                showToast(error.message, 'error');
            }
        });
    }
    document.addEventListener('candy:library', () => { fillFrom(); renderPicker(); });
    document.addEventListener('candy:preview', (event) => {
        for (const row of $('clipPickList').querySelectorAll('.clip')) {
            const on = row.dataset.voice === event.detail.voice;
            setIcon(row.querySelector('button'), on ? 'pause' : 'play');
            row.querySelector('button').classList.toggle('playing', on);
        }
    });
    window.CandyClips = { choose };

    // ---- starting a search ------------------------------------------------

    function showFiles() {
        const megabytes = files.reduce((sum, f) => sum + f.size, 0) / 1e6;
        $('clipFilesChosen').textContent = files.length
            ? `${files.length} file${files.length === 1 ? '' : 's'}, ${megabytes.toFixed(megabytes < 10 ? 1 : 0)} MB`
            : 'No recordings chosen yet.';
    }

    $('clipChoose').addEventListener('click', () => $('clipFiles').click());
    $('clipFiles').addEventListener('change', () => {
        files = [...$('clipFiles').files];
        $('clipFiles').value = '';
        if (files.length && !$('clipName').value) {
            $('clipName').value = files[0].name.replace(/\.[^.]+$/, '').slice(0, 80);
        }
        showFiles();
    });

    $('clipStart').addEventListener('click', async () => {
        const start = $('clipStart');
        const chosen = offered().filter((name) => ticked.has(name));
        if (!files.length && !chosen.length) {
            showToast('Tick some clips or choose some recordings first', 'error');
            return;
        }
        if (!$('clipName').value.trim()) {
            showToast('Give the voice a name', 'error');
            return;
        }
        const form = new FormData();
        for (const file of files) form.append('files', file);
        for (const name of chosen) form.append('voices', name);
        form.append('name', $('clipName').value.trim());
        form.append('depth', $('clipThorough').checked ? 'thorough' : 'quick');
        form.append('lines', $('clipLines').value);
        start.disabled = true;
        start.textContent = files.length ? 'Uploading…' : 'Starting…';
        try {
            search = await requestJson('/clip-finder', { method: 'POST', body: form });
            files = [];
            $('clipName').value = '';
            showFiles();
            from.value = '';
            ticked.clear();
            renderPicker();
            $('clipSearchCard').scrollIntoView({ block: 'nearest', behavior: 'smooth' });
            await loadList();
            render();
        } catch (error) {
            showToast(error.message, 'error');
        }
        start.textContent = 'Find the best clips';
        start.disabled = false;
    });

    // ---- searches ---------------------------------------------------------

    async function loadList() {
        const data = await requestJson('/clip-finder');
        $('clipLines').placeholder = data.default_lines.join('\n');
        list.textContent = '';
        list.hidden = data.searches.length < 2;
        for (const s of data.searches) {
            const option = element('option', '', `${s.name} — ${s.state}`);
            option.value = s.id;
            list.appendChild(option);
        }
        const known = search && data.searches.some((s) => s.id === search.id);
        if (!known) search = data.searches.length ? { id: data.running || data.searches[0].id } : null;
        if (search) {
            list.value = search.id;
            search = await requestJson(url());
        }
        render();
    }

    list.addEventListener('change', async () => {
        search = { id: list.value };
        search = await requestJson(url());
        render();
    });

    function summarize() {
        const f = search.found;
        const parts = [];
        const hours = search.sources.reduce((sum, s) => sum + (s.seconds || 0), 0) / 60;
        if (hours) parts.push(`${formatDuration(hours * 60)} of audio`);
        if (f.cut != null) parts.push(`${f.cut} possible clips`);
        for (const [problem, count] of Object.entries(f.problems || {})) parts.push(`${count} dropped for ${problem}`);
        if (f.other_speaker) parts.push(`${f.other_speaker} dropped for another or mixed voice`);
        if (f.unclear) parts.push(`${f.unclear} dropped for unclear speech`);
        if (search.trials) parts.push(`${search.trials} combinations auditioned`);
        return parts.join(' · ');
    }

    function render() {
        $('clipSearchCard').hidden = !search;
        $('clipStatus').hidden = !search;
        $('clipsBadge').textContent = search && search.state === 'running' ? 'running' : '';
        if (!search) {
            results.textContent = '';
            return;
        }
        const running = search.state === 'running';
        const { status } = search;
        let text = { done: 'Finished.', stopped: 'Stopped.', failed: `Stopped: ${search.error}` }[search.state];
        if (running) {
            text = status.stopping ? 'Stopping…' : `${status.message}…`;
            if (!status.stopping && status.eta_seconds) text += ` about ${formatDuration(status.eta_seconds)} left`;
        }
        $('clipState').textContent = `${search.name}: ${text}`;
        $('clipSummary').textContent = summarize();
        $('clipTrack').hidden = !running;
        $('clipFill').style.width = `${(status.progress || 0) * 100}%`;
        $('clipStop').hidden = !running;
        $('clipResume').hidden = running || search.state === 'done';
        $('clipDelete').hidden = running;

        // Redraw results only when they change, or a poll would cut off playback.
        const signature = JSON.stringify([search.id, search.state, search.finalists, search.choice, running ? 0 : search.clips]);
        if (signature === shown) return;
        shown = signature;
        results.textContent = '';
        if (running) return;
        if (search.finalists.length) results.append(blindTest());
        if (search.clips.some((c) => c.transcript)) results.append(clipList());
        if (search.sources.some((s) => s.voice && s.problem)) results.append(leftOut());
    }

    // ---- the blind test ---------------------------------------------------

    function blindTest() {
        const box = element('div', 'blind-test');
        const options = search.finalists;
        const chosen = options.find((f) => f.key === search.choice);
        box.append(element('h4', '', chosen ? 'The finalists' : 'Which one sounds best?'));
        if (!chosen) {
            box.append(element('p', 'muted', 'The same lines, spoken from the best sets of clips. The order is random and the scores stay hidden until you choose, so trust your ears.'));
        }
        search.lines.forEach((line, i) => {
            const row = element('div', 'blind-line');
            row.append(element('span', 'blind-text', line));
            options.forEach((option, n) => row.append(
                playButton(LETTERS[n], url(`/takes/${option.samples[i]}`), 'mini-btn blind-play')
            ));
            box.append(row);
        });

        if (!chosen) {
            const pick = element('p', 'book-actions');
            pick.append(element('span', 'muted', 'My favourite:'));
            options.forEach((option, n) => pick.append(button(LETTERS[n], async () => {
                search = await post(url('/choice'), { key: option.key });
                render();
            })));
            box.append(pick);
            return box;
        }

        const best = Math.max(...options.map((f) => f.score));
        const table = element('table', 'delivery-table');
        const head = element('tr');
        for (const title of ['', 'Made from', 'Voice match', 'Wrong words']) head.append(element('th', '', title));
        table.append(head);
        options.forEach((option, n) => {
            const row = element('tr', option === chosen ? 'chosen' : '');
            row.append(
                element('td', '', `${LETTERS[n]}${option === chosen ? ' (yours)' : ''}${option.score === best ? ' (best measured)' : ''}`),
                element('td', '', madeFrom(option.clips)),
                element('td', '', `${(option.voice_match * 100).toFixed(1)}%`),
                element('td', '', `${Math.min(100, option.word_error * 100).toFixed(1)}%`),
            );
            table.append(row);
        });
        box.append(table);
        box.append(saveRow(() => chosen.clips, `Save ${LETTERS[options.indexOf(chosen)]} as a voice${inLibrary(chosen.clips) ? ' set' : ''}`));
        const again = element('p', 'book-actions');
        again.append(element('span', 'muted', 'Changed your mind?'));
        options.forEach((option, n) => {
            if (option !== chosen) again.append(button(`Choose ${LETTERS[n]}`, async () => {
                search = await post(url('/choice'), { key: option.key });
                render();
            }));
        });
        box.append(again);
        return box;
    }

    // Library clips that were no use, with the reason, so they can be cleared out.
    function leftOut() {
        const all = search.sources.filter((s) => s.voice && s.problem);
        const box = element('details', 'clip-list fold');
        box.append(element('summary', '', `${all.length} library clip${all.length === 1 ? '' : 's'} left out`));
        for (const { voice, problem } of all) {
            const row = element('div', 'clip-row');
            row.append(element('span', 'job-chunk-text', voice), element('span', 'chapter-state', problem));
            if (voices.includes(voice)) {
                const play = playButton('', `/voices/${encodeURIComponent(voice)}/audio`, 'mini-btn icon-only');
                play.title = 'Listen';
                setIcon(play, 'play');
                const remove = button('', async () => {
                    if (await window.CandyLibrary.remove([voice])) remove.replaceWith('deleted');
                }, 'mini-btn icon-only');
                remove.title = 'Delete this .wav from the library';
                setIcon(remove, 'trash');
                row.append(play, remove);
            } else row.append('deleted');
            box.append(row);
        }
        return box;
    }

    // Clips that are in the library already become a voice set instead of copies.
    const inLibrary = (ids) => ids.every((id) => {
        const clip = search.clips.find((c) => c.id === id);
        return clip && clip.voice && voices.includes(clip.voice);
    });

    function madeFrom(ids) {
        if (inLibrary(ids)) return ids.map((id) => search.clips.find((c) => c.id === id).voice).join(' + ');
        return ids.length === 1 ? '1 clip' : `${ids.length} clips together`;
    }

    function saveRow(clipIds, label) {
        const row = element('p', 'book-actions');
        const name = element('input', 'chapter-title clip-save-name');
        name.type = 'text';
        name.value = search.name;
        name.maxLength = 80;
        name.setAttribute('aria-label', 'Name of the new voice');
        const save = button(label, async () => {
            const clips = clipIds();
            if (!clips.length) throw new Error('Tick at least one clip');
            const { voices: made, voice_set: set } = await post(url('/save'), { name: name.value.trim(), clips });
            made.forEach(addVoice);
            if (set) await window.CandyCast.reload();
            if (window.CandyEngines) window.CandyEngines.useVoices(search.engine, made);
            if (set) {
                showToast(`Voice set '${name.value.trim()}' is saved and in the side column. Give it to chapters on the Books tab`, 'success');
                return;
            }
            showToast(`'${made[0]}' is saved and selected${made.length > 1 ? `, with ${made.length - 1} extra clip${made.length > 2 ? 's' : ''}` : ''}`, 'success');
        });
        setIcon(save, 'save');
        row.append(name, save);
        return row;
    }

    // ---- every clip -------------------------------------------------------

    function clipList() {
        const box = element('details', 'clip-list fold');
        box.append(element('summary', '', `The best ${search.clips.length} clips`));
        const ticked = new Set();
        for (const clip of search.clips) {
            if (!clip.transcript) continue;
            const row = element('div', 'clip-row');
            const tick = element('input');
            tick.type = 'checkbox';
            tick.setAttribute('aria-label', `Choose clip ${clip.id}`);
            tick.addEventListener('change', () => (tick.checked ? ticked.add(clip.id) : ticked.delete(clip.id)));
            const text = element('span', 'job-chunk-text', clip.voice ? `${clip.voice}: ${clip.transcript}` : clip.transcript);
            text.title = `${clip.source}, ${formatTime(clip.start)}\n\n${clip.transcript}`;
            const facts = element('span', 'chapter-state', `${clip.seconds.toFixed(0)} s · recording ${(clip.score * 100).toFixed(0)}`
                // Not before the blind test: it would give the options away.
                + (clip.solo != null && (search.choice || !search.finalists.length) ? ` · clone ${(clip.solo * 100).toFixed(1)}` : ''));
            facts.title = 'Recording: how clean the clip is, out of 100. Clone: how the engine did with it alone.';
            const play = playButton('', url(`/clips/${clip.id}/audio`), 'mini-btn icon-only');
            play.title = 'Play this clip';
            setIcon(play, 'play');
            row.append(tick, play, text, facts);
            box.append(row);
        }
        box.append(saveRow(() => [...ticked], 'Save ticked clips as a voice'));
        return box;
    }

    // ---- controls and polling ---------------------------------------------

    async function act(path) {
        search = await post(url(path));
        render();
    }
    for (const [id, action] of [
        ['clipStop', () => act('/stop')],
        ['clipResume', () => act('/resume')],
        ['clipDelete', async () => {
            if (!window.confirm(`Delete the search "${search.name}" and its copy of your recordings? Voices you saved are kept.`)) return;
            await requestJson(url(), { method: 'DELETE' });
            search = null;
            await loadList();
        }],
    ]) {
        $(id).addEventListener('click', () => action().catch((error) => showToast(error.message, 'error')));
    }

    setInterval(async () => {
        if (document.hidden || !search || search.state !== 'running') return;
        const id = search.id;
        try {
            const next = await requestJson(url());
            if (!search || search.id !== id) return;
            search = next;
            render();
            if (next.state !== 'running') {
                await loadList();
                if (next.state === 'done') showToast(`The clip finder is done with '${next.name}'`, 'success');
            }
        } catch (error) { /* the next poll will tell */ }
    }, POLL_MS);

    showFiles();
    loadList()
        .catch((error) => console.error('Could not load clip searches:', error));
})();
