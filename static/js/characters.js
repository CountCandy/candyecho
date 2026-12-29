// The Characters tab: the voice library sorted by who is speaking. Sorting is a label
// kept by the server; the files themselves stay where they are.
(function () {
    'use strict';

    const $ = (id) => document.getElementById(id);
    const EVERYTHING = '*';
    const DRAGGED = 'text/x-candy-clips';
    const SET_LIMIT = 9;                // a main clip and the eight more that Drama 3 takes

    let open = EVERYTHING;              // character on show; '' is the unsorted clips
    const ticked = new Set();
    let lastTicked = null;              // for ticking a stretch with Shift
    let uploading = null;               // { stopped }

    const send = (url, method, body) => requestJson(url, {
        method,
        headers: body ? { 'Content-Type': 'application/json' } : {},
        body: body && JSON.stringify(body),
    });
    const plural = (n, word) => `${n} ${word}${n === 1 ? '' : 's'}`;
    const attempt = (action) => async (...args) => {
        try {
            await action(...args);
        } catch (error) {
            showToast(error.message, 'error');
        }
    };

    const clipsOf = (character) => voices.filter((v) => character === EVERYTHING || (characterOf[v] || '') === character);

    function shown() {
        const wanted = $('clipsSearch').value.trim().toLowerCase();
        return alpha(clipsOf(open).filter((v) => v.toLowerCase().includes(wanted)));
    }

    // ---- drawing ----------------------------------------------------------

    function render() {
        if ($('tab-characters').hidden) return;
        if (open && open !== EVERYTHING && !characters.includes(open)) open = EVERYTHING;
        for (const name of ticked) if (!voices.includes(name)) ticked.delete(name);

        const entries = [[EVERYTHING, 'All clips', 'archive'], ...characters.map((c) => [c, c, 'folder'])];
        if (clipsOf('').length && characters.length) entries.push(['', 'Unsorted', 'help']);
        const scrolled = $('characterList').scrollTop;
        $('characterList').replaceChildren(...entries.map(([key, label, icon]) => makeCharacter(key, label, icon)));
        $('characterList').scrollTop = scrolled;

        const real = open && open !== EVERYTHING;
        $('characterName').textContent = real ? open : open === '' ? 'Unsorted' : 'All clips';
        $('characterRename').hidden = $('characterDelete').hidden = !real;
        renderClips();
    }

    function makeCharacter(key, label, icon) {
        const item = document.createElement('button');
        item.type = 'button';
        item.className = 'character-item';
        item.dataset.icon = icon;
        item.title = label;
        item.setAttribute('aria-pressed', String(key === open));
        const name = document.createElement('span');
        name.textContent = label;
        const count = document.createElement('small');
        count.textContent = clipsOf(key).length;
        item.append(name, count);
        item.addEventListener('click', () => {
            open = key;
            ticked.clear();
            lastTicked = null;
            $('clipsSearch').value = '';
            render();
        });
        if (key !== EVERYTHING) acceptDrops(item, key);
        return item;
    }

    function renderClips() {
        const names = shown();
        const list = $('clipsList');
        const scrolled = list.scrollTop;
        list.replaceChildren(...names.map((name) => makeClip(name, names)));
        list.scrollTop = scrolled;
        if (!names.length) {
            const empty = document.createElement('p');
            empty.className = 'library-empty';
            empty.textContent = $('clipsSearch').value.trim() ? 'No clip has that in its name.'
                : open === EVERYTHING ? 'No clips yet. Drop a folder of .wav files here.'
                    : 'No clips here yet. Drop .wav files here, or drag clips from another character.';
            list.append(empty);
        }
        renderTicks();
        showPlaying();
    }

    function makeClip(name, names) {
        const row = document.createElement('div');
        row.className = 'clip';
        row.dataset.voice = name;
        row.draggable = true;

        const tick = document.createElement('input');
        tick.type = 'checkbox';
        tick.setAttribute('aria-label', `Tick ${name}`);
        const label = document.createElement('span');
        label.className = 'clip-name';
        label.textContent = name;
        label.title = name;
        row.append(tick, label);
        if (open === EVERYTHING && characterOf[name]) {
            const of = document.createElement('span');
            of.className = 'clip-of';
            of.textContent = characterOf[name];
            row.append(of);
        }
        const length = document.createElement('span');
        length.className = 'voice-duration';
        length.textContent = fmtDuration(durations[name]);
        row.append(length);

        for (const [icon, title, action] of [
            ['play', 'Listen', () => previewVoice(name)],
            ['voice', 'Use as the voice in the side column', () => {
                selectVoice(name);
                showToast(`'${name}' is the voice in the side column`, 'success');
            }],
            ['edit', 'Rename', () => promptRename(name)],
        ]) {
            const button = document.createElement('button');
            button.type = 'button';
            button.className = 'mini-btn icon-only';
            button.title = title;
            setIcon(button, icon);
            button.addEventListener('click', (event) => { event.stopPropagation(); action(); });
            row.append(button);
        }

        row.addEventListener('click', (event) => {
            const on = !ticked.has(name);
            const from = names.indexOf(lastTicked);
            const stretch = event.shiftKey && from >= 0
                ? names.slice(Math.min(from, names.indexOf(name)), Math.max(from, names.indexOf(name)) + 1) : [name];
            for (const each of stretch) (on ? ticked.add(each) : ticked.delete(each));
            lastTicked = name;
            renderTicks();
        });
        row.addEventListener('dragstart', (event) => {
            const moving = ticked.has(name) ? [...ticked] : [name];
            event.dataTransfer.setData(DRAGGED, JSON.stringify(moving));
            event.dataTransfer.effectAllowed = 'move';
        });
        return row;
    }

    function renderTicks() {
        const names = shown();
        const here = names.filter((name) => ticked.has(name)).length;
        for (const row of $('clipsList').querySelectorAll('.clip')) {
            const on = ticked.has(row.dataset.voice);
            row.classList.toggle('ticked', on);
            row.querySelector('input').checked = on;
        }
        $('clipsAll').checked = here > 0 && here === names.length;
        $('clipsAll').indeterminate = here > 0 && here < names.length;
        $('clipsAll').disabled = !names.length;
        $('clipsCount').textContent = ticked.size ? `${ticked.size} ticked` : plural(names.length, 'clip');
        $('clipsActions').hidden = !ticked.size;
        $('clipsMove').replaceChildren(
            new Option('Choose…', ''),
            ...characters.filter((c) => c !== open).map((c) => new Option(c, `c${c}`)),
            ...(open === '' ? [] : [new Option('Unsorted', 'u')]),
            new Option('New character…', 'n'),
        );
        $('clipsSet').disabled = ticked.size > SET_LIMIT;
    }

    function showPlaying(voice = previewingVoice && !voicePreview.paused ? previewingVoice : null) {
        for (const row of $('clipsList').querySelectorAll('.clip')) {
            const button = row.querySelector('button');
            const on = row.dataset.voice === voice;
            setIcon(button, on ? 'pause' : 'play');
            button.classList.toggle('playing', on);
        }
    }

    // ---- characters -------------------------------------------------------

    async function askForCharacter() {
        const name = window.prompt('Name of the new character:');
        if (name === null || !name.trim()) return null;
        setCharacters(await send('/characters', 'POST', { name: name.trim() }));
        return characters.find((c) => c.toLowerCase() === name.trim().toLowerCase());
    }

    $('characterNew').addEventListener('click', attempt(async () => {
        const made = await askForCharacter();
        if (made === null) return;
        open = made;
        ticked.clear();
        render();
    }));

    $('characterRename').addEventListener('click', attempt(async () => {
        const name = window.prompt(`Rename "${open}" to:`, open);
        if (name === null || !name.trim() || name.trim() === open) return;
        const data = await send('/characters', 'PATCH', { name: open, new_name: name.trim() });
        open = data.characters.find((c) => c.toLowerCase() === name.trim().toLowerCase());
        setCharacters(data);
    }));

    $('characterDelete').addEventListener('click', attempt(async () => {
        const count = clipsOf(open).length;
        const fate = count ? ` ${plural(count, 'clip')} will be kept, under Unsorted.` : '';
        if (!window.confirm(`Delete the character "${open}"?${fate}`)) return;
        const data = await send(`/characters?name=${encodeURIComponent(open)}`, 'DELETE');
        open = count ? '' : EVERYTHING;
        setCharacters(data);
    }));

    // ---- clips ------------------------------------------------------------

    async function move(names, character) {
        setCharacters(await send('/characters/move', 'POST', { voices: names, character }));
        ticked.clear();
        render();
        showToast(`${plural(names.length, 'clip')} moved to ${character || 'Unsorted'}`, 'success');
    }

    $('clipsMove').addEventListener('change', attempt(async () => {
        const choice = $('clipsMove').value;
        const names = [...ticked];
        $('clipsMove').value = '';
        const character = choice === 'n' ? await askForCharacter() : choice === 'u' ? '' : choice.slice(1);
        if (character === null || !choice) return;
        await move(names, character);
    }));

    $('clipsSet').addEventListener('click', attempt(async () => {
        const [main, ...rest] = shown().filter((name) => ticked.has(name));
        await window.CandyCast.save(main, rest, characterOf[main] || main);
    }));

    // Asks first, naming what would go. True if it was done.
    async function removeClips(names) {
        const some = names.slice(0, 6).map((name) => `"${name}"`).join(', ')
            + (names.length > 6 ? ` and ${names.length - 6} more` : '');
        const question = names.length === 1 ? `Delete ${some}?` : `Delete ${names.length} clips?\n\n${some}`;
        if (!window.confirm(`${question}\n\nThe .wav files are removed for good. Voice sets and chapters that use them will need others.`)) return false;
        for (const name of names) {
            await send(`/voices/${encodeURIComponent(name)}`, 'DELETE');
            removeVoice(name);
        }
        showToast(`${plural(names.length, 'clip')} deleted`, 'info');
        return true;
    }

    $('clipsDelete').addEventListener('click', attempt(() => removeClips([...ticked])));
    $('clipsFind').addEventListener('click', () => {
        window.CandyClips.choose(open === EVERYTHING ? '*' : open, shown().filter((name) => ticked.has(name)));
        showTab('clips', 'clipsPanel');
    });
    window.CandyLibrary = { remove: removeClips };

    $('clipsAll').addEventListener('change', () => {
        for (const name of shown()) ($('clipsAll').checked ? ticked.add(name) : ticked.delete(name));
        renderTicks();
    });
    $('clipsSearch').addEventListener('input', () => {
        // What is out of sight must not be moved or deleted along with the rest.
        const names = shown();
        for (const name of ticked) if (!names.includes(name)) ticked.delete(name);
        renderClips();
    });

    // ---- uploading --------------------------------------------------------

    // [{ file, character }] one at a time: each is prepared on the GPU as it arrives.
    async function upload(items) {
        if (uploading) throw new Error('Wait for the upload that is running, or stop it');
        const clips = items.filter(({ file }) => file.name.toLowerCase().endsWith('.wav'))
            .sort((a, b) => a.character.localeCompare(b.character)
                || a.file.name.localeCompare(b.file.name, undefined, { numeric: true }));
        const others = items.filter(({ file }) => !file.name.startsWith('.')).length - clips.length;
        if (!clips.length) throw new Error('There are no .wav files in there');
        uploading = { stopped: false };
        const mine = uploading;
        const failed = [];
        let added = 0;
        let known = 0;
        $('libraryUpload').hidden = false;
        for (const [i, { file, character }] of clips.entries()) {
            if (mine.stopped) break;
            $('libraryUploadState').textContent = `Adding ${i + 1} of ${clips.length}${character ? ` to ${character}` : ''}: ${file.name}`;
            $('libraryUploadFill').style.width = `${(i / clips.length) * 100}%`;
            try {
                const form = new FormData();
                form.append('file', file);
                form.append('character', character);
                const made = await requestJson('/voices', { method: 'POST', body: form });
                if (made.status === 'duplicate') known += 1;
                else added += 1;
                if (made.character) {
                    characterOf[made.voice] = made.character;
                    if (!characters.includes(made.character)) {
                        characters = [...characters, made.character].sort((a, b) => a.localeCompare(b));
                    }
                }
                addVoice(made.voice);
            } catch (error) {
                failed.push(`${file.name}: ${error.message}`);
            }
        }
        uploading = null;
        $('libraryUpload').hidden = true;
        await loadVoices();         // the lengths of the new clips
        const parts = [`${plural(added, 'clip')} added`];
        if (known) parts.push(`${known} already in the library`);
        if (others > 0) parts.push(`${plural(others, 'other file')} left out`);
        if (mine.stopped) parts.push('stopped');
        showToast(parts.join(', '), 'success');
        if (failed.length) showToast(`${plural(failed.length, 'clip')} failed. ${failed.slice(0, 3).join('; ')}`, 'error');
    }

    // Files with a path ("Ranni/calm/01.wav") to the character each belongs to: the
    // folder's name, or if it only holds folders, theirs.
    function sortByFolder(files) {
        const tops = new Map();
        for (const { file, path } of files) {
            const [top] = path.split('/');
            if (!tops.has(top)) tops.set(top, []);
            tops.get(top).push({ file, folders: path.split('/').slice(1, -1) });
        }
        return [...tops].flatMap(([top, inside]) => {
            const clips = inside.filter(({ file }) => file.name.toLowerCase().endsWith('.wav'));
            const holdsClips = clips.some(({ folders }) => !folders.length);
            return inside.map(({ file, folders }) => ({
                file, character: (holdsClips || !folders.length ? top : folders[0]).slice(0, 80),
            }));
        });
    }

    // Everything in what was dropped, folders and all.
    async function droppedFiles(transfer) {
        const entries = [...transfer.items].map((item) => item.webkitGetAsEntry && item.webkitGetAsEntry()).filter(Boolean);
        const loose = [];
        const foldered = [];
        async function walk(entry, path) {
            if (entry.isFile) {
                const file = await new Promise((resolve, reject) => { entry.file(resolve, reject); });
                if (path) foldered.push({ file, path: path + entry.name });
                else loose.push(file);
                return;
            }
            const reader = entry.createReader();
            for (;;) {              // it hands out at most a hundred at a time
                const batch = await new Promise((resolve, reject) => { reader.readEntries(resolve, reject); });
                if (!batch.length) break;
                for (const child of batch) await walk(child, `${path}${entry.name}/`);
            }
        }
        for (const entry of entries) await walk(entry, '');
        return { loose, foldered };
    }

    const target = () => (open === EVERYTHING ? '' : open);

    function acceptDrops(node, character) {
        const wanted = (event) => {
            const { types } = event.dataTransfer;
            return types.includes('Files') || (character !== null && types.includes(DRAGGED));
        };
        node.addEventListener('dragover', (event) => {
            if (!wanted(event)) return;
            event.preventDefault();
            event.stopPropagation();
            node.classList.add('dragover');
        });
        node.addEventListener('dragleave', (event) => {
            if (!node.contains(event.relatedTarget)) node.classList.remove('dragover');
        });
        node.addEventListener('drop', attempt(async (event) => {
            node.classList.remove('dragover');
            if (!wanted(event)) return;
            event.preventDefault();
            event.stopPropagation();
            const dragged = event.dataTransfer.getData(DRAGGED);
            if (dragged) {
                await move(JSON.parse(dragged), character);
                return;
            }
            const { loose, foldered } = await droppedFiles(event.dataTransfer);
            const into = character === null ? target() : character;
            await upload([...loose.map((file) => ({ file, character: into })), ...sortByFolder(foldered)]);
        }));
    }

    acceptDrops(document.querySelector('.character-clips'), null);
    acceptDrops($('library'), null);

    for (const [button, input, action] of [
        ['characterUpload', 'characterFiles', (files) => files.map((file) => ({ file, character: target() }))],
        ['characterFolder', 'characterFolderFiles', (files) => sortByFolder(files.map((file) => ({ file, path: file.webkitRelativePath })))],
    ]) {
        $(button).addEventListener('click', () => $(input).click());
        $(input).addEventListener('change', attempt(async () => {
            const files = [...$(input).files];
            $(input).value = '';
            if (files.length) await upload(action(files));
        }));
    }
    $('libraryUploadStop').addEventListener('click', () => { if (uploading) uploading.stopped = true; });
    window.addEventListener('beforeunload', (event) => { if (uploading) event.preventDefault(); });

    // ---- following along --------------------------------------------------

    document.addEventListener('candy:library', render);
    document.addEventListener('candy:tab', render);
    document.addEventListener('candy:preview', (event) => showPlaying(event.detail.voice));
})();
