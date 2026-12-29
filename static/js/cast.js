// Who reads what: voice sets (a voice with extra clips, under a name), and the pickers
// that give a voice to a chapter. Loaded before books.js, which draws the chapters.
(function () {
    'use strict';

    const $ = (id) => document.getElementById(id);
    let sets = [];              // from GET /voice-sets

    const clips = (n) => (n ? ` + ${n} clip${n === 1 ? '' : 's'}` : '');

    // What a chapter's choice is called: '' is the voice of the side column.
    function label(choice) {
        if (!choice) return 'Default voice';
        const set = sets.find((s) => s.choice === choice);
        if (set) return set.name;
        return voices.includes(choice) ? choice : `${choice} (missing)`;
    }

    function fill(select, choice) {
        const option = (value) => new Option(label(value), value);
        const group = (title, values) => {
            const node = document.createElement('optgroup');
            node.label = title;
            node.append(...values.map(option));
            return node;
        };
        const known = !choice || sets.some((s) => s.choice === choice) || voices.includes(choice);
        select.replaceChildren(option(''), ...(known ? [] : [option(choice)]));
        if (sets.length) select.append(group('Voice sets', sets.map((s) => s.choice)));
        if (characters.length) select.append(...voiceOptions(voices, option));
        else select.append(group('Single voices', alpha(voices)));
        select.value = choice;
    }

    // A picker with only its current choice in it. The rest is added when it is about to
    // open: a long book times a large library would make for tens of thousands of options.
    function picker(choice, onPick) {
        const select = document.createElement('select');
        select.append(new Option(label(choice), choice));
        let filled = false;
        const open = () => {
            if (!filled) fill(select, choice);
            filled = true;
        };
        select.addEventListener('pointerdown', open);
        select.addEventListener('focus', open);
        select.addEventListener('change', () => onPick(select.value));
        return select;
    }

    // ---- the sets ---------------------------------------------------------

    function changed(data) {
        sets = data.voice_sets;
        const list = $('voiceSetList');
        list.replaceChildren(...sets.map((set) => {
            const row = document.createElement('div');
            row.className = 'voice-set';
            const name = document.createElement('strong');
            name.textContent = set.name;
            const made = document.createElement('span');
            made.textContent = set.voice + clips(set.extra_voices.length);
            made.title = [set.voice, ...set.extra_voices].join('\n');
            const load = document.createElement('button');
            load.type = 'button';
            load.className = 'mini-btn';
            load.textContent = 'Edit or try';
            load.title = 'Put this voice and its clips in the side column. Save it under the same name to change the set.';
            load.addEventListener('click', () => {
                window.CandyEngines.useVoices('drama3', [set.voice, ...set.extra_voices]);
                showToast(`'${set.name}' is in the side column`, 'success');
            });
            const remove = document.createElement('button');
            remove.type = 'button';
            remove.className = 'mini-btn icon-only';
            remove.title = 'Delete this set. Its clips are kept.';
            setIcon(remove, 'trash');
            remove.addEventListener('click', async () => {
                if (!window.confirm(`Delete the voice set "${set.name}"? Chapters that use it go back to the default voice. The clips are kept.`)) return;
                try {
                    changed(await requestJson(`/voice-sets/${encodeURIComponent(set.choice)}`, { method: 'DELETE' }));
                } catch (error) {
                    showToast(error.message, 'error');
                }
            });
            row.append(name, made, load, remove);
            return row;
        }));
        $('voiceSetNone').hidden = sets.length > 0;
        document.dispatchEvent(new CustomEvent('candy:cast'));
    }

    async function load() {
        changed(await requestJson('/voice-sets'));
    }

    function saveCurrent() {
        if (!selectedVoice) throw new Error('Choose a voice in the side column first');
        const { extra_voices: extras = [] } = window.CandyEngines.payload();
        const mine = sets.find((s) => s.voice === selectedVoice);
        return save(selectedVoice, extras, mine ? mine.name : selectedVoice);
    }

    async function save(voice, extras, suggestion) {
        const name = window.prompt(`Name for ${voice}${clips(extras.length)} as a voice set:`, suggestion);
        if (name === null || !name.trim()) return;
        const old = sets.find((s) => s.name.toLowerCase() === name.trim().toLowerCase());
        if (old && !window.confirm(`Replace the voice set "${old.name}"? Every chapter that uses it gets the new one.`)) return;
        changed(await requestJson('/voice-sets', {
            method: 'PUT',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ name: name.trim(), voice, extra_voices: extras }),
        }));
        showToast(`Voice set '${name.trim()}' saved. Give it to chapters on the Books tab`, 'success');
    }

    for (const id of ['voiceSetSave', 'voiceSetSaveHere']) {
        $(id).addEventListener('click', () => (async () => saveCurrent())().catch((error) => showToast(error.message, 'error')));
    }
    document.addEventListener('candy:voice-renamed', () => load().catch(() => {}));

    // The library arrives after the books do, and grows: "missing" may not be true for long.
    let library = '';
    document.addEventListener('candy:voice', () => {
        const now = voices.map((v) => `${v}\t${characterOf[v] || ''}`).join('\n');
        if (now === library) return;
        library = now;
        document.dispatchEvent(new CustomEvent('candy:cast'));
    });

    window.CandyCast = { fill, label, picker, save, reload: load };
    load().catch((error) => console.error('Could not load the voice sets:', error));
})();
