// Asking a connected language model to edit the open chapter, and reviewing what it did.
// books.js owns the editor; this talks to it through window.CandyEditor.
(function () {
    'use strict';

    const $ = (id) => document.getElementById(id);
    const editor = window.CandyEditor;
    const ask = $('llmAsk');
    const send = $('llmSend');
    const state = $('llmState');
    const review = $('llmReview');
    const UNCHANGED_SHOWN = 160;        // characters kept on either side of a change

    let connection = null;      // GET /llm
    let running = null;         // AbortController of the request in progress
    let proposal = null;        // { start, end, text } waiting for a decision
    let previous = null;        // the whole script before the last kept edit

    // ---- connection -------------------------------------------------------

    function showConnection() {
        const ready = !!(connection.url && connection.model);
        $('llmWork').hidden = !ready;
        $('llmConnected').textContent = ready
            ? `${connection.model} at ${connection.url.replace(/^https?:\/\//, '').replace(/\/v1$/, '')}`
            : 'Connect a language model';
        $('llmUrl').value = connection.url;
        $('llmModel').value = connection.model;
        $('llmKey').value = '';
        $('llmKey').placeholder = connection.has_key ? 'Saved. Type to replace it' : 'Only if your server asks for one';
        const parts = $('llmParts');
        if (![...parts.options].some((o) => +o.value === connection.part_chars)) {
            parts.add(new Option(`${connection.part_chars.toLocaleString()} characters`, connection.part_chars));
        }
        parts.value = connection.part_chars;
    }

    async function save(changes = {}) {
        connection = await requestJson('/llm', {
            method: 'PUT',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                url: $('llmUrl').value.trim(),
                model: $('llmModel').value.trim(),
                part_chars: Number($('llmParts').value),
                ...($('llmKey').value.trim() ? { api_key: $('llmKey').value.trim() } : {}),
                ...changes,
            }),
        });
        showConnection();
    }

    async function connect() {
        const button = $('llmConnect');
        const note = $('llmConnectState');
        button.disabled = true;
        note.textContent = 'Connecting…';
        try {
            if (!$('llmUrl').value.trim()) throw new Error('Enter the address of your LLM server');
            await save();
            const { models } = await requestJson('/llm/models');
            $('llmModels').replaceChildren(...models.map((name) => new Option(name)));
            if (models.length && !models.includes(connection.model)) await save({ model: models[0] });
            note.textContent = connection.model
                ? `Connected. ${models.length} model${models.length === 1 ? '' : 's'} offered.`
                : 'It answers, but names no model. Type the name of one.';
        } catch (error) {
            note.textContent = error.message;
        }
        button.disabled = false;
    }

    $('llmConnect').addEventListener('click', connect);
    for (const id of ['llmModel', 'llmParts']) {
        $(id).addEventListener('change', () => save()
            .then(() => { $('llmConnectState').textContent = 'Saved.'; })
            .catch((error) => showToast(error.message, 'error')));
    }
    $('llmDisconnect').addEventListener('click', async () => {
        try {
            await save({ url: '', model: '', api_key: '' });
            $('llmConnectState').textContent = 'Disconnected, and the key is deleted.';
        } catch (error) {
            showToast(error.message, 'error');
        }
    });

    // ---- asking -----------------------------------------------------------

    // Which part of the script the request is about: the selection, or all of it.
    function scope() {
        const { start, end, text } = editor.selection();
        const picked = text.slice(start, end).trim();
        return picked ? { start, end, picked: true } : { start: 0, end: text.length, picked: false };
    }

    function showScope() {
        if (running || proposal || !editor.current()) return;
        const { start, end, picked } = scope();
        $('llmScope').textContent = picked
            ? `Only the ${(end - start).toLocaleString()} characters you selected`
            : 'The whole chapter. Select some text to change only that';
    }

    function setBusy(busy) {
        editor.lock(busy || !!proposal);
        ask.disabled = busy;
        setIcon(send, busy ? 'stop' : 'sparkles', busy ? 'Stop' : 'Ask the LLM');
        $('llmTrack').hidden = !busy;
        if (!busy) $('llmFill').style.width = '0';
    }

    async function request() {
        const instruction = ask.value.trim();
        const chapter = editor.current();
        if (!instruction) throw new Error('Say what should change');
        const { start, end } = scope();
        const text = editor.selection().text.slice(start, end);
        if (!text.trim()) throw new Error('This chapter is empty');

        running = new AbortController();
        const mine = running;
        dropProposal();
        setBusy(true);
        state.textContent = 'Sending…';
        let done = null;
        try {
            const response = await fetch('/llm/edit', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ text, instruction, title: chapter.title }),
                signal: mine.signal,
            });
            if (!response.ok) throw new Error(apiError(await response.json().catch(() => ({})), `Server error: ${response.status}`));
            const reader = response.body.getReader();
            const decoder = new TextDecoder();
            let buffer = '';
            for (;;) {
                const { done: ended, value } = await reader.read();
                if (ended) break;
                buffer += decoder.decode(value, { stream: true });
                const lines = buffer.split('\n');
                buffer = lines.pop();
                for (const line of lines) {
                    if (!line.startsWith('data: ')) continue;
                    const event = JSON.parse(line.slice(6));
                    if (event.type === 'error') throw new Error(event.message);
                    if (event.type === 'complete') done = event;
                    else {
                        $('llmFill').style.width = `${event.progress * 100}%`;
                        state.textContent = (event.thinking ? 'Reading and thinking…' : 'Writing…')
                            + (event.parts > 1 ? ` Part ${event.part} of ${event.parts}` : '');
                    }
                }
            }
            if (!done) throw new Error('CandyEcho stopped before the edit was finished');
        } catch (error) {
            if (running !== mine) return;           // the chapter was closed meanwhile
            running = null;
            setBusy(false);
            state.textContent = error.name === 'AbortError' ? 'Stopped. Nothing was changed.' : error.message;
            return;
        }
        if (running !== mine) return;
        running = null;
        if (done.changes.every(([kind]) => kind === 'same')) {
            setBusy(false);
            state.textContent = 'The model found nothing to change.';
            return;
        }
        proposal = { start, end, text: done.text };
        setBusy(false);
        state.textContent = '';
        showReview(done);
    }

    send.addEventListener('click', () => {
        if (running) running.abort();
        else request().catch((error) => showToast(error.message, 'error'));
    });
    ask.addEventListener('keydown', (event) => {
        if (event.key === 'Enter' && (event.ctrlKey || event.metaKey) && !running) send.click();
    });
    for (const chip of document.querySelectorAll('[data-ask]')) {
        chip.addEventListener('click', () => {
            ask.value = chip.dataset.ask;
            ask.focus();
        });
    }

    // ---- reviewing --------------------------------------------------------

    function showReview({ changes, warning }) {
        const words = (kind) => changes.filter(([k]) => k === kind)
            .reduce((sum, [, text]) => sum + (text.match(/\S+/g) || []).length, 0);
        $('llmReviewSummary').textContent = `${words('gone').toLocaleString()} words out, ${words('new').toLocaleString()} in. Nothing is saved until you keep it.`;
        $('llmWarning').hidden = !warning;
        $('llmWarning').textContent = warning || '';
        const box = $('llmDiff');
        box.replaceChildren();
        changes.forEach(([kind, text], i) => {
            if (kind !== 'same') {
                const mark = document.createElement(kind === 'gone' ? 'del' : 'ins');
                mark.textContent = text;
                box.append(mark);
                return;
            }
            // Long unchanged stretches are folded away, so the changes stand out.
            const head = i === 0 ? 0 : UNCHANGED_SHOWN;
            const tail = i === changes.length - 1 ? 0 : UNCHANGED_SHOWN;
            if (text.length <= head + tail + 200) {
                box.append(text);
                return;
            }
            const middle = text.slice(head, text.length - tail);
            const fold = document.createElement('button');
            fold.type = 'button';
            fold.className = 'diff-fold';
            fold.textContent = `${middle.length.toLocaleString()} unchanged characters`;
            fold.title = 'Show them';
            fold.addEventListener('click', () => fold.replaceWith(middle));
            box.append(text.slice(0, head), fold, text.slice(text.length - tail));
        });
        review.hidden = false;
        box.scrollTop = 0;
        review.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
    }

    function dropProposal() {
        proposal = null;
        review.hidden = true;
        $('llmDiff').replaceChildren();
    }

    $('llmKeep').addEventListener('click', async () => {
        const { text } = editor.selection();
        previous = text;
        const next = text.slice(0, proposal.start) + proposal.text + text.slice(proposal.end);
        dropProposal();
        editor.lock(false);
        ask.value = '';
        await put(next, 'Kept and saved.');
        $('llmUndo').hidden = false;
        showScope();
    });

    $('llmDiscard').addEventListener('click', () => {
        dropProposal();
        editor.lock(false);
        state.textContent = 'Discarded. Your script is as it was.';
        showScope();
    });

    $('llmUndo').addEventListener('click', async () => {
        const text = previous;
        previous = null;
        $('llmUndo').hidden = true;
        await put(text, 'Undone and saved.');
        showScope();
    });

    // The text goes into the editor either way; if saving fails it is still there.
    async function put(text, message) {
        try {
            await editor.replace(text);
            state.textContent = message;
        } catch (error) {
            state.textContent = `In the editor, but not saved: ${error.message}`;
        }
    }

    // ---- following the editor ---------------------------------------------

    document.addEventListener('candy:chapter', () => {
        if (running) running.abort();
        running = null;
        previous = null;
        dropProposal();
        setBusy(false);
        $('llmUndo').hidden = true;
        state.textContent = '';
        showScope();
    });
    document.addEventListener('selectionchange', showScope);
    $('chapterText').addEventListener('input', showScope);

    requestJson('/llm').then((data) => {
        connection = data;
        showConnection();
        $('llmPanel').open = !connection.model;
        // Offer the model names again after a reload, quietly if the server is off.
        if (connection.url) {
            requestJson('/llm/models')
                .then(({ models }) => $('llmModels').replaceChildren(...models.map((name) => new Option(name))))
                .catch(() => {});
        }
    }).catch((error) => console.error('Could not load the LLM connection:', error));
})();
