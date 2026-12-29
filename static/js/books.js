// Books: importing, editing chapters, the queue that narrates them, and exporting.
(function () {
    'use strict';

    const $ = (id) => document.getElementById(id);
    const panel = $('tab-books');
    const bookFile = $('bookFile');
    const bookBox = $('bookBox');
    const bookSelect = $('bookSelect');
    const bookTitle = $('bookTitle');
    const bookAuthor = $('bookAuthor');
    const chapterList = $('chapterList');
    const queueBadge = $('queueBadge');
    const queueBar = $('queueBar');
    const queueState = $('queueState');
    const queueToggle = $('queueToggle');
    const queueTrack = $('queueTrack');
    const queueFill = $('queueFill');
    const queueAll = $('queueAll');
    const queueWith = $('queueWith');
    const editor = $('chapterEditor');
    const editorTitle = $('chapterEditorTitle');
    const editorText = $('chapterText');
    const editorState = $('chapterEditorState');

    const BOOK_KEY = 'candyecho.book';
    const POLL_MS = 3000;
    const CHARS_PER_MINUTE = 13 * 60;     // the pace the server plans chunks by

    let book = null;            // the book on screen, with its chapters
    let queue = null;           // last GET /queue
    let queueSignature = '';    // changes when chapters move, not on every chunk
    let editing = null;         // { id, saved } while a chapter is open
    let exporting = null;       // last GET /books/{id}/export

    function api(url, method = 'GET', body = undefined) {
        const options = { method };
        if (body instanceof FormData) {
            options.body = body;
        } else if (body !== undefined) {
            options.headers = { 'Content-Type': 'application/json' };
            options.body = JSON.stringify(body);
        }
        return requestJson(url, options);
    }

    const bookUrl = (id = book.id) => `/books/${encodeURIComponent(id)}`;
    const chapterUrl = (id) => `${bookUrl()}/chapters/${encodeURIComponent(id)}`;

    // Runs an action from a button: disables it meanwhile, reports what failed.
    async function run(button, action) {
        if (button) button.disabled = true;
        try {
            await action();
        } catch (error) {
            showToast(error.message, 'error');
        }
        if (button) button.disabled = false;
    }

    function makeButton(icon, text, title, action) {
        const button = document.createElement('button');
        button.type = 'button';
        button.className = text ? 'mini-btn' : 'mini-btn icon-only';
        setIcon(button, icon, text);
        button.title = title;
        button.addEventListener('click', () => run(button, action));
        return button;
    }

    // ---- books ------------------------------------------------------------

    async function loadBooks(preferred) {
        const { books } = await api('/books');
        const wanted = preferred || (book && book.id) || localStorage.getItem(BOOK_KEY);
        bookBox.hidden = books.length === 0;
        bookSelect.textContent = '';
        for (const b of books) {
            const option = document.createElement('option');
            option.value = b.id;
            option.textContent = `${b.title} (${b.chapters} chapter${b.chapters === 1 ? '' : 's'})`;
            bookSelect.appendChild(option);
        }
        if (!books.length) {
            book = null;
            return;
        }
        const id = books.some((b) => b.id === wanted) ? wanted : books[0].id;
        bookSelect.value = id;
        await openBook(id);
    }

    async function openBook(id) {
        if (!book || book.id !== id) closeEditor();
        localStorage.setItem(BOOK_KEY, id);
        showBook(await api(bookUrl(id)));
        await loadExport();
    }

    function showBook(next) {
        book = next;
        if (document.activeElement !== bookTitle) bookTitle.value = book.title;
        if (document.activeElement !== bookAuthor) bookAuthor.value = book.author;
        renderChapters();
    }

    async function refreshBook() {
        if (!book) return;
        const id = book.id;
        const next = await api(bookUrl(id));
        await loadExport();
        // Do not pull the list out from under a title being typed.
        const typing = document.activeElement && chapterList.contains(document.activeElement)
            && document.activeElement.type === 'text';
        if (book && book.id === id && !typing) showBook(next);
    }

    async function importFile(file) {
        const form = new FormData();
        form.append('file', file);
        const made = await api('/books/import', 'POST', form);
        await loadBooks(made.id);
        showToast(`Imported '${made.title}' as ${made.chapters.length} chapters`, 'success');
    }

    $('bookImport').addEventListener('click', () => bookFile.click());
    bookFile.addEventListener('change', () => {
        const file = bookFile.files[0];
        bookFile.value = '';
        if (file) run($('bookImport'), () => importFile(file));
    });

    // Picks .txt files with a hidden input, then hands them over.
    function pickChapters(button, input, action) {
        $(button).addEventListener('click', () => $(input).click());
        $(input).addEventListener('change', () => {
            const files = [...$(input).files];
            $(input).value = '';
            if (files.length) run($(button), () => action(files));
        });
    }

    function filesForm(files) {
        const form = new FormData();
        for (const file of files) form.append('files', file);
        return form;
    }

    pickChapters('chaptersImport', 'chaptersFile', async (files) => {
        const title = window.prompt(`Title of the book these ${files.length} chapter${files.length === 1 ? '' : 's'} belong to:`, 'My book');
        if (title === null) return;
        const form = filesForm(files);
        form.append('title', title);
        const made = await api('/books/import-chapters', 'POST', form);
        await loadBooks(made.id);
        showToast(`Made '${made.title}' from ${files.length} file${files.length === 1 ? '' : 's'}`, 'success');
    });

    pickChapters('chaptersAdd', 'chaptersAddFile', async (files) => {
        showBook(await api(`${bookUrl()}/chapters`, 'POST', filesForm(files)));
        chapterList.scrollTop = chapterList.scrollHeight;
        showToast(`${files.length} chapter${files.length === 1 ? '' : 's'} added at the end`, 'success');
    });

    $('bookFromText').addEventListener('click', () => run($('bookFromText'), async () => {
        if (!textArea.value.trim()) throw new Error('Your script on the Speak tab is empty');
        const title = window.prompt('Title of the book:', 'My book');
        if (title === null) return;
        const made = await api('/books', 'POST', { title, text: textArea.value });
        await loadBooks(made.id);
        showToast(`Made '${made.title}' with ${made.chapters.length} chapter${made.chapters.length === 1 ? '' : 's'}`, 'success');
    }));

    bookSelect.addEventListener('change', () => run(null, () => openBook(bookSelect.value)));

    for (const [input, name] of [[bookTitle, 'title'], [bookAuthor, 'author']]) {
        input.addEventListener('change', () => run(null, async () => {
            if (name === 'title' && !input.value.trim()) {
                input.value = book.title;
                return;
            }
            await api(bookUrl(), 'PATCH', { [name]: input.value.trim() });
            await loadBooks();
        }));
    }

    $('bookDelete').addEventListener('click', () => run($('bookDelete'), async () => {
        if (!window.confirm(`Delete "${book.title}" and its chapter scripts? Audio already made stays in Saved batches.`)) return;
        await api(bookUrl(), 'DELETE');
        closeEditor();
        book = null;
        await loadBooks();
    }));

    // ---- chapters ---------------------------------------------------------

    function formatLength(minutes) {
        return minutes < 1 ? '< 1 min' : formatDuration(minutes * 60);
    }

    function describeState(chapter) {
        const progress = `${chapter.done}/${chapter.total} chunks`;
        switch (chapter.state) {
            case 'done': {
                const review = chapter.review;
                const made = review && review.improved ? ` · ${review.improved} improved` : '';
                return `${formatLength(chapter.audio_duration / 60)} · ${chapter.voice}${made}`;
            }
            case 'changed': return chapter.changed === 'voice'
                ? 'new voice chosen' : 'edited since it was narrated';
            case 'partial': return `${progress}`;
            case 'running': return 'narrating';
            case 'queued': return 'queued';
            case 'failed': return chapter.error || 'failed';
            default: return formatLength(chapter.chars / CHARS_PER_MINUTE).replace(/^(?=\d)/, '~');
        }
    }

    function makeChapterRow(chapter, index) {
        const row = document.createElement('div');
        row.className = 'chapter-row';
        row.dataset.state = chapter.state;
        if (!chapter.narrate) row.classList.add('skipped');
        if (editing && editing.id === chapter.id) row.classList.add('open');

        const narrate = document.createElement('input');
        narrate.type = 'checkbox';
        narrate.checked = chapter.narrate;
        narrate.title = 'Narrate this chapter';
        narrate.setAttribute('aria-label', `Narrate ${chapter.title}`);
        narrate.addEventListener('change', () => run(null, async () => {
            showBook(await api(chapterUrl(chapter.id), 'PATCH', { narrate: narrate.checked }));
        }));

        const number = document.createElement('span');
        number.className = 'job-chunk-number';
        number.textContent = String(index + 1);

        const title = document.createElement('input');
        title.type = 'text';
        title.className = 'chapter-title';
        title.value = chapter.title;
        title.maxLength = 300;
        title.title = chapter.title;
        title.setAttribute('aria-label', `Title of chapter ${index + 1}`);
        title.addEventListener('change', () => run(null, async () => {
            const value = title.value.trim();
            if (value) showBook(await api(chapterUrl(chapter.id), 'PATCH', { title: value }));
            else title.value = chapter.title;
        }));

        const state = document.createElement('span');
        state.className = 'chapter-state';
        setIcon(state, {
            done: 'check', changed: 'edit', partial: 'half', running: 'voice', queued: 'clock', failed: 'alert',
        }[chapter.state], describeState(chapter));
        state.title = chapter.error || (chapter.changed === 'voice'
            ? `The audio is still ${chapter.voice}'s. Narrate it again to hear the new voice.` : chapter.review
            ? `Quality pass: ${chapter.review.checked} parts heard, ${chapter.review.improved} improved` : '');

        const reader = window.CandyCast.picker(chapter.voice_choice, (choice) => run(reader, () => setVoices([chapter.id], choice)));
        reader.className = 'chapter-voice';
        reader.title = `Read by: ${window.CandyCast.label(chapter.voice_choice)}`;
        reader.setAttribute('aria-label', `Voice for ${chapter.title}`);
        reader.disabled = chapter.state === 'running';

        const actions = document.createElement('span');
        actions.className = 'chapter-actions';
        if (chapter.state === 'queued' || chapter.state === 'running') {
            actions.append(makeButton('close', '', 'Take this chapter off the queue. Finished chunks are kept.', async () => {
                await api(`/queue/${encodeURIComponent(book.id)}/${encodeURIComponent(chapter.id)}`, 'DELETE');
                await loadQueue();
            }));
        } else {
            const finished = chapter.state === 'done';
            const icon = finished || chapter.state === 'changed' ? 'redo' : 'play';
            const hint = finished ? 'Narrate this chapter again from the start'
                : chapter.state === 'partial' ? 'Carry on narrating this chapter' : 'Narrate this chapter';
            if (chapter.review && chapter.review.flagged) {
                actions.append(makeButton('ear', String(chapter.review.flagged),
                    'Parts the quality pass was not sure about', () => toggleFlagged(chapter, row)));
            } else if (finished && !chapter.review) {
                actions.append(makeButton('sparkles', '', 'Quality pass: check this chapter and improve its weak parts',
                    () => polish([chapter.id])));
            }
            actions.append(makeButton(icon, '', hint, async () => {
                if (finished && !window.confirm(`Narrate "${chapter.title}" again? The audio you have stays in Saved batches.`)) return;
                await addToQueue([chapter.id], finished);
            }));
        }
        if (chapter.job_id && chapter.done > 0) {
            const audio = `/jobs/${encodeURIComponent(chapter.job_id)}/audio`;
            actions.append(makeButton('volume', '', 'Listen to what has been narrated', async () => {
                const open = chapterList.querySelector(`.job-player[data-chapter="${chapter.id}"]`);
                if (open) {
                    open.remove();
                    return;
                }
                const player = document.createElement('audio');
                player.className = 'job-player';
                player.dataset.chapter = chapter.id;
                player.controls = true;
                player.autoplay = true;
                player.src = `${audio}?format=wav`;
                row.after(player);
            }));
            const link = document.createElement('a');
            link.className = 'mini-btn icon-only';
            link.href = `${audio}?format=mp3`;
            setIcon(link, 'download');
            link.title = 'Download as MP3';
            actions.append(link);
        }
        actions.append(makeButton('edit', '', 'Read or edit the script', () => openEditor(chapter)));

        row.append(narrate, number, title, reader, state, actions);
        return row;
    }

    // ---- who reads which chapter ------------------------------------------

    async function setVoices(chapterIds, voice) {
        try {
            showBook(await api(`${bookUrl()}/voices`, 'POST', { chapter_ids: chapterIds, voice }));
        } catch (error) {
            renderChapters();       // back to what is really chosen
            throw error;
        }
    }

    // "1-5, 8" as chapters, by the numbers in front of them.
    function chaptersFrom(text) {
        if (/^\s*(all)?\s*$/i.test(text)) return book.chapters;
        const wanted = new Set();
        for (const part of text.split(/[,;]+/).filter((p) => p.trim())) {
            const range = part.trim().match(/^(\d+)(?:\s*[-–]\s*(\d+))?$/);
            if (!range) throw new Error(`"${part.trim()}" is not a chapter number. Write something like 1-5, 8`);
            const [from, to] = [Number(range[1]), Number(range[2] || range[1])];
            if (from < 1 || to < from || to > book.chapters.length) {
                throw new Error(`This book has chapters 1 to ${book.chapters.length}`);
            }
            for (let n = from; n <= to; n++) wanted.add(n - 1);
        }
        return book.chapters.filter((_, i) => wanted.has(i));
    }

    $('castApply').addEventListener('click', () => run($('castApply'), async () => {
        const chosen = chaptersFrom($('castChapters').value);
        const voice = $('castVoice').value;
        await setVoices(chosen.map((c) => c.id), voice);
        showToast(`${chosen.length} chapter${chosen.length === 1 ? '' : 's'}: ${window.CandyCast.label(voice)}`, 'success');
    }));

    function renderCast() {
        window.CandyCast.fill($('castVoice'), $('castVoice').value);
        const own = book ? book.chapters.filter((c) => c.voice_choice).length : 0;
        $('castCount').textContent = own ? `${own} chapter${own === 1 ? ' has its' : 's have their'} own` : '';
    }

    // Sets were loaded, saved, deleted or renamed, or the voice library changed.
    document.addEventListener('candy:cast', () => refreshBook().catch(() => {}));

    // ---- progress through the book ----------------------------------------

    // The chapter the queue is working on, if it belongs to this book.
    function atWork() {
        const now = queue && queue.current;
        return now && book && now.book_id === book.id ? now : null;
    }

    // How much of a chapter's audio is there, from 0 to 1.
    function share(chapter) {
        if (chapter.state === 'done' || chapter.state === 'changed') return 1;
        const now = atWork();
        if (now && now.chapter_id === chapter.id && !now.polishing && now.total) return now.done / now.total;
        return chapter.total ? chapter.done / chapter.total : 0;
    }

    const STATE_NAMES = {
        done: 'done', running: 'in progress', queued: 'queued', partial: 'started',
        changed: 'changed since', failed: 'failed', new: 'not started',
    };

    function renderTracker() {
        const chapters = book.chapters.filter((c) => c.narrate);
        $('bookTracker').hidden = !chapters.length;
        if (!chapters.length) return;
        const now = atWork();

        // An edited chapter has audio, but not of what it says now.
        const finished = (c) => (c.state === 'changed' ? 0 : share(c));
        const all = chapters.reduce((sum, c) => sum + c.chars, 0) || 1;
        const made = chapters.reduce((sum, c) => sum + c.chars * finished(c), 0);
        const done = chapters.filter((c) => c.state === 'done').length;
        $('trackerText').textContent = `${done} of ${chapters.length} chapters done · ${Math.floor((made / all) * 100)}%`;

        const seconds = chapters.reduce((sum, c) => sum + c.made_seconds, 0);
        const chars = chapters.reduce((sum, c) => sum + c.made_chars, 0);
        const audio = chapters.reduce((sum, c) => sum + c.audio_duration, 0);
        const notes = [];
        if (audio) notes.push(`${formatLength(audio / 60)} of audio so far`);
        if (made < all && chars) notes.push(`about ${formatDuration((all - made) * (seconds / chars))} of narrating left`);
        $('trackerTime').textContent = notes.join(' · ');
        $('trackerTime').title = 'Judged by the pace of this book so far. The quality pass comes on top.';

        $('trackerBar').replaceChildren(...chapters.map((chapter) => {
            const part = document.createElement('button');
            part.type = 'button';
            part.className = 'tracker-part';
            part.dataset.state = chapter.state;
            part.style.flexGrow = chapter.chars || 1;
            part.style.setProperty('--made', `${share(chapter) * 100}%`);
            const percent = chapter.state === 'running' || chapter.state === 'partial'
                ? `, ${Math.floor(share(chapter) * 100)}%` : '';
            part.title = `${chapter.title}: ${STATE_NAMES[chapter.state]}${percent}`;
            part.setAttribute('aria-label', part.title);
            part.addEventListener('click', () => {
                const row = chapterList.querySelector(`.chapter-row[data-chapter="${chapter.id}"]`);
                if (row) row.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
            });
            return part;
        }));

        const counts = Object.keys(STATE_NAMES)
            .map((state) => [state, chapters.filter((c) => c.state === state).length]).filter(([, n]) => n);
        $('trackerCounts').replaceChildren(...counts.map(([state, n]) => {
            const item = document.createElement('span');
            item.dataset.state = state;
            item.textContent = `${n} ${STATE_NAMES[state]}`;
            return item;
        }));

        // The row being worked on moves along without redrawing the list.
        for (const chapter of chapters) {
            const row = chapterList.querySelector(`.chapter-row[data-chapter="${chapter.id}"]`);
            if (!row) continue;
            const partly = chapter.state === 'running' || chapter.state === 'partial';
            row.style.setProperty('--made', partly ? `${share(chapter) * 100}%` : '0%');
            if (now && now.chapter_id === chapter.id && now.total) {
                row.querySelector('.chapter-state').textContent = now.polishing
                    ? `checking ${Math.min(now.done + 1, now.total)} of ${now.total}`
                    : `narrating ${Math.min(now.done + 1, now.total)} of ${now.total}`;
            }
        }
    }

    // ---- parts worth hearing ----------------------------------------------

    let flaggedOpen = null;     // chapter id whose list is open

    async function toggleFlagged(chapter, row) {
        const open = chapterList.querySelector('.flagged');
        if (open) open.remove();
        if (flaggedOpen === chapter.id) {
            flaggedOpen = null;
            return;
        }
        flaggedOpen = chapter.id;
        await showFlagged(chapter, row);
    }

    async function showFlagged(chapter, row) {
        const job = await requestJson(`/jobs/${encodeURIComponent(chapter.job_id)}`);
        const box = document.createElement('div');
        box.className = 'flagged';
        for (const chunk of job.chunks) {
            if (!chunk.review || !chunk.review.problems.length || chunk.review.ok) continue;
            const line = makeChunkRow(job.id, chunk, box);
            line.append(makeButton('check', 'Sounds fine', 'Take this part off the list', async () => {
                await api(`/jobs/${encodeURIComponent(job.id)}/chunks/${chunk.index}/approve`, 'POST');
                line.remove();
                await refreshBook();
            }));
            const why = document.createElement('p');
            why.className = 'adv-hint flagged-why';
            why.textContent = chunk.review.problems.join(', ')
                + (chunk.review.tries ? `, also in ${chunk.review.tries} new takes` : '') + '. '
                + chunk.review.slips.slice(0, 3).map(([expected, heard]) => {
                    if (!heard) return `“${expected}” was not heard.`;
                    if (!expected) return `“${heard}” was added.`;
                    return `“${expected}” sounded like “${heard}”.`;
                }).join(' ');
            box.append(line, why);
        }
        const hint = document.createElement('p');
        hint.className = 'adv-hint';
        hint.textContent = 'These may be fine: whispers and unusual names often end up here. Redo makes a new take, which you can play straight away.';
        const foot = document.createElement('p');
        foot.className = 'book-actions';
        foot.append(hint, makeButton('', 'Close', 'Close this list', () => {
            flaggedOpen = null;
            box.remove();
        }));
        box.append(foot);
        row.after(box);
    }

    async function polish(chapterIds) {
        await api('/queue', 'POST', {
            book_id: book.id,
            chapter_ids: chapterIds,
            settings: { ...readGenerationSettings(), voice: selectedVoice || book.chapters.find((c) => c.voice).voice },
            polish_only: true,
        });
        showToast('Quality pass queued', 'success');
        await loadQueue();
    }

    $('polishAll').addEventListener('click', () => run($('polishAll'), () => polish(null)));

    $('queuePolish').checked = localStorage.getItem('candyecho.polish') !== '0';
    $('queuePolish').addEventListener('change', () => {
        localStorage.setItem('candyecho.polish', $('queuePolish').checked ? '1' : '0');
    });

    function renderChapters() {
        // Keep players open across a refresh, so listening is not cut off.
        const players = new Map();
        for (const player of chapterList.querySelectorAll('.job-player')) {
            players.set(player.dataset.chapter, player);
        }
        const rows = book.chapters.map((chapter, i) => {
            const row = makeChapterRow(chapter, i);
            row.dataset.chapter = chapter.id;
            return row;
        });
        const playing = new Set([...players.values()].filter((p) => !p.paused));
        const flagged = chapterList.querySelector('.flagged');
        chapterList.replaceChildren(...rows);
        // An open list stays open, so that a redone part can still be played.
        const at = book.chapters.findIndex((c) => c.id === flaggedOpen);
        if (flagged && at >= 0) rows[at].after(flagged);
        else flaggedOpen = null;
        for (const row of rows) {
            const player = players.get(row.dataset.chapter);
            if (!player) continue;
            row.after(player);
            if (playing.has(player)) player.play().catch(() => {});
        }

        const left = book.chapters.filter((c) => c.narrate && !['done', 'queued', 'running'].includes(c.state));
        const minutes = left.reduce((sum, c) => sum + c.chars, 0) / CHARS_PER_MINUTE;
        queueAll.disabled = left.length === 0;
        queueAll.textContent = left.length
            ? `Narrate ${left.length} remaining chapter${left.length === 1 ? '' : 's'}`
            : 'Nothing left to queue';
        queueAll.title = left.length ? `Around ${formatLength(minutes)} of audio` : '';
        const unchecked = book.chapters.filter((c) => c.state === 'done' && !c.review);
        $('polishAll').hidden = unchecked.length === 0;
        $('polishAll').textContent = `Quality pass on ${unchecked.length} finished chapter${unchecked.length === 1 ? '' : 's'}`;
        renderQueueWith();
        renderCast();
        renderTracker();
    }

    // ---- editor -----------------------------------------------------------

    function unsaved() {
        return editing && editorText.value !== editing.saved;
    }

    function closeEditor() {
        editing = null;
        editor.hidden = true;
        editorText.value = '';
        editorState.textContent = '';
        for (const row of chapterList.querySelectorAll('.open')) row.classList.remove('open');
        document.dispatchEvent(new CustomEvent('candy:chapter'));
    }

    function updateMoveButtons() {
        const at = book.chapters.findIndex((c) => c.id === editing.id);
        $('chapterMerge').disabled = $('chapterEarlier').disabled = at <= 0;
        $('chapterLater').disabled = at === book.chapters.length - 1;
        $('chapterDelete').disabled = book.chapters.length === 1;
    }

    async function openEditor(chapter) {
        if (unsaved() && !window.confirm('Discard your unsaved changes to the open chapter?')) return;
        const data = await api(chapterUrl(chapter.id));
        editing = { id: chapter.id, saved: data.text };
        editorTitle.textContent = data.title;
        editorText.value = data.text;
        editorState.textContent = '';
        $('chapterDownload').href = `${chapterUrl(chapter.id)}/text`;
        updateMoveButtons();
        updateTagButton();
        editor.hidden = false;
        renderChapters();
        document.dispatchEvent(new CustomEvent('candy:chapter'));
        editor.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
    }

    async function saveEditor() {
        if (!unsaved()) return;
        const text = editorText.value;
        const next = await api(chapterUrl(editing.id), 'PATCH', { text });
        editing.saved = text;
        showBook(next);
    }

    $('chapterSave').addEventListener('click', () => run($('chapterSave'), async () => {
        await saveEditor();
        editorState.textContent = 'Saved.';
    }));

    $('chapterClose').addEventListener('click', () => {
        if (unsaved() && !window.confirm('Close without saving your changes?')) return;
        closeEditor();
    });

    $('chapterSplit').addEventListener('click', () => run($('chapterSplit'), async () => {
        const at = editorText.selectionStart;
        const before = editorText.value.slice(0, at).trim();
        const after = editorText.value.slice(at).trim();
        if (!before || !after) throw new Error('Put the cursor where the new chapter should start');
        const title = window.prompt('Title of the new chapter:', after.split('\n', 1)[0].slice(0, 80));
        if (!title || !title.trim()) return;
        const next = await api(`${chapterUrl(editing.id)}/split`, 'POST', { before, after, title: title.trim() });
        editing.saved = before;
        editorText.value = before;
        showBook(next);
    }));

    $('chapterMerge').addEventListener('click', () => run($('chapterMerge'), async () => {
        await saveEditor();
        const next = await api(`${chapterUrl(editing.id)}/merge`, 'POST');
        closeEditor();
        showBook(next);
    }));

    for (const [id, by] of [['chapterEarlier', -1], ['chapterLater', 1]]) {
        $(id).addEventListener('click', () => run(null, async () => {
            showBook(await api(`${chapterUrl(editing.id)}/move`, 'POST', { by }));
            updateMoveButtons();
        }));
    }

    $('chapterDelete').addEventListener('click', () => run(null, async () => {
        const { title } = book.chapters.find((c) => c.id === editing.id);
        if (!window.confirm(`Take "${title}" out of the book? Its script is deleted. Audio already made stays in Saved batches.`)) return;
        const next = await api(chapterUrl(editing.id), 'DELETE');
        closeEditor();
        showBook(next);
    }));

    // For llm.js, which edits the open chapter.
    window.CandyEditor = {
        current: () => editing && { id: editing.id, title: editorTitle.textContent },
        selection: () => ({ start: editorText.selectionStart, end: editorText.selectionEnd, text: editorText.value }),
        // While locked, nothing else may change the text under a request or a review.
        lock(on) {
            editorText.readOnly = on;
            for (const id of ['chapterSplit', 'chapterMerge', 'chapterTags']) $(id).disabled = on;
            if (!on && editing) updateMoveButtons();
        },
        async replace(text) {
            editorText.value = text;
            editorState.textContent = '';
            await saveEditor();
        },
    };

    function updateTagButton() {
        const engines = window.CandyEngines;
        $('chapterTags').hidden = !(engines && engines.supportsTags());
    }

    $('chapterTags').addEventListener('click', () => run($('chapterTags'), async () => {
        const id = editing.id;
        editorState.textContent = 'Writing directions… (the first run loads the language model)';
        try {
            const result = await window.CandyEngines.enhance(editorText.value);
            if (!editing || editing.id !== id) return;      // another chapter was opened
            if (result.text !== null) editorText.value = result.text;
            editorState.textContent = `${result.summary} Save to keep them.`;
        } catch (error) {
            editorState.textContent = '';
            throw error;
        }
    }));

    // ---- export -----------------------------------------------------------

    async function loadExport() {
        const id = book.id;
        const status = await api(`${bookUrl(id)}/export`);
        if (!book || book.id !== id) return;
        const finished = exporting && exporting.state === 'building' && status.state === 'ready';
        exporting = status;
        renderExport();
        if (finished) showToast(`'${book.title}' is ready for Storyteller`, 'success');
    }

    function renderExport() {
        const { state, progress, error, export: last } = exporting;
        const building = state === 'building';
        $('exportBtn').disabled = building;
        $('exportTrack').hidden = !building;
        $('exportFill').style.width = `${progress * 100}%`;
        for (const [id, kind] of [['exportEbook', 'ebook'], ['exportAudiobook', 'audiobook']]) {
            $(id).hidden = !last || building;
            $(id).href = `${bookUrl()}/export/${kind}`;
        }
        let text = '';
        if (building) {
            text = `Making the audiobook… ${Math.round(progress * 100)}%`;
        } else if (state === 'failed') {
            text = `The export failed: ${error}`;
        } else if (last) {
            const when = new Date(last.created_at * 1000).toLocaleString();
            text = `${last.chapters} chapter${last.chapters === 1 ? '' : 's'}, ${formatLength(last.seconds / 60)}, made ${when}.`;
            if (last.outdated) text += ' The book has changed since then; export again to include it.';
        }
        $('exportState').textContent = text;
    }

    $('exportBtn').addEventListener('click', () => run($('exportBtn'), async () => {
        await saveEditor();
        await refreshBook();
        const wanted = book.chapters.filter((c) => c.narrate);
        const missing = wanted.filter((c) => c.state !== 'done' && c.state !== 'changed');
        const changed = wanted.filter((c) => c.changed === 'text');
        const recast = wanted.filter((c) => c.changed === 'voice');
        const doubtful = wanted.reduce((sum, c) => sum + ((c.review && c.review.flagged) || 0), 0);
        const notes = [];
        if (doubtful) notes.push(`${doubtful} part${doubtful === 1 ? ' is' : 's are'} still marked with an ear as worth hearing.`);
        if (missing.length && missing.length < wanted.length) {
            notes.push(`${missing.length} of ${wanted.length} chapters are not narrated yet and will be left out.`);
        }
        if (changed.length) {
            notes.push(`${changed.length} chapter${changed.length === 1 ? ' was' : 's were'} edited after being narrated. The ebook gets the new text, the audio stays as it is.`);
        }
        if (recast.length) {
            notes.push(`${recast.length} chapter${recast.length === 1 ? ' has' : 's have'} a different voice chosen since being narrated. The audiobook still has the old one.`);
        }
        if (notes.length && !window.confirm(`${notes.join('\n\n')}\n\nExport anyway?`)) return;
        exporting = await api(`${bookUrl()}/export`, 'POST', {
            include_unnarrated: $('exportAll').checked,
            partial: missing.length > 0 && missing.length < wanted.length,
        });
        renderExport();
    }).then(() => { if (exporting) renderExport(); }));

    // ---- queue ------------------------------------------------------------

    function renderQueueWith() {
        const speaker = describeSpeaker();
        queueWith.textContent = speaker
            ? `Uses your voice and sound settings: ${speaker}.${book && book.chapters.some((c) => c.narrate && c.voice_choice)
                ? ' Chapters with a voice of their own use that instead.' : ''}`
            : 'Choose a voice first.';
    }

    async function addToQueue(chapterIds, restart = false) {
        if (!selectedVoice) throw new Error('Choose a voice first');
        await saveEditor();
        const engines = window.CandyEngines;
        const blocked = engines && engines.blockedReason();
        if (blocked) throw new Error(blocked);
        if (engines) await engines.beforeGenerate();
        const { added } = await api('/queue', 'POST', {
            book_id: book.id,
            chapter_ids: chapterIds,
            settings: { ...readGenerationSettings(), polish: $('queuePolish').checked },
            restart,
        });
        showToast(added ? `${added} chapter${added === 1 ? '' : 's'} queued` : 'Already queued', 'success');
        await loadQueue();
    }

    queueAll.addEventListener('click', () => run(queueAll, () => addToQueue(null)));

    function renderQueue() {
        const waiting = queue.items.length;
        const now = queue.current;
        queueBar.hidden = !waiting && !now;
        queueBadge.textContent = waiting ? `${waiting} ${queue.paused ? 'paused' : 'queued'}` : '';

        const more = now ? waiting - 1 : waiting;
        const tail = more > 0 ? ` · ${more} more after it` : '';
        let text;
        if (now && queue.stopping) {
            text = `Stopping after this chunk: ${now.title}`;
        } else if (now) {
            text = `${now.polishing ? 'Going over' : 'Narrating'} ${now.title}`;
            if (now.total && !now.polishing) text += ` · chunk ${Math.min(now.done + 1, now.total)}/${now.total}`;
            if (now.eta_seconds != null) text += ` · ~${formatDuration(now.eta_seconds)} left`;
            if (now.status) text += ` · ${now.status}`;
            text += tail;
        } else if (queue.paused) {
            text = queue.message || `Paused with ${waiting} chapter${waiting === 1 ? '' : 's'} waiting.`;
        } else {
            text = 'Starting…';
        }
        queueState.textContent = text;
        setIcon(queueToggle, queue.paused ? 'play' : 'pause', queue.paused ? 'Continue' : 'Pause');
        renderReport();
        if (book) renderTracker();
        queueTrack.hidden = !(now && now.total);
        if (now && now.total) queueFill.style.width = `${(now.done / now.total) * 100}%`;
    }

    function renderReport() {
        const { report } = queue;
        const over = !!(report && report.finished_at);
        $('queueReport').hidden = !over;
        if (!over) return;
        const when = new Date(report.finished_at * 1000).toLocaleString();
        const took = formatDuration(report.finished_at - report.started_at);
        const extra = [
            report.improved && `${report.improved} parts improved`,
            report.retries && `${report.retries} ${report.retries === 1 ? 'retry' : 'retries'} after a failure`,
        ].filter(Boolean).join(', ');
        $('queueReportText').textContent = `Finished ${when}, after ${took}. ${report.text}${extra ? ` (${extra})` : ''}`;
        $('queueReportFailed').replaceChildren(...report.failed.map(([title, reason]) => {
            const line = document.createElement('li');
            line.textContent = `${title}: ${reason}`;
            return line;
        }));
    }

    $('queueReportClose').addEventListener('click', () => run($('queueReportClose'), async () => {
        queue = await api('/queue/report', 'DELETE');
        renderQueue();
    }));

    // ---- telling the user it is done --------------------------------------

    function showNotifications(settings) {
        $('notifyDesktop').checked = settings.desktop;
        $('notifyDesktopRow').hidden = !settings.desktop_supported;
        $('notifyPhone').value = settings.phone;
    }

    async function saveNotifications() {
        showNotifications(await api('/notifications', 'PUT', {
            desktop: $('notifyDesktop').checked,
            phone: $('notifyPhone').value.trim(),
        }));
    }

    $('notifyDesktop').addEventListener('change', () => run(null, saveNotifications));
    $('notifySave').addEventListener('click', () => run($('notifySave'), async () => {
        await saveNotifications();
        showToast('Saved', 'success');
    }));
    $('notifyTest').addEventListener('click', () => run($('notifyTest'), async () => {
        await saveNotifications();
        if (!$('notifyPhone').value && ($('notifyDesktopRow').hidden || !$('notifyDesktop').checked)) {
            throw new Error('Choose a way to be told first');
        }
        await api('/notifications/test', 'POST');
        showToast('Test sent. If nothing arrives, check the address and your notification settings.', 'success');
    }));
    api('/notifications').then(showNotifications).catch(() => {});

    async function loadQueue() {
        queue = await api('/queue');
        renderQueue();
        const signature = JSON.stringify([
            queue.current && [queue.current.chapter_id, queue.current.polishing], queue.items.map((i) => i.chapter_id),
            queue.message, queue.report && queue.report.finished_at,
        ]);
        if (signature !== queueSignature) {
            queueSignature = signature;
            await refreshBook();
            loadJobs();
        }
    }

    queueToggle.addEventListener('click', () => run(queueToggle, async () => {
        await api(queue.paused ? '/queue/resume' : '/queue/pause', 'POST');
        await loadQueue();
    }));

    setInterval(() => {
        const active = queue && (queue.current || queue.items.length);
        if (!document.hidden && (active || !panel.hidden)) loadQueue().catch(() => {});
        if (book && exporting && exporting.state === 'building') loadExport().catch(() => {});
    }, POLL_MS);

    document.addEventListener('candy:chunk-redone', () => refreshBook().catch(() => {}));
    document.addEventListener('candy:voice', renderQueueWith);
    document.addEventListener('candy:engine', () => { renderQueueWith(); updateTagButton(); });
    document.addEventListener('candy:tab', (event) => {
        if (event.detail.tab === 'books') loadQueue().catch(() => {});
    });
    window.addEventListener('beforeunload', (event) => {
        if (unsaved()) event.preventDefault();
    });

    loadBooks()
        .then(loadQueue)
        .catch((error) => console.error('Could not load books:', error));
})();
