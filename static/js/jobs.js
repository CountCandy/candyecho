// Saved batches on disk.

// --- Saved batches (jobs on disk) ---
const jobsList = document.getElementById('jobsList');
const jobsCount = document.getElementById('jobsCount');
const jobsRefresh = document.getElementById('jobsRefresh');
const JOBS_SHOWN = 5;

function jobLabel(job) {
    const when = new Date((job.created_at || 0) * 1000);
    const stamp = isFinite(when.getTime()) ? when.toLocaleString() : 'unknown time';
    const label = job.settings && job.settings.label;
    return `${label ? `${label} · ` : ''}${stamp} · ${job.voice || 'no voice'}`;
}

function makeJobRow(job) {
    const row = document.createElement('div');
    row.className = 'job-row' + (job.complete ? '' : ' unfinished');

    const head = document.createElement('div');
    head.className = 'job-head';
    const title = document.createElement('span');
    title.className = 'job-title';
    title.textContent = jobLabel(job);
    const state = document.createElement('span');
    state.className = 'job-state';
    const mins = Math.round((job.audio_duration || 0) / 60);
    state.textContent = job.complete
        ? `${job.total} chunk${job.total === 1 ? '' : 's'} · ${mins || '< 1'} min`
        : `${job.done}/${job.total} chunks · unfinished`;
    head.append(title, state);
    row.appendChild(head);

    if (job.preview) {
        const preview = document.createElement('div');
        preview.className = 'job-preview';
        preview.textContent = `“${job.preview}”`;
        row.appendChild(preview);
    }

    const actions = document.createElement('div');
    actions.className = 'job-actions';

    if (job.active) {
        state.textContent = `${job.done}/${job.total} chunks · generating now`;
    } else if (!job.complete && job.done < job.total) {
        const resume = document.createElement('button');
        resume.type = 'button';
        resume.className = 'mini-btn';
        setIcon(resume, 'play', 'Resume');
        resume.addEventListener('click', () => resumeJob(job.id));
        actions.appendChild(resume);
    }

    if (job.done > 0) {
        // Plays the assembled batch in the page; the audio is only fetched
        // when the button is pressed.
        const play = document.createElement('button');
        play.type = 'button';
        play.className = 'mini-btn';
        setIcon(play, 'play', 'Play');
        play.addEventListener('click', () => {
            let player = row.querySelector('audio');
            if (player) {
                player.remove();
                setIcon(play, 'play', 'Play');
                return;
            }
            player = document.createElement('audio');
            player.className = 'job-player';
            player.controls = true;
            player.autoplay = true;
            player.src = `/jobs/${encodeURIComponent(job.id)}/audio?format=wav`;
            row.appendChild(player);
            setIcon(play, 'stop', 'Close player');
        });
        actions.appendChild(play);

        for (const [label, href] of [
            ['WAV', `/jobs/${encodeURIComponent(job.id)}/audio?format=wav`],
            ['MP3', `/jobs/${encodeURIComponent(job.id)}/audio?format=mp3`],
            ['SRT', `/jobs/${encodeURIComponent(job.id)}/subtitles?format=srt`],
        ]) {
            const link = document.createElement('a');
            link.className = 'mini-btn';
            link.href = href;
            link.title = `Download as ${label}`;
            setIcon(link, 'download', label);
            actions.appendChild(link);
        }
    }

    if (job.done > 0) {
        const chunksBtn = document.createElement('button');
        chunksBtn.type = 'button';
        chunksBtn.className = 'mini-btn';
        setIcon(chunksBtn, 'cut', 'Chunks');
        chunksBtn.title = 'Listen to each chunk and redo one that came out badly';
        chunksBtn.addEventListener('click', () => toggleJobChunks(job.id, row, chunksBtn));
        actions.appendChild(chunksBtn);
    }

    const copy = document.createElement('button');
    copy.type = 'button';
    copy.className = 'mini-btn';
    setIcon(copy, 'copy', 'Copy text');
    copy.title = 'Copy the text this batch was made from';
    copy.addEventListener('click', () => copyJobText(job.id, copy));
    actions.appendChild(copy);

    const del = document.createElement('button');
    del.type = 'button';
    del.className = 'mini-btn icon-only';
    setIcon(del, 'trash');
    del.title = 'Delete this batch';
    del.addEventListener('click', () => deleteJob(job.id));
    actions.appendChild(del);

    row.appendChild(actions);
    return row;
}

// Clipboard access needs a secure page (localhost counts). Opened from another
// machine over plain http it does not, so fall back to the old selection trick.
async function copyToClipboard(text) {
    if (navigator.clipboard && window.isSecureContext) {
        await navigator.clipboard.writeText(text);
        return;
    }
    const area = document.createElement('textarea');
    area.value = text;
    area.setAttribute('readonly', '');
    area.style.position = 'fixed';
    area.style.opacity = '0';
    document.body.appendChild(area);
    area.select();
    const ok = document.execCommand('copy');
    area.remove();
    if (!ok) throw new Error('The browser refused to copy');
}

async function copyJobText(jobId, button) {
    const label = button.textContent;
    button.disabled = true;
    try {
        const resp = await fetch(`/jobs/${encodeURIComponent(jobId)}/text`);
        if (!resp.ok) throw new Error('Could not load the text of this batch');
        const data = await resp.json();
        await copyToClipboard(data.text);
        button.textContent = 'Copied';
        if (!data.exact) {
            showToast('Copied. This batch predates saved prompts, so it is the text as prepared for speech, not exactly as typed.', 'info');
        }
        setTimeout(() => { button.textContent = label; }, 1500);
    } catch (e) {
        showToast(e.message, 'error');
    }
    button.disabled = false;
}

async function loadJobs() {
    if (!jobsList) return;
    try {
        const resp = await fetch('/jobs');
        const data = await resp.json();
        const jobs = data.jobs || [];
        jobsList.textContent = '';
        if (jobsCount) {
            const unfinished = jobs.filter((j) => !j.complete).length;
            jobsCount.textContent = jobs.length || '';
            jobsCount.title = unfinished ? `${unfinished} unfinished` : '';
        }
        if (!jobs.length) {
            jobsList.textContent = 'Nothing saved yet — your next batch will appear here.';
            return;
        }
        // Newest first. Only the latest few are shown until asked for the
        // rest, so the list stays short; nothing is deleted.
        const recent = jobs.slice(0, JOBS_SHOWN);
        const older = jobs.slice(JOBS_SHOWN);
        for (const job of recent) jobsList.appendChild(makeJobRow(job));
        if (older.length) {
            const more = document.createElement('button');
            more.type = 'button';
            more.className = 'mini-btn job-more';
            more.textContent = `Show ${older.length} older batch${older.length === 1 ? '' : 'es'}`;
            more.addEventListener('click', () => {
                more.remove();
                for (const job of older) jobsList.appendChild(makeJobRow(job));
            });
            jobsList.appendChild(more);
        }
    } catch (error) {
        console.error('Could not list jobs:', error);
        jobsList.textContent = 'Could not load saved batches.';
    }
}

// --- Per-chunk listen and redo ---

function chunkAudioUrl(jobId, index) {
    // The timestamp defeats caching, so a redone chunk is fetched afresh.
    return `/jobs/${encodeURIComponent(jobId)}/chunks/${index}/audio?t=${Date.now()}`;
}

async function toggleJobChunks(jobId, row, button) {
    const open = row.querySelector('.job-chunks');
    if (open) {
        open.remove();
        button.textContent = 'Chunks';
        return;
    }
    const box = document.createElement('div');
    box.className = 'job-chunks';
    box.textContent = 'Loading chunks…';
    row.appendChild(box);
    button.textContent = 'Hide chunks';
    try {
        const resp = await fetch(`/jobs/${encodeURIComponent(jobId)}`);
        if (!resp.ok) throw new Error(`Server error: ${resp.status}`);
        const job = await resp.json();
        box.textContent = '';
        for (const chunk of job.chunks || []) {
            if (chunk.status === 'done') box.appendChild(makeChunkRow(jobId, chunk, row));
        }
        const hint = document.createElement('p');
        hint.className = 'adv-hint';
        hint.textContent = 'Redo generates another take of that chunk with a new seed and swaps it in. ' +
            'Play and download then use the new take.';
        box.appendChild(hint);
    } catch (error) {
        box.textContent = `Could not load the chunks: ${error.message}`;
    }
}

function makeChunkRow(jobId, chunk, jobRow) {
    const line = document.createElement('div');
    line.className = 'job-chunk';

    const number = document.createElement('span');
    number.className = 'job-chunk-number';
    number.textContent = String(chunk.index + 1);

    const text = document.createElement('span');
    text.className = 'job-chunk-text';
    text.textContent = chunk.text;
    text.title = chunk.text;

    const play = document.createElement('button');
    play.type = 'button';
    play.className = 'mini-btn icon-only';
    setIcon(play, 'play');
    play.title = 'Play this chunk';
    const player = new Audio();
    player.addEventListener('ended', () => { setIcon(play, 'play'); });
    play.addEventListener('click', () => {
        if (!player.paused) {
            player.pause();
            setIcon(play, 'play');
            return;
        }
        if (!player.src) player.src = chunkAudioUrl(jobId, chunk.index);
        player.currentTime = 0;
        player.play().catch(() => {});
        setIcon(play, 'pause');
    });

    const redo = document.createElement('button');
    redo.type = 'button';
    redo.className = 'mini-btn';
    setIcon(redo, 'redo', 'Redo');
    redo.title = 'Generate this chunk again with a new seed';
    redo.addEventListener('click', async () => {
        redo.disabled = true;
        play.disabled = true;
        redo.textContent = 'Redoing…';
        try {
            const resp = await fetch(
                `/jobs/${encodeURIComponent(jobId)}/chunks/${chunk.index}/redo`,
                { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}' }
            );
            const data = await resp.json().catch(() => ({}));
            if (!resp.ok) throw new Error(data.detail || `Server error: ${resp.status}`);
            player.pause();
            player.src = chunkAudioUrl(jobId, chunk.index);
            setIcon(play, 'play');
            // The whole-batch player, if open, is now stale.
            const whole = jobRow.querySelector('.job-player');
            if (whole) whole.src = `/jobs/${encodeURIComponent(jobId)}/audio?format=wav&t=${Date.now()}`;
            showToast(`Chunk ${chunk.index + 1} redone`, 'success');
            document.dispatchEvent(new CustomEvent('candy:chunk-redone'));
        } catch (error) {
            showToast(`Redo failed: ${error.message}`, 'error');
        }
        redo.disabled = false;
        play.disabled = false;
        redo.textContent = 'Redo';
    });

    line.append(number, text);
    if (typeof chunk.voice_match === 'number') {
        const match = document.createElement('span');
        match.className = 'job-chunk-match';
        match.textContent = (chunk.voice_match * 100).toFixed(0) + '%';
        match.title = 'Voice match to the sample';
        line.append(match);
    }
    line.append(play, redo);
    return line;
}

async function deleteJob(id) {
    if (!window.confirm('Delete this batch and its audio for good?')) return;
    try {
        const resp = await fetch(`/jobs/${encodeURIComponent(id)}`, { method: 'DELETE' });
        if (!resp.ok) throw new Error(`Delete failed (${resp.status})`);
        showToast('Batch deleted', 'info');
        loadJobs();
    } catch (error) {
        showToast(error.message || 'Delete failed', 'error');
    }
}

// Resume reuses the same SSE reader as a fresh generation; only the endpoint
// differs, and chunks arrive with their absolute index.
async function resumeJob(id) {
    showToast('Resuming batch…', 'info');
    await runGenerationStream(`/jobs/${encodeURIComponent(id)}/resume`, null);
    loadJobs();
}

if (jobsRefresh) jobsRefresh.addEventListener('click', loadJobs);
document.addEventListener('candy:tab', (event) => {
    // Up to date when opened, but never pulling the list out from under a player.
    if (event.detail.tab === 'batches' && !jobsList.querySelector('audio, .job-chunks')) loadJobs();
});
