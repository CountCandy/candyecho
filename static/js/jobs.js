// Saved batches on disk.

// --- Saved batches (jobs on disk) ---
const jobsList = document.getElementById('jobsList');
const jobsCount = document.getElementById('jobsCount');
const jobsRefresh = document.getElementById('jobsRefresh');

function jobLabel(job) {
    const when = new Date((job.created_at || 0) * 1000);
    const stamp = isFinite(when.getTime()) ? when.toLocaleString() : 'unknown time';
    return `${stamp} · ${job.voice || 'no voice'}`;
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
        ? `${job.total} chunks · ${mins} min`
        : `${job.done}/${job.total} chunks · unfinished`;
    head.append(title, state);
    row.appendChild(head);

    const actions = document.createElement('div');
    actions.className = 'job-actions';

    if (!job.complete && job.done < job.total) {
        const resume = document.createElement('button');
        resume.type = 'button';
        resume.className = 'mini-btn';
        resume.textContent = '▶ Resume';
        resume.addEventListener('click', () => resumeJob(job.id));
        actions.appendChild(resume);
    }

    if (job.done > 0) {
        for (const [label, href] of [
            ['⬇ WAV', `/jobs/${encodeURIComponent(job.id)}/audio?format=wav`],
            ['⬇ MP3', `/jobs/${encodeURIComponent(job.id)}/audio?format=mp3`],
            ['⬇ SRT', `/jobs/${encodeURIComponent(job.id)}/subtitles?format=srt`],
        ]) {
            const link = document.createElement('a');
            link.className = 'mini-btn';
            link.href = href;
            link.textContent = label;
            actions.appendChild(link);
        }
    }

    const del = document.createElement('button');
    del.type = 'button';
    del.className = 'mini-btn';
    del.textContent = '🗑';
    del.title = 'Delete this batch';
    del.addEventListener('click', () => deleteJob(job.id));
    actions.appendChild(del);

    row.appendChild(actions);
    return row;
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
            jobsCount.textContent = jobs.length
                ? `(${jobs.length}${unfinished ? `, ${unfinished} unfinished` : ''})`
                : '';
        }
        if (!jobs.length) {
            jobsList.textContent = 'Nothing saved yet — your next batch will appear here.';
            return;
        }
        for (const job of jobs) jobsList.appendChild(makeJobRow(job));
    } catch (error) {
        console.error('Could not list jobs:', error);
        jobsList.textContent = 'Could not load saved batches.';
    }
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
