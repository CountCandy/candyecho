// Shared by every other script: page-wide elements, status messages, theme.

const textArea = document.getElementById('text');
const progressDiv = document.getElementById('progress');
const errorDiv = document.getElementById('error');
const themeToggle = document.getElementById('themeToggle');

const toastContainer = document.getElementById('toastContainer');

function showToast(message, type = 'info') {
    const toast = document.createElement('div');
    toast.className = `toast ${type}`;
    toast.textContent = message;
    toastContainer.appendChild(toast);

    // Remove after animation completes
    setTimeout(() => {
        toast.remove();
    }, 4000);
}

function showProgress(message) {
    progressDiv.textContent = message;
    progressDiv.classList.add('visible');
}

function showError(message) {
    errorDiv.textContent = message;
    errorDiv.classList.add('visible');
}

// Fetches JSON, turning any error response into an Error worth showing.
async function requestJson(url, options) {
    const resp = await fetch(url, options);
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) throw new Error(apiError(data, `Server error: ${resp.status}`));
    return data;
}

// Validation errors carry a list of problems in `detail` rather than a string.
function apiError(data, fallback) {
    const detail = data && data.detail;
    if (Array.isArray(detail)) {
        return detail.map((d) => {
            const field = (d.loc || []).filter((p) => p !== 'body').join('.');
            return field ? `${field}: ${d.msg}` : d.msg;
        }).join('; ') || fallback;
    }
    return detail || fallback;
}

// Theme handling (cycles dark \u2192 light \u2192 candy)
const THEMES = ['dark', 'light', 'candy'];
const THEME_ICONS = { dark: '\uD83C\uDF19', light: '\u2600\uFE0F', candy: '\uD83C\uDF6C' };

function setTheme(theme) {
    if (!THEMES.includes(theme)) theme = 'dark';
    document.documentElement.setAttribute('data-theme', theme);
    themeToggle.textContent = THEME_ICONS[theme];
    themeToggle.title = `Theme: ${theme} \u2014 click to switch`;
    localStorage.setItem('theme', theme);
}

function toggleTheme() {
    const current = document.documentElement.getAttribute('data-theme') || 'dark';
    const next = THEMES[(THEMES.indexOf(current) + 1) % THEMES.length];
    setTheme(next);
}

// Load saved theme or default to dark
const savedTheme = localStorage.getItem('theme') || 'dark';
setTheme(savedTheme);

themeToggle.addEventListener('click', toggleTheme);
