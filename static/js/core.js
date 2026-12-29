// Shared by every other script: page-wide elements, status messages, tabs, colours.

const textArea = document.getElementById('text');
const progressDiv = document.getElementById('progress');
const errorDiv = document.getElementById('error');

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

// Sets a button's icon (see icons.css) and, if given, its text.
function setIcon(node, icon, text) {
    if (icon) node.dataset.icon = icon;
    else delete node.dataset.icon;
    if (text !== undefined) node.textContent = text;
}

// --- Tabs. The open one is kept in the address, so a reload returns to it. ---
const tabButtons = [...document.querySelectorAll('.tab')];

// Opens a tab, scrolled to the element with the id `at` if there is one.
function showTab(name, at) {
    if (!tabButtons.some((b) => b.dataset.tab === name)) name = 'speak';
    for (const button of tabButtons) {
        const on = button.dataset.tab === name;
        button.setAttribute('aria-selected', String(on));
        button.tabIndex = on ? 0 : -1;
        document.getElementById(`tab-${button.dataset.tab}`).hidden = !on;
        if (on) button.parentElement.scrollLeft = button.offsetLeft - 60;   // on a phone they overflow
    }
    history.replaceState(null, '', name === 'speak' ? location.pathname : `#${name}`);
    const target = at && document.getElementById(at);
    if (target) target.scrollIntoView({ block: 'start' });
    document.dispatchEvent(new CustomEvent('candy:tab', { detail: { tab: name } }));
}

for (const button of tabButtons) {
    button.addEventListener('click', () => showTab(button.dataset.tab));
    button.addEventListener('keydown', (event) => {
        const step = { ArrowRight: 1, ArrowLeft: -1 }[event.key];
        if (!step) return;
        const next = tabButtons[(tabButtons.indexOf(button) + step + tabButtons.length) % tabButtons.length];
        showTab(next.dataset.tab);
        next.focus();
    });
}
for (const link of document.querySelectorAll('[data-go]')) {
    link.addEventListener('click', () => showTab(link.dataset.go, link.dataset.at));
}

// --- Colours. index.html applies the saved choice before the first paint. ---
const THEMES = { turquoise: 'Turquoise', cherry: 'Black cherry', peppermint: 'Peppermint', caramel: 'Salted caramel' };
const themePicker = document.getElementById('themePicker');

function setTheme(theme) {
    document.documentElement.dataset.theme = theme;
    localStorage.setItem('theme', theme);
    for (const swatch of themePicker.children) {
        swatch.setAttribute('aria-pressed', String(swatch.dataset.theme === theme));
    }
    document.dispatchEvent(new CustomEvent('candy:theme'));
}

for (const [theme, name] of Object.entries(THEMES)) {
    const swatch = document.createElement('button');
    swatch.type = 'button';
    swatch.className = 'theme-swatch';
    swatch.dataset.theme = theme;       // colours itself from that theme's variables
    swatch.title = name;
    swatch.setAttribute('aria-label', name);
    swatch.addEventListener('click', () => setTheme(theme));
    themePicker.appendChild(swatch);
}
