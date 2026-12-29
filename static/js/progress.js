// Generation progress: rock-candy loading bar, flavor text, time left.

// --- Generation loading bar (candy flavor text + rock-candy crust) ---
const genProgress = document.getElementById('genProgress');
const genTrack = document.getElementById('genTrack');
const genReveal = document.getElementById('genReveal');
const genFlavor = document.getElementById('genFlavor');
const genPercent = document.getElementById('genPercent');

// --- Rock-candy crust: a deterministic crystal field drawn once as inline SVG,
// then revealed left->right by growing the clip window (see setGenPercent). ---
function mulberry32(a) {
    return function () {
        a |= 0; a = a + 0x6D2B79F5 | 0;
        let t = Math.imul(a ^ a >>> 15, 1 | a);
        t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
        return ((t ^ t >>> 14) >>> 0) / 4294967296;
    };
}
const _cClamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const _cLerp = (a, b, t) => a + (b - a) * t;
// The sugar's colours belong to the theme: --crust-1 to --crust-3 flow along the
// stick, --gem marks the milestones. All are #rrggbb.
const _cssColor = (name) => {
    const hex = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
    return [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));
};
let _CRUST_STOPS = [];
function readCrustColors() {
    _CRUST_STOPS = [[0, _cssColor('--crust-1')], [0.5, _cssColor('--crust-2')], [1, _cssColor('--crust-3')]];
}
function _colorAt(t) {
    t = _cClamp(t, 0, 1);
    for (let i = 1; i < _CRUST_STOPS.length; i++) {
        if (t <= _CRUST_STOPS[i][0]) {
            const [t0, c0] = _CRUST_STOPS[i - 1], [t1, c1] = _CRUST_STOPS[i];
            const k = (t - t0) / (t1 - t0);
            return [_cLerp(c0[0], c1[0], k), _cLerp(c0[1], c1[1], k), _cLerp(c0[2], c1[2], k)];
        }
    }
    return _CRUST_STOPS[_CRUST_STOPS.length - 1][1];
}
const _cRgba = (c, a) => 'rgba(' + (c[0] | 0) + ',' + (c[1] | 0) + ',' + (c[2] | 0) + ',' + a + ')';
const _cShade = (c, f) => [_cClamp(c[0] * f, 0, 255), _cClamp(c[1] * f, 0, 255), _cClamp(c[2] * f, 0, 255)];
const _cMix = (c, d, t) => [_cLerp(c[0], d[0], t), _cLerp(c[1], d[1], t), _cLerp(c[2], d[2], t)];

// One faceted quartz-like crystal: body + lit facet + shadow facet + tip glint.
function _crystal(cx, cy, size, rot, base, rng) {
    const w = size * (0.46 + 0.34 * rng()), h = size * (1.05 + 0.75 * rng());
    const jg = (rng() - 0.5) * 0.18;
    const bottom = [w * 0.10 * jg, h / 2];
    const P = [[0, -h / 2], [w / 2, -h * 0.20], [w * 0.40, h * 0.30], bottom, [-w * 0.40, h * 0.28], [-w / 2, -h * 0.18]];
    const fmt = (p) => p[0].toFixed(1) + ',' + p[1].toFixed(1);
    const body = P.map(fmt).join(' ');
    const litFace = [P[0], P[5], P[4], bottom].map(fmt).join(' ');
    const shFace = [P[0], P[1], P[2], bottom].map(fmt).join(' ');
    const lit = _cShade(base, 1.28), dk = _cShade(base, 0.72);
    let g = '<g transform="translate(' + cx.toFixed(1) + ',' + cy.toFixed(1) + ') rotate(' + rot.toFixed(1) + ')">';
    g += '<polygon points="' + body + '" fill="' + _cRgba(base, 0.60) + '" stroke="' + _cRgba(_cShade(base, 1.5), 0.7) + '" stroke-width="0.5"/>';
    g += '<polygon points="' + litFace + '" fill="' + _cRgba(lit, 0.55) + '"/>';
    g += '<polygon points="' + shFace + '" fill="' + _cRgba(dk, 0.5) + '"/>';
    if (rng() > 0.45) {
        const gl = (w * 0.16).toFixed(1);
        g += '<polygon points="0,' + (-h / 2).toFixed(1) + ' ' + gl + ',' + (-h * 0.24).toFixed(1) + ' ' + (-gl) + ',' + (-h * 0.24).toFixed(1) + '" fill="rgba(255,255,255,0.75)"/>';
    }
    return g + '</g>';
}

function buildCrustSVG(W, H) {
    const rng = mulberry32(0x1F5A2C);       // fixed seed -> stable crust for a given width
    const cy = H / 2, stickH = 5;
    let s = '<svg class="gen-crust" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ' + W + ' ' + H
        + '" preserveAspectRatio="none" style="width:' + W + 'px;height:100%">'
        + '<defs>'
        + '<linearGradient id="genCore" x1="0" x2="1">'
        + _CRUST_STOPS.map(([at, c]) => '<stop offset="' + at + '" stop-color="' + _cRgba(c, 1) + '"/>').join('')
        + '</linearGradient>'
        + '<filter id="genSoft" x="-20%" y="-60%" width="140%" height="220%"><feGaussianBlur stdDeviation="2.6"/></filter>'
        + '</defs>';
    // Coated spine (a soft glow copy + the solid core) spanning the full stick;
    // the outer clip window decides how much of it shows.
    s += '<rect x="0" y="' + (cy - 8) + '" width="' + W + '" height="16" rx="8" fill="url(#genCore)" opacity="0.4" filter="url(#genSoft)"/>';
    s += '<rect x="0" y="' + (cy - stickH / 2) + '" width="' + W + '" height="' + stickH + '" rx="' + (stickH / 2) + '" fill="url(#genCore)"/>';

    // Dense crystal field across the whole stick; small grains first, big last.
    const crystals = [];
    const STEP = 6.2;
    for (let x = 2; x <= W; x += STEP) {
        const per = 2 + Math.floor(rng() * 2);
        for (let k = 0; k < per; k++) {
            const cxj = x + (rng() - 0.5) * STEP * 1.7;
            const size = 3 + Math.pow(rng(), 1.9) * 12;
            const spread = 3 + (size / 15) * 7 + rng() * 5;
            const cyj = cy + (rng() < 0.5 ? -1 : 1) * rng() * spread;
            const rot = (rng() - 0.5) * 80;
            let base = _colorAt(cxj / W);
            base = _cShade(base, 0.82 + rng() * 0.4);
            if (rng() < 0.10) base = _cMix(base, [235, 255, 248], 0.55);  // occasional white sparkle grain
            crystals.push({ x: cxj, y: cyj, size, rot, base });
        }
    }
    crystals.sort((a, b) => a.size - b.size);
    for (const c of crystals) s += _crystal(c.x, c.y, c.size, c.rot, c.base, rng);

    // Larger milestone gem at every 5% mark, on top with a soft glow.
    const gem = _cssColor('--gem');
    for (let i = 1; i <= 20; i++) {
        const px = W * (i * 5) / 100;
        const mr = mulberry32(0x7EA1 + i * 997);
        const size = 18 + mr() * 4;          // a little bigger than the crust crystals
        const rot = (mr() - 0.5) * 34;
        const y = cy - 2 - mr() * 3;
        s += '<ellipse cx="' + px.toFixed(1) + '" cy="' + cy + '" rx="' + (size * 0.72).toFixed(1) + '" ry="' + (size * 0.85).toFixed(1) + '" fill="' + _cRgba(gem, 0.3) + '" filter="url(#genSoft)"/>';
        s += _crystal(px, y, size, rot, gem, mr);
    }
    return s + '</svg>';
}

function buildGenCrust() {
    if (!genTrack || !genReveal) return;
    const W = Math.max(1, Math.round(genTrack.clientWidth));
    readCrustColors();
    genReveal.innerHTML = buildCrustSVG(W, 42);
}

// The big stick of rock candy in the page's header, made of the same crystals.
function drawRockCandy() {
    const box = document.getElementById('rockCandy');
    if (!box) return;
    readCrustColors();
    const W = 760, H = 330, rng = mulberry32(0x5CA9D1);
    const gem = _cssColor('--gem');
    // Lies at a slant, from the bare stick at the lower left into the crust.
    const at = (t) => [t * W, H - t * H * 0.8];
    const [x0, y0] = at(0), [x1, y1] = at(1);
    const length = Math.hypot(x1 - x0, y1 - y0);
    const across = [(y0 - y1) / length, (x1 - x0) / length];
    const crystals = [];
    for (let i = 0; i < 330; i++) {
        const t = 0.26 + 0.8 * rng();
        const taper = Math.min(1, Math.sqrt((t - 0.255) * 6));          // rounds off onto the stick
        const off = (rng() + rng() - 1) * 60 * taper;
        const x = at(t)[0] + off * across[0];
        const y = at(t)[1] + off * across[1];
        const size = (14 + Math.pow(rng(), 2) * 44) * (0.45 + 0.55 * taper);
        let base = _cShade(_colorAt((t - 0.26) / 0.74), 0.85 + rng() * 0.35);
        const pick = rng();
        if (pick < 0.07) base = gem;
        else if (pick < 0.17) base = _cMix(base, [255, 250, 245], 0.6);
        crystals.push({ x, y, size, rot: -22 + off * 0.9 + (rng() - 0.5) * 50, base });
    }
    crystals.sort((a, b) => a.size - b.size);
    box.innerHTML = '<svg viewBox="0 0 ' + W + ' ' + H + '" xmlns="http://www.w3.org/2000/svg">'
        + '<line x1="' + (x0 - 60) + '" y1="' + (y0 + 17) + '" x2="' + x1 + '" y2="' + y1 + '" stroke="var(--stick-shade)" stroke-width="15" stroke-linecap="round"/>'
        + '<line x1="' + (x0 - 60) + '" y1="' + (y0 + 14) + '" x2="' + x1 + '" y2="' + (y1 - 3) + '" stroke="var(--stick)" stroke-width="9" stroke-linecap="round"/>'
        + crystals.map((c) => _crystal(c.x, c.y, c.size, c.rot, c.base, rng)).join('') + '</svg>';
}

document.addEventListener('candy:theme', () => {
    drawRockCandy();
    if (genProgress && genProgress.classList.contains('visible')) buildGenCrust();
});

// Rotating flavor text shown while a batch is cooking. The first five are the
// headline messages; the rest are extra puns to keep long batches sweet.
const FLAVOR_MESSAGES = [
    'Melting the raw data into a workable syrup…',
    'Sorting the soundbytes into flavor profiles…',
    'Tempering the tone for that perfect chocolatey smoothness…',
    'Balancing the sweet highs and sour lows…',
    'Putting a cherry on top of the final output…',
    'Pulling the taffy until every vowel stretches just right…',
    'Dusting the consonants with a little powdered sugar…',
    'Letting the syllables set in the candy mould…',
];

let flavorTimer = null;
let flavorIdx = 0;
let genTotalChunks = 0;

function setGenFlavor(msg, animate = true) {
    if (!genFlavor) return;
    if (!animate) { genFlavor.textContent = msg; return; }
    genFlavor.classList.add('swap');           // fade out
    setTimeout(() => {
        genFlavor.textContent = msg;
        genFlavor.classList.remove('swap');    // fade back in
    }, 300);
}

function setGenPercent(pct) {
    const clamped = Math.max(0, Math.min(100, pct));
    if (genReveal) genReveal.style.width = `${clamped}%`;   // grow the crust's clip window
    if (genPercent) genPercent.textContent = `${Math.round(clamped)}%`;
}

function startGenProgress(totalChunks) {
    genTotalChunks = totalChunks > 0 ? totalChunks : 0;
    flavorIdx = 0;
    if (genProgress) {
        genProgress.classList.add('visible');
        genProgress.setAttribute('aria-hidden', 'false');
    }
    buildGenCrust();                 // needs the track to be visible to measure its width
    setGenFlavor(FLAVOR_MESSAGES[0], false);
    setGenPercent(0);
    if (flavorTimer) clearInterval(flavorTimer);
    flavorTimer = setInterval(() => {
        flavorIdx = (flavorIdx + 1) % FLAVOR_MESSAGES.length;
        setGenFlavor(FLAVOR_MESSAGES[flavorIdx]);
    }, 2600);
}

// Rebuild the crust at the new width if the window resizes mid-generation.
let _crustResizeTimer = null;
window.addEventListener('resize', () => {
    if (!genProgress || !genProgress.classList.contains('visible')) return;
    clearTimeout(_crustResizeTimer);
    _crustResizeTimer = setTimeout(buildGenCrust, 150);
});

function updateGenProgressFromChunk(index) {
    if (genTotalChunks > 0) setGenPercent(((index + 1) / genTotalChunks) * 100);
}

function stopFlavorRotation() {
    if (flavorTimer) { clearInterval(flavorTimer); flavorTimer = null; }
}

// --- Remaining-time estimate ---
const genEta = document.getElementById('genEta');

function formatDuration(seconds) {
    if (!isFinite(seconds) || seconds < 0) return '';
    if (seconds < 60) return `${Math.round(seconds)}s`;
    const mins = Math.round(seconds / 60);
    if (mins < 60) return `${mins} min`;
    const hours = Math.floor(mins / 60);
    const rem = mins % 60;
    return rem ? `${hours}h ${rem}m` : `${hours}h`;
}

function setGenEta(data) {
    if (!genEta) return;
    if (!data || data.eta_seconds == null) { genEta.textContent = ''; return; }
    const pace = data.seconds_per_chunk ? ` · ${data.seconds_per_chunk}s/chunk` : '';
    genEta.textContent = `~${formatDuration(data.eta_seconds)} left${pace}`;
}

function clearGenEta() {
    if (genEta) genEta.textContent = '';
}

function finishGenProgress(message) {
    stopFlavorRotation();
    clearGenEta();
    setGenPercent(100);
    setGenFlavor(message);
}

function hideGenProgress() {
    stopFlavorRotation();
    clearGenEta();
    if (genProgress) {
        genProgress.classList.remove('visible');
        genProgress.setAttribute('aria-hidden', 'true');
    }
    if (genReveal) genReveal.style.width = '0%';
    if (genPercent) genPercent.textContent = '0%';
}
