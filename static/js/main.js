// Page startup. Loaded last.

setTheme(document.documentElement.dataset.theme);
showTab(location.hash.slice(1));
window.addEventListener('hashchange', () => showTab(location.hash.slice(1)));

// Load voices on page load
loadVoices();
loadCleaningRules();
loadVerifyModels();
loadJobs();
subscribeToVoiceEvents();

// Fill the API-instructions panel with this page's actual base URL
(() => {
    const origin = window.location.origin;
    const base = document.getElementById('apiBaseUrl');
    const speech = document.getElementById('apiSpeechUrl');
    if (base) base.textContent = origin;
    if (speech) speech.textContent = origin + '/v1/audio/speech';
    document.querySelectorAll('#apiInstructions .u').forEach((el) => { el.textContent = origin; });
})();
