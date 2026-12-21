'use strict';

const tabs = Array.from(document.querySelectorAll('[role=tab]'));
function selectTab(active) {
  for (const tab of tabs) {
    const selected = tab === active;
    tab.setAttribute('aria-selected', String(selected));
    tab.tabIndex = selected ? 0 : -1;
    document.getElementById(tab.getAttribute('aria-controls')).hidden = !selected;
  }
}
tabs.forEach((tab, index) => {
  tab.addEventListener('click', () => selectTab(tab));
  tab.addEventListener('keydown', event => {
    const keys = {ArrowLeft: (index + tabs.length - 1) % tabs.length, ArrowRight: (index + 1) % tabs.length,
      Home: 0, End: tabs.length - 1};
    if (!Object.hasOwn(keys, event.key)) return;
    event.preventDefault();
    const next = tabs[keys[event.key]];
    selectTab(next);
    next.focus();
  });
});
selectTab(tabs[0]);
document.querySelector('[role=tablist]').hidden = false;

const copy = document.getElementById('copy');
if (navigator.clipboard) {
  copy.hidden = false;
  copy.addEventListener('click', async () => {
    const feedback = document.getElementById('feedback');
    try {
      await navigator.clipboard.writeText(document.getElementById('commands').textContent);
      feedback.textContent = 'Copied';
    } catch {
      feedback.textContent = 'Select the commands and copy manually.';
    }
  });
}
