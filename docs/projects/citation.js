const citationBox = document.querySelector('.citation-box');
const citationCode = citationBox.querySelector('code');
const copyButton = citationBox.querySelector('.citation-copy');
const copyLabel = copyButton.querySelector('.copy-label');
const copyStatus = citationBox.querySelector('.citation-status');
let resetMessage;

copyButton.hidden = false;
copyButton.addEventListener('click', async () => {
  window.clearTimeout(resetMessage);
  copyStatus.classList.remove('manual-copy');
  copyStatus.textContent = '';

  try {
    await navigator.clipboard.writeText(citationCode.textContent);
    copyButton.classList.add('is-copied');
    copyLabel.textContent = 'Copied';
    copyStatus.textContent = 'BibTeX copied to the clipboard.';
    resetMessage = window.setTimeout(() => {
      copyButton.classList.remove('is-copied');
      copyLabel.textContent = 'Copy';
      copyStatus.textContent = '';
    }, 2000);
  } catch {
    const range = document.createRange();
    range.selectNodeContents(citationCode);
    const selection = window.getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    copyButton.classList.remove('is-copied');
    copyLabel.textContent = 'Copy';
    copyStatus.classList.add('manual-copy');
    copyStatus.textContent = 'BibTeX selected. Use your keyboard’s copy shortcut.';
  }
});
