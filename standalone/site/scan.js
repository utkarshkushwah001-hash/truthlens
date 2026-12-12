function beginScan(kind, preview, meter, label) {
  const key = 'truthlens-duration-' + kind;
  const start = performance.now();
  const estimate = Number(sessionStorage.getItem(key)) || ({photo:30000,ocr:6000,text:4000})[kind];
  let done = false;
  preview.classList.add('scanning');
  meter.hidden = false;
  function update() {
    meter.value = Math.min(96, Math.floor(100 * (1 - Math.exp(-1.7*(performance.now()-start)/estimate))));
    preview.style.setProperty('--scan-blur', (6 * (1 - meter.value / 100)).toFixed(2) + 'px');
    label.textContent = 'Estimated progress · ' + meter.value + '%';
  }
  update();
  const timer = setInterval(update, 160);
  return {finish(ok) {
    if (done) return;
    done = true;
    clearInterval(timer);
    preview.classList.remove('scanning');
    if (ok) {
      sessionStorage.setItem(key, Math.max(200, performance.now()-start));
      meter.value = 100;
      label.textContent = 'Complete · 100%';
    } else { meter.hidden = true; label.textContent = ''; }
  }};
}
