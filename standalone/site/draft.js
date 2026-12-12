const el = id => document.getElementById(id);
let previewUrl;
async function run(kind, url, options, display) {
  el('controls').disabled = true;
  el('result').textContent = '';
  const scan = beginScan(kind, el('preview'), el('meter'), el('percent'));
  try {
    const response = await fetch(url, options);
    const data = await response.json();
    if (!response.ok) throw Error(data.error || 'Analysis failed.');
    display(data);
    scan.finish(true);
  } catch (e) { scan.finish(false); el('result').textContent = e.message; }
  finally {
    el('controls').disabled = false;
    if (kind === 'text' && document.activeElement === document.body) {
      el('result').focus();
    }
  }
}
el('shot').onchange = () => {
  const file = el('shot').files[0];
  el('shotName').textContent = file?.name || '';
  if(previewUrl) URL.revokeObjectURL(previewUrl);
  el('preview').hidden = true;
  if (!file) return;
  if (file.size > 10 * 1024 * 1024) {
    el('result').textContent = 'Select a screenshot under 10 MB.';
    return;
  }
  previewUrl = URL.createObjectURL(file);
  el('preview').querySelector('img').src = previewUrl;
  el('preview').hidden = false;
  const body = new FormData(); body.append('image', file);
  run('ocr','/ocr',{method:'POST',body}, data => {
    if (data.text) el('draft').value = data.text;
    el('result').textContent = data.text ? 'Review the extracted text before validating.' : 'No readable text found. Try another screenshot or paste the draft.';
  });
};
el('check').onclick = () => run('text','/analyze-text',{
  method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({
    text: el('draft').value,
    original: el('original').value
  })
},data => {
  const result = el('result');
  const summary = data.verdict === 'Human-like'
    ? 'No strong AI-generation signal. Editing history unknown.'
    : data.verdict + '. Editing history unknown.';
  if (data.ensemble) {
    result.textContent = data.ensemble.flagged
      ? 'Elevated AI-generation signal. Editing history unknown.'
      : 'No strong AI-generation signal. Editing history unknown.';
  } else {
    result.textContent = 'Single-detector fallback: ' + summary;
  }
  const score = document.createElement('p');
  score.textContent = 'RoBERTa model score: ' + data.score + '/100.';
  result.append(score);
  const details = document.createElement('p');
  details.textContent = data.research
    ? 'Fast-DetectGPT discrepancy: ' + data.research.discrepancy +
      ' (higher leans AI-like). Binoculars ratio: ' + data.research.binoculars +
      ' (lower leans AI-like). These experimental local scores have no validated cutoff for this model pair.'
    : 'Additional research scores are unavailable for this run.';
  result.append(details);
  const confidence = document.createElement('p');
  confidence.textContent = 'Authorship probability unavailable. The detector scores need calibration on representative answers.';
  result.append(confidence);
  for (const [field, comparison] of Object.entries(data.comparisons || {})) {
    const section = document.createElement('details');
    const title = document.createElement('summary');
    const label = field === 'original' ? 'Original draft' : 'AI reference answer';
    title.textContent = label + ' · ' + comparison.wording_match + '% wording match';
    section.append(title);
    const note = document.createElement('p');
    note.textContent = 'Literal wording comparison. Shared wording alone cannot establish authorship.' +
      (comparison.limited ? ' Compared the first 1,500 words of each answer.' : '');
    section.append(note);
    const changes = document.createElement('ul');
    for (const edit of comparison.edits) {
      const entry = document.createElement('li');
      const before = edit.before ? 'Reference: ' + edit.before : 'Reference: (no text)';
      const after = edit.after ? 'Submitted: ' + edit.after : 'Submitted: (no text)';
      entry.textContent = before + ' → ' + after + (edit.excerpt ? ' (excerpt)' : '');
      changes.append(entry);
    }
    if (comparison.edit_count) section.append(changes);
    if (comparison.edit_count > comparison.edits.length) {
      const count = document.createElement('p');
      count.textContent = 'Showing the first ' + comparison.edits.length + ' of ' + comparison.edit_count + ' changed passages.';
      section.append(count);
    }
    result.append(section);
  }
});

el('examples').addEventListener('toggle', async function () {
  const list = el('exampleList');
  if (!this.open || list.childElementCount) return;
  try {
    const response = await fetch('/detector-demo');
    if (!response.ok) throw Error();
    const examples = await response.json();
    list.replaceChildren();
    for (const example of examples) {
      const block = document.createElement('section');
      const heading = document.createElement('h3');
      heading.textContent = example.prompt;
      block.append(heading);
      for (const author of ['ai','human']) {
        const text = document.createElement('blockquote');
        text.textContent = example[author];
        const label = document.createElement('p');
        const r = example[author+'_result'];
        label.textContent = (author === 'ai' ? 'AI-written test response' : example.source) +
          ' — RoBERTa ' + r.score + '/100 · discrepancy ' + r.research.discrepancy +
          ' · Binoculars ' + r.research.binoculars;
        block.append(text,label);
      }
      list.append(block);
    }
  } catch { list.textContent = 'Example results could not be loaded. Close and reopen to retry.'; }
});
