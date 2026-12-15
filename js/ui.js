const el = (id) => document.getElementById(id);
let worker, objectUrl;
const status = (value) => { el('status').textContent = value; };
function busy(value) {
  el('image').disabled = el('analyze').disabled = value;
  el('progress').hidden = !value;
}
async function imageType(file) {
  const b = new Uint8Array(await file.slice(0,12).arrayBuffer());
  if (b[0] === 255 && b[1] === 216 && b[2] === 255) return 'image/jpeg';
  if ([137,80,78,71,13,10,26,10].every((v,i) => v === b[i])) return 'image/png';
  const ascii = (s,e) => String.fromCharCode(...b.slice(s,e));
  if (ascii(0,4)==='RIFF' && ascii(8,12)==='WEBP') return 'image/webp';
  return '';
}
el('image').addEventListener('change', () => {
  if (objectUrl) URL.revokeObjectURL(objectUrl);
  el('preview').removeAttribute('src'); el('preview').hidden = true;
  el('result').hidden = true;
  el('detail').textContent = el('image').files[0]?.name || 'No image selected.';
  status('');
});
el('form').addEventListener('submit', async (event) => {
  event.preventDefault();
  if (el('analyze').disabled) return;
  const file = el('image').files[0];
  if (!file) return;
  el('result').hidden = true;
  if (file.size > 10 * 1024 * 1024) return status('Choose a file no larger than 10 MiB.');
  busy(true);
  let bitmap;
  try {
    const kind = await imageType(file);
    if (!kind) throw new Error('Choose a valid JPG, PNG or WebP image.');
    bitmap = await createImageBitmap(file, {imageOrientation:'from-image'}).catch(() => {throw new Error('This image could not be opened. Try another file.');});
    const {width:w,height:h} = bitmap;
    if (w*h > 40_000_000 || Math.max(w,h)/Math.min(w,h)>64) throw new Error('This image is too large or too wide to analyze.');
    if (objectUrl) URL.revokeObjectURL(objectUrl);
    objectUrl = URL.createObjectURL(file);
    el('preview').src = objectUrl; el('preview').hidden = false;
    el('detail').textContent = `${file.name} · ${w} × ${h} · ${Math.ceil(file.size / 1024)} KiB`;
    if (!worker) {
      worker = new Worker(new URL('detector.js', import.meta.url), {type:'module'});
      worker.onerror = () => {worker.terminate();worker=undefined;busy(false);status('The detector could not start in this browser. Try current Chrome or Edge.');};
      worker.onmessage = ({data}) => {
        if (data.status) return status(data.status);
        busy(false);
        if (data.error) { status(data.error); return; }
        const s = data.score;
        el('verdict').textContent = s > 0.6 ? 'Likely AI-generated' : s < 0.4 ? 'Likely real' : 'Inconclusive';
        el('score').textContent = `Raw AI score: ${s.toFixed(4)} on a 0–1 scale · ${data.engine === 'webgpu' ? 'WebGPU · 3 views' : 'WebAssembly · center view'}`;
        el('result').hidden = false;
        status('Analysis complete.');
      };
    }
    status('Preparing detector…');
    worker.postMessage({bitmap},[bitmap]); bitmap=undefined;
  } catch (error) { bitmap?.close();busy(false);status(error.message); }
});
