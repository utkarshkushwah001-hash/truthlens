import * as ort from 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.webgpu.min.mjs';

const REMOTE = 'https://huggingface.co/21amd21/smaug-ai-image-detector-web/resolve/1f7d2da952f86543c6c878450ee8fc82750bd14d/model.onnx';
const MODEL = self.location.hostname === '127.0.0.1' ? '/model.onnx' : REMOTE;
const C=528, area=C*C;
ort.env.wasm.wasmPaths='https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/';
ort.env.wasm.numThreads=1;
let session, engine;
const status = (text) => self.postMessage({status:text});
async function load(preferGpu) {
  if (session) return;
  status('Loading the detector. The first download is 181 MB…');
  const providers = preferGpu && self.navigator.gpu ? ['webgpu','wasm'] : ['wasm'];
  for (const provider of providers) {
    try {
      session = await ort.InferenceSession.create(MODEL,{executionProviders:[provider],graphOptimizationLevel:'disabled'});
      engine=provider;
      return;
    } catch (error) { console.warn('TruthLens runtime unavailable:', provider, error); }
  }
  throw new Error('The detector could not load. Check your connection and try a recent browser.');
}
function inputs(bitmap, centerOnly) {
  const short=Math.min(bitmap.width,bitmap.height);
  const factor=Math.max(C,Math.min(576,short))/short;
  const w=Math.max(C,Math.round(bitmap.width*factor)),h=Math.max(C,Math.round(bitmap.height*factor));
  const x=(w-C)>>1,y=(h-C)>>1;
  const spots=centerOnly?[[x,y]]:w>=h?[[0,y],[x,y],[w-C,y]]:[[x,0],[x,y],[x,h-C]];
  const ctx=new OffscreenCanvas(C,C).getContext('2d',{alpha:false,willReadFrequently:true});
  ctx.imageSmoothingQuality='high';
  return function* () {
    for (const [left,top] of spots) {
      ctx.fillStyle='#000';ctx.fillRect(0,0,C,C);
      ctx.drawImage(bitmap,-left,-top,w,h);
      const rgba=ctx.getImageData(0,0,C,C).data;
      const data=new Float32Array(3*area);
      for (let p=0;p<area;p++){data[p]=rgba[4*p]/255;data[area+p]=rgba[4*p+1]/255;data[2*area+p]=rgba[4*p+2]/255;}
      yield new ort.Tensor('float32',data,[1,3,C,C]);
    }
  };
}
async function run(bitmap) {
  let sum=0,i=0;
  const centerOnly = engine === 'wasm';
  const count = centerOnly ? 1 : 3;
  for (const pixels of inputs(bitmap, centerOnly)()) {
    status(`Analyzing image (${++i}/${count})…`);
    try {
      const {logits}=await session.run({pixels});
      const value=Number(logits?.data[0]);
      logits?.dispose();
      if (!Number.isFinite(value)) throw new Error('Invalid detector result');
      sum+=value;
    } finally {pixels.dispose();}
  }
  return 1/(1+Math.exp(-sum/i));
}
self.onmessage = async ({data:{bitmap}}) => {
  try {
    await load(true);
    let score;
    try { score=await run(bitmap); }
    catch (error) {
      if (engine!=='webgpu') throw error;
      try {await session.release();} catch {}
      session=undefined; await load(false); score=await run(bitmap);
    }
    self.postMessage({score,engine});
  } catch(error) {
    console.warn('TruthLens analysis failed:',error);
    self.postMessage({error:'No result. The detector could not finish on this device. Try a current desktop browser.'});
  } finally { bitmap.close(); }
};
