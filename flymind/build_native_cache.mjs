// Regenerate after changing connectome inputs. Run with node build_native_cache.mjs.
import { readFileSync, mkdirSync, writeFileSync } from 'node:fs';
import { decodeGraph } from './fly_brain_app/src/codec/graph.js';
import { decodeNeurons } from './fly_brain_app/src/codec/neurons.js';
import { allocBrainMemory, attachBrain } from './fly_brain_app/src/brainsetup.js';
import { parseFlyVis } from './fly_brain_app/src/flyvis.js';
import { DEFAULTS } from './fly_brain_app/src/lif.js';
const pub = new URL('./fly_brain_app/public/', import.meta.url);
const dense = process.argv.includes('--weak-edges');
const out = new URL(dense?'./native_cache_all/':'./native_cache_v2/', import.meta.url);
const bytes = file => readFileSync(new URL(file, pub));
const array = file => Uint8Array.from(bytes(file)).buffer;
const json = file => JSON.parse(bytes(file));
const data = {...decodeNeurons(bytes('data/neurons.flyn')), ...decodeGraph(bytes('data/graph.flyg')), meta:json('data/meta.json')};
const {N, E} = data;
// Never reinterpret float32 as individual signed bytes or convert a Buffer by element.
const sign = new Float32Array(array('data/ntsign.bin'));
const size = new Float32Array(array('data/neuron_size.bin'));
if (size.length !== N || sign.length !== N || !sign.every(s => Math.abs(s) <= 1.001)) throw Error('Invalid float inputs');
const vision = {model:parseFlyVis(array('vision/flyvis.bin'),json('vision/flyvis.json'),json('vision/flyvis_inputs.json')),map:json('vision/flyvis_map.json')};
const mem = allocBrainMemory(data,size,sign,{...json('data/brain_params.json'),...(dense ? {minSyn:1}:{}),gpu:false},1,vision);
const net = await attachBrain(array('lif.wasm'),mem,0,data,101);
const {memory:{buffer},graph,opts} = mem;
const signs = new Float32Array(buffer,graph.sign,N);
const w = new Float32Array(buffer,graph.weights,E);
const indptr = new Int32Array(N+1), indices = new Int32Array(E), weights = new Float32Array(E);
let k=0;
for(let i=0;i<N;i++){
  for(let j=data.indptr[i];j<data.indptr[i+1];j++) if(w[j]!==0){
    indices[k]=data.indices[j]; weights[k++]=w[j];
  }
  indptr[i+1]=k;
}
const params = {...DEFAULTS,...opts};
if(!signs.every(s=>Math.abs(s)<=params.wSyn+1e-5) || !weights.every(Number.isFinite) || k===0) throw Error('Invalid graph');
mkdirSync(out,{recursive:true});
for(const [file,a] of Object.entries({'indptr.i32':indptr,'indices.i32':indices.subarray(0,k),'weights.f32':weights.subarray(0,k),'sign.f32':signs,'thr.f32':net.thr,'bias.f32':net.bias,'side.u8':data.side,'nt.u8':data.nt,'cls.u16':data.cls,'superclass.u8':data.superclass})) {
  writeFileSync(new URL(file,out),a);
}
writeFileSync(new URL('summary.json',out),JSON.stringify({version:2,N,E_raw:E,E_nz:k,params},null,2));
console.log({N,E,k,wSyn:params.wSyn,signs:signs.slice(0,8),biases:net.bias.filter(v=>v!==0).length});
