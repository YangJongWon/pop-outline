import {mkdir,copyFile,readdir} from 'node:fs/promises';
import {fileURLToPath} from 'node:url';
const root=new URL('../',import.meta.url),source=new URL('node_modules/onnxruntime-web/dist/',root),target=new URL('web/vendor/',root);
await mkdir(target,{recursive:true});
for(const name of await readdir(source))if(name==='ort.wasm.min.mjs'||name.endsWith('.wasm')||name.startsWith('ort-wasm')&&name.endsWith('.mjs'))await copyFile(new URL(name,source),new URL(name,target));
console.log('Copied matching ONNX Runtime Web JS/WASM assets to',fileURLToPath(target));
