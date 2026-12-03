/** Slow sample assets must not swallow uploads or block the custom-image form. */
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';
class Element {
  constructor(tag='div'){this.tagName=tag;this.children=[];this.dataset={};this.style={};this.attributes={};this.value='';this.files=[];this.classList={add(){},remove(){},toggle(){}};}
  append(...children){this.children.push(...children);}
  replaceChildren(...children){this.children=[...children];}
  setAttribute(k,v){this.attributes[k]=String(v);}
  removeAttribute(k){delete this.attributes[k];}
  addEventListener(event,handler){this['on'+event]=handler;}
  querySelector(){return null;}
  querySelectorAll(selector){const all=this.children.flatMap(child=>[child,...child.querySelectorAll('*')]);return selector===':checked'?all.filter(child=>child.checked):all;}
  closest(){return new Element();}
  focus(){}
}
const registry=new Map([...fs.readFileSync('src/fakeddit_v3/web/index.html','utf8').matchAll(/\bid="([^"]+)"/g)].map(([,id])=>[id,new Element()]));
registry.get('task').value='2way';registry.get('task').options=['2way','6way'].map(value=>({value}));registry.get('pipeline').value='single';
let releaseCatalog,releaseGallery;
const catalog=new Promise(resolve=>{releaseCatalog=resolve;}),gallery=new Promise(resolve=>{releaseGallery=resolve;});
const calls=[];
const job={id:'job-test',task:'2way',title:'A custom title',status:'queued',rows:[],expected:1,message:'Waiting',created:1};
const context=vm.createContext({window:{addEventListener(){},scrollTo(){}},location:{hash:'#view-setup'},
  document:{getElementById:id=>registry.get(id),querySelectorAll:()=>[],createElement:tag=>new Element(tag),createTextNode:text=>{const n=new Element();n.textContent=text;return n;}},
  AbortSignal,URL:{createObjectURL:()=> 'blob:test-image',revokeObjectURL(){}},
  FileReader:class{readAsDataURL(){this.result='data:image/png;base64,TEST-IMAGE';this.onload();}},
  setInterval(){return 1;},
  fetch:async(path,options)=>{
    calls.push({path,options});
    const value=path==='/api/catalog'?await catalog:path==='/demo-cases.json'?await gallery:path==='/api/health'?{online:false}:path==='/api/jobs'&&!options?.method?[]:job;
    return {ok:true,json:async()=>value};
  }});
vm.runInContext(fs.readFileSync('src/fakeddit_v3/web/app.js','utf8'),context);
assert.equal(typeof registry.get('image').onchange,'function','Upload must be bound before the catalog/sample fetch settles');
registry.get('image').files=[{name:'early-upload.png',type:'image/png',size:32}];
registry.get('image').onchange({target:registry.get('image')});
releaseCatalog({tasks:['2way','6way'],backbones:{metaclip2:'MetaCLIP2'},methods:[{id:'clip_image_title',name:'Zero-shot',modality:'image_title'}]});
for(let i=0;i<60;i++)await Promise.resolve();
assert.equal(registry.get('classify-form').dataset.ready,'true','The form must become ready while gallery download is pending');
assert.equal(registry.get('file-name').textContent,'early-upload.png');
registry.get('title').value='A custom title';
await registry.get('classify-form').onsubmit({preventDefault(){}});
const post=calls.find(call=>call.path==='/api/jobs'&&call.options.method==='POST');
assert.ok(post,'The early upload must be included in a real submit, not lost');
assert.equal(JSON.parse(post.options.body).image,'TEST-IMAGE');
assert.equal(JSON.parse(post.options.body).title,'A custom title');
releaseGallery({samples:[],binary_samples:[]});
for(let i=0;i<30;i++)await Promise.resolve();
assert.ok(!registry.get('app-error').textContent,'Late sample assets must not break the working form');
console.log('PASS: upload during catalog loading, ready form before gallery response, preserved image/title and successful job submission');
