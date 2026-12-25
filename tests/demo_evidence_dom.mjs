import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';
class Element {
  constructor(tag){this.tagName=tag;this.children=[];this.attributes={};this.dataset={};this.style={setProperty(k,v){this[k]=v;}};this.classList={toggle(){},remove(){}};this._text='';}
  querySelectorAll(){return walk(this).filter(n=>n.dataset.pair);}
  replaceChildren(...nodes){this.children=nodes;this._text="";}
  append(...nodes){this.children.push(...nodes);}
  setAttribute(k,v){this.attributes[k]=String(v);}
  set textContent(v){this._text=String(v);this.children=[];}
  get textContent(){return this._text+this.children.map(n=>n.textContent).join('');}
  set innerHTML(v){throw new Error('Untrusted evidence must never be parsed as HTML');}
}
const context=vm.createContext({window:{},document:{createElement:t=>new Element(t),createElementNS:(_,t)=>new Element(t)}});
vm.runInContext(fs.readFileSync('src/fakeddit_v3/web/evidence-ui.js','utf8'),context);
const ui=context.window.EvidenceUI;
const title='🙂 Paris café <img onerror=bad>';
const utf16=title.indexOf('Paris');
assert.equal(JSON.stringify(ui.cpSpan(title,utf16,utf16+5)),JSON.stringify([2,7]));
const record={task:'2way',labels:['Real','Fake'],predicted_name:'Real',evidence_status:'insufficient',execution_mode:'synthetic_demo',method_version:'QA-ONLY',
  metadata:{title,image_size:[100,80],display_image:'data:image/png;base64,AAAA'},
  evidence:{target:0,score_units:'model_logit',evaluations:9,budget:49,evidence_reason_codes:['EXPLANATION_RULES_NOT_VALIDATED'],interventions:[
    {kind:'text',pair:'t',start:2,end:7,text:'Paris',before:3,after:2,delta:1,control:false},
    {kind:'text',pair:'unsafe',start:13,end:Array.from(title).length,text:Array.from(title).slice(13).join(''),before:3,after:3,delta:0,control:false},
    {kind:'image',pair:'i1',x1:0,y1:0,x2:50,y2:40,before:3,after:2.9,delta:.1,control:false},
    {kind:'image',pair:'i2',x1:50,y1:40,x2:100,y2:80,before:3,after:3.2,delta:-.2,control:false},
    {kind:'image',pair:'control',x1:1,y1:1,x2:51,y2:41,before:3,after:2.8,delta:.2,control:true}
  ]}};
const walk=node=>[node,...node.children.flatMap(walk)];
const view=ui.render(record),nodes=walk(view);
assert.ok(view.textContent.includes('bằng chứng chưa được xác nhận'));
assert.ok(view.textContent.includes('không phải dự đoán GPU thật'));
assert.equal(nodes.filter(n=>n.tagName==='g'&&n.attributes.role==='button').length,2);
assert.equal(nodes.filter(n=>n.className?.includes('evidence-word ')).length,2);
assert.equal(nodes.filter(n=>n.tagName==='img').length,1);
assert.equal(nodes.filter(n=>n.tagName==='img'&&n.attributes.onerror).length,0);
const region=nodes.find(n=>n.dataset.pair==='i2');region.onclick();
assert.ok(view.textContent.includes('tăng 0.2000'));
assert.ok(view.textContent.includes('Vùng 2 góp phần giảm'));
assert.ok(nodes.some(n=>n.tagName==='details'&&!n.attributes.open));
assert.equal(nodes.find(n=>n.tagName==='rect').attributes.fill,'#087f72');
assert.ok(view.textContent.includes('Chi tiết phép đo'));
assert.ok(!view.textContent.includes('Mô hình đổi dự đoán'));
assert.ok(nodes.some(n=>n.className==='evidence-unmeasured'));
nodes.find(n=>n.className?.includes('evidence-word ')).onclick();
assert.ok(view.textContent.includes('Sau khi bỏ cụm đã chọn'));
assert.ok(ui.csv(record).includes('control'));
const unsafe=structuredClone(record);unsafe.evidence.interventions[0].text='=2+3';
assert.ok(ui.csv(unsafe).includes("'=2+3"));
const missing=structuredClone(record);delete missing.metadata.display_image;
assert.equal(walk(ui.render(missing)).filter(n=>n.tagName==='svg').length,0);
const empty=ui.render({metadata:{title},evidence_status:'not_computed',evidence:{interventions:[]}});
assert.ok(empty.textContent.includes('Chưa có phép đo'));
// Small uploads use the same SVG viewBox as large images. Labels must stay in cells.
const small=structuredClone(record);
small.metadata.image_size=[32,24];
for(const grid of [1,4,8]){
small.evidence.interventions=Array.from({length:grid*grid},(_,i)=>({kind:'image',pair:`small-${i}`,x1:(i%grid)*32/grid,y1:Math.floor(i/grid)*24/grid,x2:(i%grid+1)*32/grid,y2:(Math.floor(i/grid)+1)*24/grid,before:3,after:2.9,delta:.1,control:false}));
for(const group of walk(ui.render(small)).filter(node=>node.tagName==='g'&&node.attributes.role==='button')){
  const rect=group.children.find(node=>node.tagName==='rect'),label=group.children.find(node=>node.tagName==='text');
  const a=rect.attributes,t=label.attributes,font=Number(t['font-size']),stroke=Number(t['stroke-width']);
  assert.ok(Number(t.y)-font*1.2-stroke/2>=Number(a.y),'Label ascenders must not escape above the image/region');
  assert.ok(Number(t.y)+font*.3+stroke/2<=Number(a.y)+Number(a.height),'Label descenders must stay in the region');
  assert.ok(Number(t.x)+font*1.4+stroke/2<=Number(a.x)+Number(a.width),'Two-digit labels must fit the cell');
}
}
console.log('PASS: Unicode offsets, multiple measured regions/words, signed deltas, control exclusion, unvalidated/QA labels, safe DOM and CSV, missing-image fallback');

// Home and results share the renderer; switching methods must use that record.
const homeNodes=Object.fromEntries(['home-regions','home-evidence','home-photo'].map(id=>[id,new Element('div')]));
context.document.getElementById=id=>homeNodes[id];
context.el=(tag,value,cls)=>{const node=new Element(tag);if(value!==undefined)node.textContent=value;if(cls)node.className=cls;return node;};
context.$=id=>homeNodes[id];
const app=fs.readFileSync('src/fakeddit_v3/web/app.js','utf8');
vm.runInContext(app.slice(app.indexOf('function renderHomeEvidence('),app.indexOf('\nfunction renderHome()',app.indexOf('function renderHomeEvidence('))),context);
const second=structuredClone(record);second.labels=['Second','Other'];
context.renderHomeEvidence({rows:[{status:'complete',name:'Zero-shot',method:'zero',record},{status:'complete',name:'Few-shot',method:'few',record:second}]},'result');
const methodSelect=walk(homeNodes['home-evidence']).find(n=>n.tagName==='select');
assert.equal(methodSelect.children.length,2);
methodSelect.value='few';methodSelect.onchange();
assert.ok(homeNodes['home-evidence'].textContent.includes('“Second”'));
context.renderHomeEvidence(null,'idle');assert.equal(homeNodes['home-evidence'].hidden,true);
console.log('PASS: home method switching and idle visibility');

// All-class gradient maps use original Unicode spans and additive score tables.
const relevance={labels:['Real','Fake'],evidence:{method:'joint_integrated_gradients_v1',complete:true,target:1,
  title:'🙂 chữ',image_size:[14,14],display_image:'data:image/png;base64,AAAA',
  baseline:[1,2],logits:[6,7],image_total:[2,3],text_total:[3,2],unassigned_text:[0,0],residual:[0,0],steps:16,
  baseline_description:'Toy baseline',regions:[{x1:0,y1:0,x2:14,y2:14,values:[2,3]}],
  words:[{start:0,end:1,text:'🙂',values:[1,-1]},{start:2,end:5,text:'chữ',values:[2,3]}]}};
const relevanceView=ui.render(relevance),relevanceNodes=walk(relevanceView);
assert.match(relevanceView.textContent,/Tổng đóng góp theo từng nhãn/);
assert.match(relevanceView.textContent,/Sai số tích phân/);
const wordButtons=relevanceNodes.filter(n=>n.tag==='button'&&['🙂','chữ'].includes(n.textContent));
// The fake DOM uses tagName in some versions; locate clickable word by text.
const words=relevanceNodes.filter(n=>typeof n.onclick==='function'&&['🙂','chữ'].includes(n.textContent));
assert.equal(words.length,2);words[0].onclick();words[1].onclick();
assert.match(relevanceView.textContent,/🙂 … chữ/);
assert.match(relevanceView.textContent,/\+3\.0000/);
const selectNode=relevanceNodes.find(n=>n.attributes['aria-label']==='Chọn nhãn để xem đóng góp');
selectNode.value='0';selectNode.onchange();assert.match(relevanceView.textContent,/Nâng điểm Real/);
const unsupported=ui.render({evidence:{method:'joint_integrated_gradients_v1',evidence_reason_codes:['ATTRIBUTION_SCORER_UNSUPPORTED']}});
assert.match(unsupported.textContent,/chưa hỗ trợ/);
assert.doesNotMatch(unsupported.textContent,/Che vùng/);
console.log('PASS: all-class relevance, automatic Unicode words, group sums, label switching and explicit unsupported state');

const unstable=structuredClone(relevance);
unstable.evidence.residual=[0,6.9949];
const hiddenView=ui.render(unstable);
assert.match(hiddenView.textContent,/Tạm ẩn bản đồ/);
assert.equal(walk(hiddenView).some(n=>n.tagName==='svg'),false);
const chosen=walk(hiddenView).find(n=>n.attributes['aria-label']==='Chọn nhãn để xem đóng góp');
chosen.value='0';chosen.onchange();
assert.ok(walk(hiddenView).some(n=>n.tagName==='svg'));
const contextual=structuredClone(relevance);
contextual.raw_scores=[.23,.77];
contextual.evidence.context_stages={status:'adapted',prior:[.4,.6],posterior:[.5,.5],reference:[.2,.8],weight:.1,count:74};
const contextView=ui.render(contextual);
assert.match(contextView.textContent,/77.00%/);
assert.match(contextView.textContent,/vector neo/);
const few=structuredClone(unstable);
few.raw_logits=[6,7];few.evidence.feature_scores={image:[2,2],title:[3,3],relation:[1,1],bias:[0,1]};
assert.match(ui.render(few).textContent,/Quan hệ ảnh–chữ/);
console.log('PASS: failed residual guard, contextual stages and affine feature breakdown');

assert.match(hiddenView.textContent,/Nâng điểm Real/);
const fallback=structuredClone(few);
fallback.evidence.residual=[0,4.18065];
fallback.evidence.baseline=[1,2.224];
fallback.evidence.sensitivity={method:'input_gradient_l2',
  regions:[{x1:0,y1:0,x2:14,y2:14,values:[0,2]}],
  words:fallback.evidence.words.map(w=>({...w,values:[0,1]}))};
for(const completed of [true,false]){
  fallback.evidence.complete=completed;
  const localView=ui.render(fallback);
  assert.equal(walk(localView).some(n=>n.tagName==="svg"),false);
  assert.match(localView.textContent,/Hệ số chặn/);
  assert.doesNotMatch(localView.textContent,/Nâng điểm Fake/);
  if(completed)assert.match(localView.textContent,/4.18065.*0.23980/);
}
console.log('PASS: no misleading sensitivity overlay when integration fails');

const timedRefinement=structuredClone(unstable);
timedRefinement.evidence.integration_diagnostic={stop_reason:'time_budget',attempts:[{steps:16,steps_completed:16},{steps:32,steps_completed:9}]};
assert.match(ui.render(timedRefinement).textContent,/Hết thời gian tính/);
assert.match(ui.render(timedRefinement).textContent,/16\/16 bước → 9\/32 bước/);
console.log('PASS: refinement timeout is distinct from retained integration steps');

const occluded=structuredClone(record);
occluded.evidence={method:'occlusion_deletion_v1',target:0,complete:true,evaluations:5,planned_evaluations:5,interventions:record.evidence.interventions.filter(r=>!r.control).map(r=>({...r,logits_before:[3,2],logits_after:[r.after,5-r.after]}))};
const influence=ui.render(occluded);
assert.doesNotMatch(influence.textContent,/Integrated Gradients|Sai số tích phân|Thông tin kỹ thuật|Tổng đóng góp/);
assert.equal(walk(influence).filter(n=>n.tagName==='rect').length,2);
assert.equal(walk(influence).filter(n=>n.className?.includes('evidence-word ')).length,2);
walk(influence).find(n=>n.tagName==='rect').onclick();
assert.match(influence.textContent,/điểm Real giảm/);
const chooseLabel=walk(influence).find(n=>n.tagName==='select');chooseLabel.value='1';chooseLabel.onchange();
walk(influence).find(n=>n.tagName==='rect').onclick();
assert.match(influence.textContent,/điểm Fake tăng/);
assert.equal(walk(influence).filter(n=>n.tagName==='img'&&n.attributes.onerror).length,0);
occluded.evidence.complete=false;occluded.evidence.planned_evaluations=40;
assert.match(ui.render(occluded).textContent,/4\/39 phần/);
assert.doesNotMatch(fs.readFileSync('web-app/src/fakeddit_v3/web/index.html','utf8'),/Quy ước đọc kết quả/);
console.log('PASS: concise occlusion UI, both-label signed effects, truthful partial progress, removed interpretation section');
