/** Catalog coverage and synthetic arithmetic; no model or dataset access. */
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';
const registry=new Map();
let hostWidth=1000;
class Element {
  constructor(tag='div'){this.tagName=tag;this.children=[];this.attributes={};this.style={setProperty(k,v){this[k]=v;}};this.dataset={};this._text='';}
  set textContent(v){this._text=String(v);this.children=[];}
  get textContent(){return this._text+this.children.map(e=>e.textContent).join('');}
  setAttribute(k,v){this.attributes[k]=String(v);}
  getAttribute(k){return this.attributes[k]??null;}
  append(...nodes){this.children.push(...nodes);}
  replaceChildren(...nodes){this.children=nodes;this._text='';}
  getBoundingClientRect(){return {width:hostWidth};}
  click(){if(!this.disabled)this.onclick?.();}
  get firstElementChild(){return this.children[0];}
  set innerHTML(value){const child=new Element('svg');child._text=value;for(const [,key,v] of value.slice(0,value.indexOf('>')).matchAll(/([\w-]+)="([^"]*)"/g))child.setAttribute(key,v);this.children=[child];}
  focus(){}
}
for(const id of ['view-simulations','sim-tabs','sim-families','sim-case','sim-stage','sim-method-title','sim-input-preview','sim-calculation','sim-visual','sim-explanation','sim-output','sim-prev','sim-next','sim-restart','sim-method-note','sim-play','sim-timeline','sim-source','sim-present','sim-speed'])registry.set(id,new Element());
let timer=null;
const context=vm.createContext({window:{},document:{getElementById:id=>registry.get(id),createElement:tag=>new Element(tag),createElementNS:(_,tag)=>new Element(tag)},ResizeObserver:class{observe(){}},setInterval:fn=>{timer=fn;return 1;},clearInterval:()=>{timer=null;}});
for(const file of ['simulations-recipes.js','simulations-stage.js','simulations.js'])vm.runInContext(fs.readFileSync('src/fakeddit_v3/web/'+file,'utf8'),context,{filename:file});
const sim=context.window.MethodSimulations,recipes=context.window.SimulationRecipes;
sim.init();
assert.equal(Object.keys(sim.methods).length,4);
assert.equal(registry.get('sim-families').children.length,4);
assert.equal(registry.get('sim-families').children[0].dataset.family,'system');
assert.ok(registry.get('sim-method-title').textContent.includes('Tổng quan mô hình dự án'));
assert.equal(sim.argmax([.4,.08,.1,.04,.3,.08]),0);
assert.ok(Math.abs(recipes.softmax([41.2,40.8]).reduce((a,b)=>a+b)-1)<1e-12);
function end(){for(let i=0;i<10&&!registry.get('sim-next').disabled;i++)registry.get('sim-next').click();}
for(const [key,method] of Object.entries(sim.methods)){
  sim.selectMethod(key);
  registry.get('sim-restart').click();
  assert.match(registry.get('sim-method-title').textContent,new RegExp(method.name.replace(/[.*+?^${}()|[\]\\]/g,'\\$&')));
  assert.equal(registry.get('sim-input-preview').children[0].src,'/simulations-sample.jpg');
  assert.ok(registry.get('sim-input-preview').textContent.includes('Ảnh + tiêu đề'));
  let geometry;
  for(let i=0;i<method.steps.length;i++){
    const pipeline=registry.get('sim-visual').firstElementChild;
    const nodes=pipeline.children.filter(node=>node.getAttribute('data-pipeline-node'));
    assert.ok(new Set(nodes.map(node=>node.getAttribute('data-shape'))).size>=6);
    assert.ok(nodes.every(node=>node.children.some(child=>child.getAttribute('data-icon'))));
    assert.ok(nodes.length>=10,'The full detailed pipeline must remain visible');
    const bounds=JSON.stringify(nodes.map(node=>[node.getAttribute('data-pipeline-node'),node.getAttribute('data-bounds')]));
    if(geometry)assert.equal(bounds,geometry,'Stepping must preserve the pipeline layout');else geometry=bounds;
    assert.ok(registry.get('sim-calculation').textContent.length>50);
    assert.ok(!/NaN|Infinity|undefined/.test(registry.get('sim-visual').textContent+registry.get('sim-calculation').textContent));
    registry.get('sim-next').click();
  }
  assert.equal(registry.get('sim-next').disabled,true);
  if(key!=='system')assert.ok(registry.get('sim-output').children.some(x=>x.className==='sim-output-label'));
}
sim.selectMethod('contextual');
registry.get('sim-restart').click();registry.get('sim-play').click();assert.equal(typeof timer,'function');timer();assert.equal(registry.get('sim-timeline').children[1].attributes['aria-pressed'],'true');
sim.selectMethod('zero');assert.equal(timer,null);
registry.get('sim-restart').click();
const detail=[];
for(let step=0;step<sim.methods.zero.steps.length;step++){
  detail.push(registry.get('sim-visual').textContent+registry.get('sim-calculation').textContent);
  registry.get('sim-next').click();
}
assert.equal(new Set(detail).size,sim.methods.zero.steps.length);
assert.ok(detail[2].includes('unit(mean(unit(TextEncoder(prompt_c))))'));
assert.ok(detail[3].includes('sI,c = v · aI,c; sT,c = t · aT,c'));
assert.ok(detail[4].includes('0,75 × cosine_ảnh + 0,25 × cosine_tiêu_đề'));
const html=fs.readFileSync('src/fakeddit_v3/web/index.html','utf8');
assert.ok(html.includes('src="/simulations-stage.js"'));
assert.ok(!/architecture-|arch-overview|arch-focus|arch-zoom/.test(html));
for(const width of [280,338,779,780,800,960,1200]){
  hostWidth=width;
  for(const key of Object.keys(sim.methods)){
    sim.selectMethod(key);
    const svg=registry.get('sim-visual').firstElementChild;
    const [,,w,h]=svg.getAttribute('viewBox').split(' ').map(Number);
    const nodes=svg.children.filter(node=>node.getAttribute('data-pipeline-node'));
    const regions=svg.children.filter(node=>node.getAttribute('data-module'));
    assert.ok(regions.length>=3);
    for(const [i,region] of regions.entries()){
      const [x,y,nw,nh]=region.getAttribute('data-bounds').split(',').map(Number);
      for(const other of regions.slice(i+1)){
        const [xx,yy,ww,hh]=other.getAttribute('data-bounds').split(',').map(Number);
        assert.ok(x+nw+12<=xx || xx+ww+12<=x || y+nh+12<=yy || yy+hh+12<=y,`Regions overlap: ${key}/${width}/${region.getAttribute('data-module')}/${other.getAttribute('data-module')}`);
      }
      for(const node of nodes.filter(node=>node.getAttribute('data-region')===region.getAttribute('data-module'))){
        const [xx,yy,ww,hh]=node.getAttribute('data-bounds').split(',').map(Number);
        assert.ok(xx>=x+8 && xx+ww<=x+nw-8 && yy>=y+42 && yy+hh<=y+nh-12);
      }
    }
    for(const [i,node] of nodes.entries()){
      const [x,y,nw,nh]=node.getAttribute('data-bounds').split(',').map(Number);
      assert.ok(x>=16 && y>=16 && x+nw<=w-16 && y+nh<=h-16);
      for(const other of nodes.slice(i+1)){
        const [xx,yy,ww,hh]=other.getAttribute('data-bounds').split(',').map(Number);
        assert.ok(x+nw+16<=xx || xx+ww+16<=x || y+nh+16<=yy || yy+hh+16<=y);
      }
    }
  }
}
for(const file of ['index.html','app.js','simulations.js','simulations-recipes.js','simulations-stage.js']) {
 const source=fs.readFileSync('src/fakeddit_v3/web/'+file,'utf8');
 assert.ok(!/DCLIP|WaffleCLIP|CALIP|R87|Majority|Dirichlet|\bv3\b/i.test(source),file);
}
assert.deepEqual(Object.keys(sim.methods),['system','zero','contextual','few']);
assert.equal(sim.methods.zero.source,'zero_demo.py · FrozenPromptHead');
assert.ok(sim.methods.contextual.source.includes('zero_context.py'));
assert.ok(sim.methods.few.source.includes('block_heads.py'));
console.log('PASS: project overview first, grouped regions, varied shapes/icons, stable pipeline geometry, source-backed formulas, fixture scores and autoplay cancellation. DOM logic only.');
