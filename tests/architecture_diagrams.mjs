import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';
const ctx=vm.createContext({window:{}});
for(const file of ['architecture-data.js','architecture-diagrams.js'])vm.runInContext(fs.readFileSync('src/fakeddit_v3/web/'+file,'utf8'),ctx);
const specs=ctx.window.ProjectArchitecture;
assert.deepEqual(Object.keys(specs),['zero','contextual','few','system']);
for(const [key,spec] of Object.entries(specs)){
 assert.ok(spec.modules.length>=4);assert.equal(spec.cards.length,0);
 for(const module of spec.modules){
  const [x,y,w,h]=module.box;
  for(const node of module.nodes){
   assert.ok(node[1]>=x+24);assert.ok(node[1]+node[3]<=x+w-24);
   assert.ok(node[2]>=y+64);assert.ok(node[2]+node[4]<=y+h-24);
  }
 }
 for(let a=0;a<spec.modules.length;a++)for(let b=a+1;b<spec.modules.length;b++){
  const [x,y,w,h]=spec.modules[a].box,[xx,yy,ww,hh]=spec.modules[b].box;
  assert.ok(x+w+24<=xx || xx+ww+24<=x || y+h+24<=yy || yy+hh+24<=y,'Module separation must be at least 24 units');
 }
 const ids=spec.modules.flatMap(m=>m.nodes.map(n=>n[0]));assert.equal(new Set(ids).size,ids.length);
 for(const [from,to,stage] of spec.edges){assert.ok(ids.includes(from));assert.ok(ids.includes(to));assert.ok(stage>=0 && stage<spec.steps.length);}
 for(let step=0;step<spec.steps.length;step++){
  const svg=ctx.window.ProjectArchitectureRenderer.svg(key,step);
  assert.ok(svg.startsWith('<svg'));assert.ok(!/NaN|undefined|Infinity/.test(svg));
  assert.equal((svg.match(/data-module=/g)||[]).length,spec.modules.length);
  assert.equal((svg.match(/data-card=/g)||[]).length,0);
  assert.ok(svg.includes(`BƯỚC ${step+1} / ${spec.steps.length}`));
  const web=ctx.window.ProjectArchitectureRenderer.svg(key,step,false,'overview');
  const focus=ctx.window.ProjectArchitectureRenderer.svg(key,step,false,'focus');
  assert.ok(!/PHẠM VI VÀ TRẠNG THÁI|KIẾN TRÚC MÔ HÌNH CHI TIẾT/.test(web));
  assert.ok(focus.includes('data-current="true"'));
  assert.equal((focus.match(/data-node=/g)||[]).length,ids.length);
  const bounds=s=>s.match(/viewBox="([^"]+)"/)[1].split(' ').map(Number);
  assert.ok(bounds(focus)[2]*bounds(focus)[3]<=bounds(web)[2]*bounds(web)[3]);
 }
 const still=ctx.window.ProjectArchitectureRenderer.svg(key,null,true);
 assert.ok(!still.includes('animateMotion'));
 assert.ok(!/ESG|Neo4j|DCLIP|WaffleCLIP|CALIP|R87/.test(still));
 assert.equal(still.trim(),fs.readFileSync(`docs/architecture/architecture-${key}.svg`,'utf8').trim());
}
assert.ok(!/Kaggle|gateway|HTTPS/.test(ctx.window.ProjectArchitectureRenderer.svg('system',null,true)));
assert.equal(new Set(Object.values(specs).map(s=>s.layout)).size,4);
assert.ok(new Set(Object.values(specs).flatMap(s=>Object.values(s.nodeStyles))).size>=9);
const layouts=Object.values(specs).map(s=>JSON.stringify(s.modules.map(m=>m.box)));
assert.equal(new Set(layouts).size,4);
assert.ok(specs.contextual.scope.includes('chưa nạp'));
assert.ok(specs.few.scope.includes('chỉ hỗ trợ 6-way'));
console.log('PASS: 4 distinct model-specific layouts, varied shapes, 24 animation steps, source scope, padding and static exports');
