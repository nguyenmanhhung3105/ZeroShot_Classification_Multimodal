/** Export the exact same architecture renderer as the website, without model/data access. */
import fs from 'node:fs';
import vm from 'node:vm';
const context=vm.createContext({window:{}});
for(const file of ['architecture-data.js','architecture-diagrams.js'])vm.runInContext(fs.readFileSync('src/fakeddit_v3/web/'+file,'utf8'),context);
const out='docs/architecture';fs.mkdirSync(out,{recursive:true});
const diagrams=[];
for(const [key,spec] of Object.entries(context.window.ProjectArchitecture)){
 const value=context.window.ProjectArchitectureRenderer.svg(key,null,true);
 fs.writeFileSync(`${out}/architecture-${key}.svg`,value+'\n');
 diagrams.push(`<section class="page">${value}</section>`);
}
const style=`body{margin:0;background:#edf1f5}.page{background:white;max-width:1600px;margin:24px auto;box-shadow:0 2px 18px #152b4018}.page>svg{display:block;width:100%;height:auto}@page{size:A3 landscape;margin:8mm}@media print{body{background:white}.page{margin:0;box-shadow:none;break-after:page;max-width:none}.page:last-child{break-after:auto}.page>svg{width:100%;height:auto;max-height:275mm}}`;
const html=(title,body)=>`<!doctype html><html lang="vi"><head><meta charset="utf-8"><title>${title}</title><style>${style}</style></head><body>${body}</body></html>\n`;
fs.writeFileSync(`${out}/architectures.html`,html('Kiến trúc mô hình Fakeddit',diagrams.join('')));
for(const [key,spec] of Object.entries(context.window.ProjectArchitecture))fs.writeFileSync(`${out}/architecture-${key}.html`,html(spec.title,`<section class="page">${context.window.ProjectArchitectureRenderer.svg(key,null,true)}</section>`));
console.log('Exported model-specific SVG and HTML: 4 individual diagrams and a combined report');
