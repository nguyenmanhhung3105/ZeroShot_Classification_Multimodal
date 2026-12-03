/* Authored model-specific layouts; shape expresses the role of each component. */
(() => {
  'use strict';
  const palette={gold:['#fff8e9','#c8a14c'],blue:['#edf4ff','#7195bd'],purple:['#f2eff9','#9c86b4'],mint:['#edf7f2','#6e9c89'],rose:['#fff1ed','#c28d81']};
  const esc=value=>String(value).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&apos;'}[c]));
  function wrap(value,length){let line='';const lines=[];for(const word of value.split(' ')){if((line+' '+word).trim().length>length&&line){lines.push(line);line=word;}else line+=(line?' ':'')+word;}if(line)lines.push(line);return lines;}
  function roundedRoute(points){
    const clean=points.filter((p,i)=>!i||p[0]!==points[i-1][0]||p[1]!==points[i-1][1]);let d=`M${clean[0].join(' ')}`;
    for(let i=1;i<clean.length-1;i++){const a=clean[i-1],b=clean[i],c=clean[i+1],la=Math.hypot(b[0]-a[0],b[1]-a[1]),lb=Math.hypot(c[0]-b[0],c[1]-b[1]),r=Math.min(12,la/2,lb/2);d+=` L${b[0]-(b[0]-a[0])/la*r} ${b[1]-(b[1]-a[1])/la*r} Q${b.join(' ')} ${b[0]+(c[0]-b[0])/lb*r} ${b[1]+(c[1]-b[1])/lb*r}`;}
    return d+` L${clean.at(-1).join(' ')}`;
  }
  function currentModules(spec,step){
    const targets=new Set(spec.edges.filter(edge=>edge[2]===step).map(edge=>edge[1]));
    let modules=spec.modules.filter(module=>module.nodes.some(node=>targets.has(node[0])));
    if(!modules.length){const stage=Math.max(...spec.modules.filter(module=>module.stage<=step).map(module=>module.stage));modules=spec.modules.filter(module=>module.stage===stage);}
    return modules;
  }
  function viewport(spec,step,view){
    const modules=view==='focus'?currentModules(spec,step):spec.modules;
    const left=Math.min(...modules.map(m=>m.box[0]))-24,top=Math.min(...modules.map(m=>m.box[1]))-24;
    const right=Math.max(...modules.map(m=>m.box[0]+m.box[2]))+24,bottom=Math.max(...modules.map(m=>m.box[1]+m.box[3]))+24;
    return [left,top,right-left,bottom-top];
  }
  function svg(key,step=null,standalone=false,webView=null){
    const spec=window.ProjectArchitecture[key];if(!spec)throw new Error('Unknown model architecture');
    const current=webView?currentModules(spec,step):[];
    let out='';const add=x=>{out+=x;};
    const text=(x,y,value,size=16,color='#253a50',weight=400)=>add(`<text x="${x}" y="${y}" fill="${color}" font-size="${size}" font-weight="${weight}">${esc(value)}</text>`);
    if(!webView){add('<rect width="1600" height="1050" fill="white"/>');
    text(36,45,spec.title,32,'#182d43',700);text(36,78,spec.subtitle,16,'#627588');
    text(36,108,step===null?'KIẾN TRÚC MÔ HÌNH CHI TIẾT':`BƯỚC ${step+1} / ${spec.steps.length} · ${spec.steps[step]}`,12,'#315d88',650);
    }
    const locations={};
    for(const module of spec.modules){
      const [x,y,w,h]=module.box,[fill,stroke]=palette[module.color];
      const isCurrent=current.includes(module),on=step===null||step>=module.stage||isCurrent;
      let shape;
      if(key==='contextual'&&module.id==='context')shape=`<path d="M${x+65} ${y} H${x+w-65} Q${x+w} ${y} ${x+w} ${y+85} V${y+h-85} Q${x+w} ${y+h} ${x+w-65} ${y+h} H${x+65} Q${x} ${y+h} ${x} ${y+h-85} V${y+85} Q${x} ${y} ${x+65} ${y}Z"`;
      else shape=`<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${key==='zero'&&module.id==='decision'?48:key==='system'&&module.id==='representation'?65:key==='few'&&module.id==='fold'?35:18}"`;
      add(`<g data-module="${module.id}"${webView?` data-current="${isCurrent}"`:''} class="arch-module">${shape} fill="${fill}" stroke="${isCurrent?'#3564df':stroke}" stroke-width="${isCurrent?3:on?1.6:1}" stroke-dasharray="${isCurrent||key==='few'&&module.id==='inference'?'0':'6 5'}"/>`);
      const lines=wrap(module.title,Math.floor((w-44)/8));lines.forEach((line,i)=>text(x+22,y+32+i*19,line,13,'#51687d',700));
      add('</g>');for(const node of module.nodes)locations[node[0]]={node,module};
    }
    // Diagram-specific routes make convergence, parallel branches and fit/predict boundaries explicit.
    const routes={
      zero:{'v:cos':[[870,285],[945,285],[945,355],[1020,355]],'t:cost':[[870,545],[945,545],[945,435],[1402,435],[1402,405]],'anchors:cos':[[825,808],[925,808],[925,425],[1137,425],[1137,405]],'anchors:cost':[[825,808],[945,808],[945,445],[1435,445],[1435,405]],'cos:fusion':[[1137,405],[1137,450],[1220,450],[1220,465]],'cost:fusion':[[1402,405],[1402,450],[1335,450],[1335,465]]},
      contextual:{'anchor:stata':[[405,787],[470,787],[470,752],[815,752],[815,725]],'stata:mix':[[1025,662],[1150,662],[1150,615],[1225,615]]},
      few:{'support:cov':[[320,327],[380,327],[380,250],[932,250],[932,285]],'priorhead:combine':[[602,465],[602,500],[1145,500],[1145,395],[1215,395]],'combine:affine':[[1372,470],[1372,635],[907,635],[907,740]]},system:{}
    };
    spec.edges.forEach(([from,to,at],i)=>{
      const a=locations[from].node,b=locations[to].node;let d;
      const special=routes[key][from+':'+to];
      if(special)d=roundedRoute(special);
      else if(Math.abs((a[1]+a[3]/2)-(b[1]+b[3]/2))<35){const x=a[1]+a[3]/2,y=a[2]+a[4],xx=b[1]+b[3]/2,yy=b[2];d=`M${x} ${y} C${x} ${(y+yy)/2},${xx} ${(y+yy)/2},${xx} ${yy}`;}
      else{const x=a[1]+a[3],y=a[2]+a[4]/2,xx=b[1],yy=b[2]+b[4]/2,m=(x+xx)/2;d=`M${x} ${y} C${m} ${y},${m} ${yy},${xx} ${yy}`;}
      const active=step!==null&&step===at,seen=step===null||step>=at;
      add(`<path id="${key}-wire-${i}" data-from="${from}" data-to="${to}" data-stage="${at}" d="${d}" fill="none" stroke="${seen?'#5a7d9b':'#d4dee7'}" stroke-width="${active?3:1.7}" marker-end="url(#${key}-arrow)" class="arch-wire${active?' is-flowing':''}"/>`);
      if(active&&!standalone)add(`<circle r="5" fill="#315f8c" class="arch-packet"><animateMotion path="${d}" dur="1.8s" repeatCount="indefinite"/></circle>`);
    });
    for(const {node,module} of Object.values(locations)){
      const [id,x,y,w,h,title,detail]=node,shape=spec.nodeStyles[id]||'model';const on=step===null||step>=module.stage||current.includes(module);
      add(`<g data-node="${id}" data-shape="${shape}" data-bounds="${[x,y,w,h]}" class="arch-node" opacity="${on?1:.5}">`);
      const border='fill="white" stroke="#8ba1b5" stroke-width="1.4"';
      if(shape==='database')add(`<path d="M${x} ${y+18} C${x} ${y-6},${x+w} ${y-6},${x+w} ${y+18} V${y+h-18} C${x+w} ${y+h+6},${x} ${y+h+6},${x} ${y+h-18}Z" ${border}/><ellipse cx="${x+w/2}" cy="${y+18}" rx="${w/2}" ry="18" ${border}/>`);
      else if(shape==='hexagon')add(`<path d="M${x+24} ${y}H${x+w-24}L${x+w} ${y+h/2}L${x+w-24} ${y+h}H${x+24}L${x} ${y+h/2}Z" ${border}/>`);
      else if(shape==='circle')add(`<ellipse cx="${x+w/2}" cy="${y+h/2}" rx="${w/2}" ry="${h/2}" ${border}/>`);
      else if(shape==='document')add(`<path d="M${x} ${y}H${x+w-24}L${x+w} ${y+24}V${y+h}H${x}Z" ${border}/><path d="M${x+w-24} ${y}V${y+24}H${x+w}" fill="none" stroke="#8ba1b5"/>`);
      else if(shape==='vector')add(`<path d="M${x+14} ${y}H${x+w}L${x+w-14} ${y+h}H${x}Z" ${border}/>`);
      else if(shape==='stack'){add(`<rect x="${x+9}" y="${y-9}" width="${w-9}" height="${h}" rx="6" fill="#ece7f5" stroke="#ad9ac1"/><rect x="${x+4}" y="${y-4}" width="${w-4}" height="${h}" rx="6" fill="#f6f2fc" stroke="#ad9ac1"/><rect x="${x}" y="${y}" width="${w}" height="${h}" rx="6" ${border}/>`);}
      else add(`<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${shape==='result'?24:shape==='encoder'?18:8}" ${border}/>`);
      let left=x+18,available=w-36,titleY=y+29,detailY;
      if(shape==='image'){
        add(`<rect x="${x+12}" y="${y+12}" width="46" height="33" rx="4" fill="#dbe9f0"/><circle cx="${x+47}" cy="${y+22}" r="5" fill="#d8ac64"/><path d="M${x+13} ${y+43}L${x+28} ${y+27}L${x+39} ${y+36}L${x+46} ${y+30}L${x+57} ${y+43}Z" fill="#83a29a"/>`);left=x+72;available=w-88;
      }
      if(shape==='hexagon'||shape==='vector'){left=x+28;available=w-56;}
      if(shape==='circle'){left=x+30;available=w-60;titleY=y+32;}
      if(shape==='database')titleY=y+48;
      if(shape==='scatter'){
        const cy=y+h-40;for(let j=0;j<22;j++){const xx=x+24+(j*37%(w-48)),yy=cy+(j*13%39)-18;add(`<circle cx="${xx}" cy="${yy}" r="${j===10?6:3.5}" fill="${j%3?'#699f95':'#c69a70'}" opacity=".78"/>`);}
      }
      const titleLines=wrap(title,Math.floor(available/8.4));titleLines.forEach((line,i)=>text(left,titleY+i*20,line,15,'#203b52',650));
      detailY=Math.max(y+54,titleY+titleLines.length*20+6);
      if(shape==='image'){left=x+18;available=w-36;detailY=Math.max(y+65,titleY+titleLines.length*20+8);}
      if(shape==='circle'){left=x+30;available=w-60;}
      wrap(detail,Math.floor(available/7)).forEach((line,i)=>text(left,detailY+i*17,line,12,'#60768a'));
      const extraLines=(spec.nodeExtras?.[id]||[]).flatMap(line=>wrap(line,Math.floor((w-36)/7)));
      extraLines.forEach((line,i)=>text(x+18,y+h-20-(extraLines.length-1-i)*18,line,12,'#466c88'));
      if(shape==='vector')for(let j=0;j<9;j++)add(`<rect x="${x+27+j*14}" y="${y+h-12-(j*7%13)}" width="8" height="${6+j*7%13}" rx="2" fill="#87a6bb" opacity=".7"/>`);
      if(shape==='encoder'){
        for(let j=0;j<3;j++)add(`<path d="M${x+w-23-j*5} ${y+h-40}V${y+h-17}H${x+w-40-j*5}" fill="none" stroke="#a2b8cb" stroke-width="2"/>`);
      }
      add('</g>');
    }
    for(const note of spec.annotations||[]){const [x,y,w,h]=note.box,[fill,stroke]=palette[note.color];
      if(h<50){add(`<path d="M${x} ${y+h/2}H${x+w}" stroke="${stroke}" stroke-width="1" stroke-dasharray="4 5"/><rect x="${x}" y="${y}" width="${Math.min(w,650)}" height="${h}" rx="6" fill="white"/>`);text(x+2,y+28,note.text,13,stroke,700);}
      else{add(`<path d="M${x} ${y+8}V${y+h-8}" stroke="${stroke}" stroke-width="4"/>`);wrap(note.text,Math.floor((w-32)/7.4)).forEach((line,i)=>text(x+17,y+29+i*21,line,13,'#697d8e'));}
    }
    if(!webView){add('<path d="M35 935H1565" stroke="#dde5ec"/>');text(35,963,'PHẠM VI VÀ TRẠNG THÁI',10,'#678096',700);
    wrap(spec.scope,185).forEach((line,i)=>text(35,986+i*18,line,12,'#607588'));
    text(35,1030,'Fakeddit · Sơ đồ cấu trúc mô hình · Tín hiệu chuyển động chỉ dùng giải thích các giai đoạn',11,'#8192a0');
    }
    return `<svg xmlns="http://www.w3.org/2000/svg" width="1600" height="1050" viewBox="${webView?viewport(spec,step,webView).join(' '):'0 0 1600 1050'}"${webView?` data-architecture="${key}"`:''} role="img" aria-label="${esc(spec.title)}" font-family="Arial, sans-serif"><defs><marker id="${key}-arrow" markerWidth="9" markerHeight="9" refX="8" refY="4" orient="auto"><path d="M0 0L8 4L0 8" fill="none" stroke="#6e8ca4" stroke-width="1.5"/></marker></defs>${out}</svg>`;
  }
  function draw({recipe,step,host,view='overview'}){
    const previous=host.firstElementChild,container=document.createElement('div');
    container.innerHTML=svg(recipe.architectureKey,step,false,view);
    const root=container.firstElementChild,from=previous?.getAttribute('viewBox'),to=root.getAttribute('viewBox');
    if(from&&from!==to&&previous.getAttribute('data-architecture')===recipe.architectureKey&&!window.matchMedia?.('(prefers-reduced-motion: reduce)').matches){
      const camera=document.createElementNS('http://www.w3.org/2000/svg','animate');
      for(const [key,value] of Object.entries({attributeName:'viewBox',from,to,dur:'.4s',calcMode:'spline',keyTimes:'0;1',keySplines:'.2 .7 .2 1'}))camera.setAttribute(key,value);
      root.append(camera);
    }
    return root;
  }
  window.ProjectArchitectureRenderer={svg,draw};window.MethodStage={draw};
})();
