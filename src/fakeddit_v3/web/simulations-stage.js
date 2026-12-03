/* Detailed model pipelines, using the original web's SVG cards and moving tokens. */
(() => {
  'use strict';
  const NS='http://www.w3.org/2000/svg';
  const C={ink:'#192e48',muted:'#63758c',line:'#dce5ee',blue:'#3564df',teal:'#137d72',orange:'#c06532',paper:'#fff',soft:'#f3f6fb'};
  const classes=['Real','Satire/Parody','False Connection','Imposter','Manipulated','Misleading'];
  // Positions: [column, y, column span, height]; compact layouts use row numbers.
  const item=(id,title,lines,stage,wide,compact,kind='card')=>({id,title,lines,stage,wide,compact,kind});
  const plans={
    blend:{columns:['Đầu vào','Encoder đóng băng','Biểu diễn / prototype','Điểm hai nhánh','Fusion và nhãn'],nodes:[
      item('image','Ảnh bài đăng',['RGB · EXIF'],0,[0,64],[0,0]),
      item('title','Tiêu đề gốc',['Giữ ngôn ngữ gốc'],0,[0,254],[1,0]),
      item('vision','Image encoder',['MetaCLIP2','Đóng băng'],1,[1,64],[0,1]),
      item('text','Text encoder',['MetaCLIP2','Đóng băng'],1,[1,254],[1,1]),
      item('v','Vector ảnh v',['unit(fI(I))'],1,[2,64],[0,2],'vector'),
      item('t','Vector chữ t',['unit(fT(title))'],1,[2,254],[1,2],'vector'),
      item('bank','Mô tả các lớp',['Prompt ảnh / chữ','Riêng từng task'],2,[0,494],[0,3,2]),
      item('prompt','Text encoder',['Mã hóa prompt','Đóng băng'],2,[1,494],[0,4,2]),
      item('anchors','Prototype lớp',['mean(prompt)','Chuẩn hóa L2','aI, aT theo task'],2,[2,494],[0,5,2]),
      item('cos-image','Cosine ảnh',['sI = v · aIᵀ'],3,[3,64],[0,6]),
      item('cos-title','Cosine chữ',['sT = t · aTᵀ'],3,[3,254],[1,6]),
      item('fusion','Fusion logit',['z = 0,75 sI','+ 0,25 sT'],4,[4,144],[0,7,2]),
      item('scores','Softmax',['p = softmax(z)'],4,[4,330,1,172],[0,8,2,172],'scores'),
      item('label','Nhãn trực tiếp',['argmax(p)','2 / 6 lớp theo task'],5,[4,546],[0,9,2],'result')
    ],edges:[
      ['image','vision',1],['title','text',1],['vision','v',1],['text','t',1],
      ['bank','prompt',2],['prompt','anchors',2],
      ['v','cos-image',3,{compact:'left'}],['t','cos-title',3,{compact:'right'}],
      ['anchors','cos-image',3],['anchors','cos-title',3],
      ['cos-image','fusion',4],['cos-title','fusion',4],['fusion','scores',4],['scores','label',5]
    ]},
    stata:{columns:['Query và ngữ cảnh','Encoder đóng băng','Embedding / nhóm','Prior và StatA','Fusion và nhãn'],nodes:[
      item('pairs','Cặp ảnh–tiêu đề',['Query cần phân loại','Ngữ cảnh không nhãn'],0,[0,64],[0,0,2]),
      item('encoders','Hai encoder',['MetaCLIP2','v và t chuẩn hóa L2'],1,[1,64],[0,1,2]),
      item('joint','Embedding q',['[√0,75 v; √0,25 t]'],1,[2,64],[0,2,2],'vector'),
      item('prior','Prior + anchors',['2-way: prompt','6-way: prior_head'],2,[3,64],[0,3]),
      item('group','Nhóm query',['grouping_seed','batch_size đã khóa'],3,[2,338],[1,3]),
      item('context','Ngữ cảnh không nhãn',[],3,[0,350,2,238],[0,4,2,238],'scatter'),
      item('stata','Posterior StatA',['q + anchors + prior','Thống kê của nhóm'],4,[3,338],[0,6,2]),
      item('fusion','Fusion tùy cấu hình',['(1−w) p_base','+ w p_context'],5,[4,164],[0,7,2]),
      item('scores','Điểm sau thích nghi',[],5,[4,354,1,172],[0,8,2,172],'scores'),
      item('label','Nhãn theo task',['argmax(score)','2-way / 6-way'],6,[4,566],[0,10,2],'result')
    ],edges:[
      ['pairs','encoders',1],['encoders','joint',1],['joint','prior',2],['joint','group',3],
      ['pairs','context',3,{compact:'left'}],['context','group',3,{compact:'right'}],
      ['prior','stata',4,{compact:'left'}],['group','stata',4,{compact:'right'}],
      ['stata','fusion',5],['prior','fusion',5,{compact:'left'}],['fusion','scores',5],['scores','label',6]
    ]},
    flat:{columns:['Support / query','Scaling / encoder','Hai estimator / feature','Fold / logit','Artifact / kết quả'],nodes:[
      item('support','Support train',['Có nhãn','Ngân sách đã khóa'],0,[0,64],[0,0,2]),
      item('scaling','Feature support',['v, t, quan hệ','Fit mean / scale'],1,[1,64],[0,1,2]),
      item('prompts','Prompt prior',['Mô tả lớp → W0'],2,[1,254],[0,2,2]),
      item('prior-head','Estimator prior',['W_prior = W0 + ΔW','Fit trên support'],2,[2,64],[0,3]),
      item('covariance','Shared covariance',['Trung bình lớp','Covariance shrinkage'],2,[2,254],[1,3]),
      item('fold','Phối hợp + fold',['W*, b*','Gộp scaling'],3,[3,164],[0,4,2]),
      item('artifact','Head đã chốt',['Hệ số và lớp','T đúng classifier'],3,[4,164],[0,5,2]),
      item('query','Bài đăng mới',['Ảnh + tiêu đề','Không có nhãn'],0,[0,494],[0,6,2]),
      item('encoders','Hai encoder',['MetaCLIP2 đóng băng','v và t'],1,[1,494],[0,7,2]),
      item('features','Feature h',['v; t; |v−t|','v⊙t; v·t'],1,[2,494],[0,8,2],'vector'),
      item('affine','Affine head',['z = W*h + b','Logit trực tiếp'],3,[3,494],[0,9,2]),
      item('scores','Hiệu chuẩn + nhãn',['softmax(z / T)'],4,[4,494,1,320],[0,10,2,320],'scores')
    ],edges:[
      ['support','scaling',1],['scaling','prior-head',2,{compact:'left'}],['scaling','covariance',2,{compact:'right'}],
      ['prompts','prior-head',2],['prior-head','fold',3],['covariance','fold',3],['fold','artifact',3],
      ['artifact','affine',3,{wide:'artifact',compact:'right'}],['query','encoders',1],['encoders','features',1],
      ['features','affine',3],['affine','scores',4]
    ]},
    system:{columns:['Hai nguồn đầu vào','Encoder đóng băng','Biểu diễn chung','Chọn phương pháp','Task và đầu ra'],nodes:[
      item('image','Ảnh bài đăng',['RGB · EXIF'],0,[0,94],[0,0]),
      item('title','Tiêu đề gốc',['Giữ ngôn ngữ gốc'],0,[0,294],[1,0]),
      item('vision','Image encoder',['MetaCLIP2','Đóng băng'],1,[1,94],[0,1]),
      item('text','Text encoder',['MetaCLIP2','Đóng băng'],1,[1,294],[1,1]),
      item('embedding','Embedding v, t',['Chuẩn hóa L2','Dùng chung backbone'],1,[2,194],[0,2,2],'vector'),
      item('zero','Zero-shot cố định',['Prototype → cosine','Fusion 0,75 / 0,25'],2,[3,64],[0,3]),
      item('contextual','Contextual',['Prior + nhóm query','Posterior StatA'],2,[3,264],[1,3]),
      item('few','Few-shot',['Support → fit head','Prior + covariance'],2,[3,464],[0,4,2]),
      item('task','Classifier theo task',['2-way / 6-way','Head độc lập'],3,[4,164],[0,5,2]),
      item('calibration','Score / hiệu chuẩn',['Đúng classifier','T nếu đã được fit'],4,[4,364],[0,6,2]),
      item('result','Nhãn và bằng chứng',['argmax theo task','Bằng chứng đo riêng'],5,[4,564],[0,7,2],'result')
    ],edges:[
      ['image','vision',1],['title','text',1],['vision','embedding',1],['text','embedding',1],
      ['embedding','zero',2],['embedding','contextual',2],['embedding','few',2],
      ['zero','task',3,{compact:'left'}],['contextual','task',3,{compact:'right'}],['few','task',3],
      ['task','calibration',4],['calibration','result',5]
    ]}
  };
  const regions={
    blend:[
      ['input','01 · Bài đăng',['image','title'],'blue'],['encoders','02 · Hai encoder',['vision','text'],'blue'],
      ['embedding','03 · Biểu diễn',['v','t'],'mint'],['prompts','Chuẩn bị ngữ nghĩa lớp',['bank','prompt','anchors'],'purple'],
      ['comparison','04 · Chấm hai nhánh',['cos-image','cos-title'],'gold'],['decision','05 · Fusion và nhãn',['fusion','scores','label'],'mint']
    ],
    stata:[
      ['encoding','01 · Mã hóa cặp ảnh–tiêu đề',['pairs','encoders','joint'],'blue'],['prior','02 · Prior theo task',['prior'],'purple'],
      ['context','03 · Ngữ cảnh không nhãn',['context','group'],'mint'],['adaptation','04 · Thích nghi StatA',['stata'],'gold'],
      ['decision','05 · Fusion và nhãn',['fusion','scores','label'],'mint']
    ],
    flat:[
      ['fit','01 · Học và chốt head trên support',['support','scaling','prompts','prior-head','covariance','fold','artifact'],'purple'],
      ['inference','02 · Suy luận bài đăng mới',['query','encoders','features','affine'],'blue'],
      ['output','03 · Điểm và nhãn',['scores'],'mint']
    ],
    system:[
      ['input','01 · Bài đăng gốc',['image','title'],'blue'],['encoders','02 · Hai encoder đóng băng',['vision','text'],'blue'],
      ['embedding','Biểu diễn chung',['embedding'],'mint'],['methods','03 · Ba phương pháp',['zero','contextual','few'],'purple'],
      ['output','04 · Task và kết quả',['task','calibration','result'],'gold']
    ]
  };

  function appearance(node){
    const id=node.id;
    if(id==='image')return {shape:'photo',icon:'image',height:174};
    if(id==='title')return {shape:'document',icon:'text',height:160};
    if(id==='pairs'||id==='query')return {shape:'article',icon:'article',height:198};
    if(['vision','text','encoders','prompt'].includes(id))return {shape:'encoder',icon:'chip',height:156};
    if(node.kind==='vector')return {shape:'vector',icon:'vector',height:140};
    if(['bank','prompts','support'].includes(id))return {shape:'stack',icon:'layers',height:148};
    if(['anchors','prior','artifact'].includes(id))return {shape:'database',icon:id==='artifact'?'save':'database',height:154};
    if(id.startsWith('cos-'))return {shape:'ellipse',icon:'cosine',height:132};
    if(id==='fusion'||id==='fold')return {shape:'hexagon',icon:'merge',height:154};
    if(id==='task')return {shape:'hexagon',icon:'split',height:154};
    if(id==='covariance')return {shape:'matrix',icon:'matrix',height:164};
    if(id==='stata')return {shape:'ellipse',icon:'distribution',height:154};
    if(node.kind==='scatter')return {shape:'scatter',icon:'group',height:238};
    if(node.kind==='scores')return {shape:'scores',icon:'chart',height:node.wide[3]};
    if(node.kind==='result')return {shape:'result',icon:'check',height:154};
    if(['zero','contextual','few','prior-head'].includes(id))return {shape:'model',icon:'network',height:156};
    return {shape:'process',icon:id==='calibration'?'sliders':id==='group'?'group':id==='scaling'?'scale':'network',height:144};
  }

  function draw({host,method,recipe,calculation,step,points,near,c}){
    const hostWidth=Math.max(280,Math.round(host.getBoundingClientRect().width||960)),compact=hostWidth<960;
    const W=compact?hostWidth:Math.max(1100,hostWidth);
    const pad=compact?24:40,gap=compact?32:48,columns=compact?2:5,cw=(W-2*pad-gap*(columns-1))/columns;
    const plan=plans[method];if(!plan)throw new Error('Unknown pipeline');
    const visualFor=spec=>({...appearance(spec),...(compact&&cw<130&&spec.id==='prior'?{height:190}:{})});
    const modules=regions[method].map(([id,title,members,tone])=>({id,title,members:[...members],tone}));
    if(compact&&method==='stata'){
      modules.find(module=>module.id==='context').members=['context'];
      modules.push({id:'group',title:'Nhóm query',members:['group'],tone:'mint'});
    }
    const owner=id=>modules.find(module=>module.members.includes(id)).id;
    const rowHeights=[];
    if(compact)for(const spec of plan.nodes){const row=spec.compact[1];rowHeights[row]=Math.max(rowHeights[row]||0,visualFor(spec).height);}
    const rowY=[];let cursor=64;
    const occupied=Object.keys(rowHeights).map(Number);
    occupied.forEach((row,i)=>{
      rowY[row]=cursor;
      const groupIds=r=>[...new Set(plan.nodes.filter(node=>node.compact[1]===r).map(node=>owner(node.id)))].sort().join(',');
      cursor+=rowHeights[row]+(groupIds(row)===groupIds(occupied[i+1])?32:76);
    });
    const nodes=plan.nodes.map(spec=>{
      const [column,y,span=1]=compact?spec.compact:spec.wide,visual=visualFor(spec);
      const slotWidth=cw*span+gap*(span-1),w=spec.kind==='scatter'?Math.min(320,slotWidth):slotWidth;
      const x=pad+column*(cw+gap)+(compact&&spec.kind==='scatter'?(slotWidth-w)/2:0);
      return {...spec,...visual,x,y:compact?rowY[y]:y,w,h:visual.height};
    });
    const byId=Object.fromEntries(nodes.map(node=>[node.id,node]));
    const H=Math.max(...nodes.map(node=>node.y+node.h))+24;
    const motion=!window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
    function n(tag,attrs={},value){const node=document.createElementNS(NS,tag);Object.entries(attrs).forEach(([k,v])=>node.setAttribute(k,v));if(value!==undefined)node.textContent=value;return node;}
    const root=n('svg',{xmlns:NS,viewBox:`0 0 ${W} ${H}`,class:'sim-stage-svg','data-pipeline':method,role:'img','aria-label':`${recipe.name}: pipeline đầy đủ, các nhánh xử lý và đầu ra; bước ${step+1}.`});
    function text(parent,x,y,value,size=12,color=C.ink,weight=400,anchor='start'){
      parent.append(n('text',{x,y,fill:color,'font-size':size,'font-weight':weight,'text-anchor':anchor},value));
    }
    function wrap(parent,x,y,value,width,size=12,color=C.muted,weight=400,lineHeight=17,anchor='start',maxLines=Infinity){
      const limit=Math.max(7,Math.floor(width/(size*.58))),lines=[];let line='';
      const words=value.split(' ').flatMap(word=>{const chunks=[];for(let i=0;i<word.length;i+=limit)chunks.push(word.slice(i,i+limit));return chunks;});
      for(const word of words){if(line&&(line+' '+word).length>limit){lines.push(line);line=word;}else line+=(line?' ':'')+word;}
      if(line)lines.push(line);
      if(lines.length>maxLines){lines.length=maxLines;lines[maxLines-1]=lines[maxLines-1].slice(0,Math.max(1,limit-1))+'…';}
      lines.forEach((line,i)=>text(parent,anchor==='middle'?x+width/2:x,y+i*lineHeight,line,size,color,weight,anchor));return lines.length*lineHeight;
    }
    function icon(parent,type,x,y,color){
      const g=n('g',{transform:`translate(${x} ${y})`,'data-icon':type,class:'sim-node-icon',stroke:color,'aria-hidden':'true'});
      const path=d=>g.append(n('path',{d}));
      const circle=(cx,cy,r)=>g.append(n('circle',{cx,cy,r}));
      if(type==='image'){path('M2 4H22V21H2ZM3 17L8 11L13 16L17 12L22 18');circle(17,8,2);}
      else if(type==='text'){path('M5 2H16L21 7V23H5ZM16 2V8H21M9 11H17M9 15H17M9 19H14');}
      else if(type==='article'){path('M3 3H22V23H3ZM7 7H12V12H7ZM15 7H19M15 11H19M7 16H19M7 20H16');}
      else if(type==='chip'){
        path('M6 6H19V19H6ZM10 10H15V15H10');
        for(const v of [9,13,17])path(`M${v} 2V6M${v} 19V23M2 ${v}H6M19 ${v}H23`);
      }else if(type==='vector'){for(let i=0;i<6;i++)g.append(n('rect',{x:2+i*4,y:20-[9,15,6,18,12,16][i],width:2.5,height:[9,15,6,18,12,16][i],rx:1,fill:color,stroke:'none'}));}
      else if(type==='layers'){path('M2 8L12 3L23 8L12 13ZM2 13L12 18L23 13M2 18L12 23L23 18');}
      else if(type==='database'){g.append(n('ellipse',{cx:12,cy:5,rx:9,ry:3}));path('M3 5V20C3 24 21 24 21 20V5M3 12C3 16 21 16 21 12');}
      else if(type==='save'){path('M4 3H18L22 7V23H4ZM8 3V10H17V3M8 23V15H18V23');}
      else if(type==='cosine'){path('M3 21V3M3 21H23M3 21L21 6M3 21L19 15M10 15Q14 14 14 18');circle(21,6,1.6);circle(19,15,1.6);}
      else if(type==='merge'){path('M3 4V8Q3 13 10 13H21M3 22V18Q3 13 10 13M17 9L21 13L17 17');}
      else if(type==='split'){path('M3 13H9Q15 13 15 6V3M9 13Q15 13 15 20V23M11 7L15 3L19 7M11 19L15 23L19 19');}
      else if(type==='matrix'){for(let i=0;i<3;i++)for(let j=0;j<3;j++)g.append(n('rect',{x:3+i*7,y:3+j*7,width:4,height:4,rx:.6,fill:i===j?color:'none'}));}
      else if(type==='distribution'){path('M2 21H24M3 20C8 20 7 5 13 5C19 5 18 20 23 20M13 3V22');}
      else if(type==='group'){circle(7,6,3);circle(19,6,3);circle(13,17,3);path('M3 14V12Q7 9 11 12M15 12Q19 9 23 12V14M7 24V23Q13 19 19 23V24');}
      else if(type==='chart'){path('M3 3V23H24M7 19V13H10V19M13 19V9H16V19M19 19V4H22V19');}
      else if(type==='check'){circle(13,13,10);path('M7 13L11 17L19 9');}
      else if(type==='sliders'){path('M3 6H22M3 13H22M3 20H22');for(const [xx,yy] of [[9,6],[17,13],[11,20]])g.append(n('rect',{x:xx-2,y:yy-3,width:4,height:6,rx:1,fill:C.paper}));}
      else if(type==='scale'){path('M3 3V23H23M7 17H20M7 11H17M7 5H13M10 2V5M16 8V11M21 14V17');}
      else{for(const [a,b] of [[[4,5],[13,4]],[[4,5],[13,13]],[[4,21],[13,13]],[[4,21],[13,22]],[[13,4],[22,9]],[[13,13],[22,9]],[[13,13],[22,19]],[[13,22],[22,19]]])path(`M${a.join(' ')}L${b.join(' ')}`);for(const [xx,yy] of [[4,5],[4,21],[13,4],[13,13],[13,22],[22,9],[22,19]]){g.append(n('circle',{cx:xx,cy:yy,r:2.5,fill:C.paper}));}}
      parent.append(g);
    }
    function body(group,node,color,current){
      const {x,y,w,h,shape}=node,attrs={fill:current?'#f0f4ff':C.paper,stroke:color,'stroke-width':current?2:1.3,class:'sim-node-body'};
      const path=d=>group.append(n('path',{d,...attrs}));
      if(shape==='encoder')path(`M${x} ${y}H${x+w-20}L${x+w} ${y+h/2}L${x+w-20} ${y+h}H${x}Z`);
      else if(shape==='vector')path(`M${x+14} ${y}H${x+w}L${x+w-14} ${y+h}H${x}Z`);
      else if(shape==='hexagon')path(`M${x+20} ${y}H${x+w-20}L${x+w} ${y+h/2}L${x+w-20} ${y+h}H${x+20}L${x} ${y+h/2}Z`);
      else if(shape==='ellipse')group.append(n('ellipse',{cx:x+w/2,cy:y+h/2,rx:w/2,ry:h/2,...attrs}));
      else if(shape==='document'){
        path(`M${x} ${y}H${x+w-22}L${x+w} ${y+22}V${y+h}H${x}Z`);
        group.append(n('path',{d:`M${x+w-22} ${y}V${y+22}H${x+w}`,fill:'none',stroke:color}));
      }else if(shape==='database'){
        path(`M${x} ${y+14}C${x} ${y-4} ${x+w} ${y-4} ${x+w} ${y+14}V${y+h-14}C${x+w} ${y+h+4} ${x} ${y+h+4} ${x} ${y+h-14}Z`);
        group.append(n('ellipse',{cx:x+w/2,cy:y+14,rx:w/2,ry:14,fill:current?'#e7efff':'#f3f6fb',stroke:color}));
      }else if(shape==='stack'){
        group.append(n('rect',{x:x+8,y,width:w-8,height:h-8,rx:5,fill:'#ecf1f8',stroke:color}));
        group.append(n('rect',{x:x+4,y:y+4,width:w-8,height:h-8,rx:5,fill:C.paper,stroke:color}));
        group.append(n('rect',{x,y:y+8,width:w-8,height:h-8,rx:5,...attrs}));
      }else if(shape==='matrix')path(`M${x+12} ${y}H${x+w-12}L${x+w} ${y+12}V${y+h-12}L${x+w-12} ${y+h}H${x+12}L${x} ${y+h-12}V${y+12}Z`);
      else if(shape==='model')path(`M${x} ${y+25}Q${x} ${y} ${x+25} ${y}H${x+w-25}Q${x+w} ${y} ${x+w} ${y+25}V${y+h}H${x}Z`);
      else group.append(n('rect',{x,y,width:w,height:h,rx:shape==='result'?30:shape==='scores'?6:12,...attrs}));
    }
    const fills={blue:['#f4f7ff','#bdcde4'],mint:['#f0f8f5','#aacabd'],purple:['#f7f3fb','#c4b7d6'],gold:['#fff9eb','#dac68f']};
    for(const module of modules){
      const members=module.members.map(id=>byId[id]),space=compact?8:12;
      const x=Math.min(...members.map(node=>node.x))-space,y=Math.min(...members.map(node=>node.y))-42;
      const right=Math.max(...members.map(node=>node.x+node.w))+space,bottom=Math.max(...members.map(node=>node.y+node.h))+12;
      const group=n('g',{'data-module':module.id,'data-members':module.members.join(','),'data-bounds':[x,y,right-x,bottom-y].join(',')});
      group.append(n('rect',{x,y,width:right-x,height:bottom-y,rx:module.id==='fit'||module.id==='prompts'?22:14,fill:fills[module.tone][0],stroke:fills[module.tone][1],'stroke-dasharray':module.id==='fit'||module.id==='prompts'?'5 4':'none','stroke-width':1,class:'sim-region-frame'}));
      wrap(group,x+10,y+18,module.title,right-x-20,11,C.muted,550,14);
      root.append(group);
    }

    // Route in the clear channels between columns; long compact links use outer rails.
    const port=(node,side)=>side==='left'?[node.x+(node.shape==='vector'?7:0),node.y+node.h/2]:side==='right'?[node.x+node.w-(node.shape==='vector'?7:0),node.y+node.h/2]:side==='top'?[node.x+node.w/2,node.y]:[node.x+node.w/2,node.y+node.h];
    function route(a,b,options){
      if(compact&&options?.compact){
        const side=options.compact,rail=side==='left'?8:W-8,start=port(a,side),end=port(b,side);
        return [start,[rail,start[1]],[rail,end[1]],end];
      }
      if(!compact&&options?.wide==='artifact'){
        const start=port(a,'bottom'),end=port(b,'top');return [start,[start[0],374],[end[0],374],end];
      }
      if(!compact&&b.x>a.x+a.w){
        const start=port(a,'right'),end=port(b,'left'),mid=(start[0]+end[0])/2;
        return [start,[mid,start[1]],[mid,end[1]],end];
      }
      if(owner(a.id)!==owner(b.id)&&b.y>=a.y+a.h){
        const side=compact&&b.x>W/2?'right':'left',start=port(a,'bottom'),end=port(b,side);
        const rail=compact?(side==='left'?8:W-8):Math.min(a.x,b.x)-gap/2;
        return [start,[start[0],start[1]+16],[rail,start[1]+16],[rail,end[1]],end];
      }
      const down=b.y>=a.y+a.h,start=port(a,down?'bottom':'top'),end=port(b,down?'top':'bottom'),mid=(start[1]+end[1])/2;
      return [start,[start[0],mid],[end[0],mid],end];
    }
    function pathFor(points){
      const clean=points.filter((p,i)=>!i||p[0]!==points[i-1][0]||p[1]!==points[i-1][1]);
      let d=`M${clean[0].join(' ')}`;
      for(let i=1;i<clean.length-1;i++){
        const a=clean[i-1],b=clean[i],c=clean[i+1],la=Math.hypot(b[0]-a[0],b[1]-a[1]),lb=Math.hypot(c[0]-b[0],c[1]-b[1]),r=Math.min(10,la/2,lb/2);
        d+=` L${b[0]-(b[0]-a[0])/la*r} ${b[1]-(b[1]-a[1])/la*r} Q${b.join(' ')} ${b[0]+(c[0]-b[0])/lb*r} ${b[1]+(c[1]-b[1])/lb*r}`;
      }
      return d+` L${clean.at(-1).join(' ')}`;
    }
    for(const [from,to,at,options] of plan.edges){
      const routePoints=route(byId[from],byId[to],options),d=pathFor(routePoints),on=step>=at,color=on?C.blue:C.line;
      root.append(n('path',{d,fill:'none',stroke:color,'stroke-width':step===at?2.5:1.5,'stroke-linecap':'round','data-flow-from':from,'data-flow-to':to,'data-stage':at,class:step===at?'sim-flow-active':''}));
      const end=routePoints.at(-1),before=routePoints.slice(0,-1).reverse().find(p=>p[0]!==end[0]||p[1]!==end[1]);
      const angle=Math.atan2(end[1]-before[1],end[0]-before[0]);
      const head=[[-7,-4],[0,0],[-7,4]].map(([x,y])=>[end[0]+x*Math.cos(angle)-y*Math.sin(angle),end[1]+x*Math.sin(angle)+y*Math.cos(angle)]);
      root.append(n('path',{d:`M${head.map(p=>p.join(' ')).join('L')}`,fill:'none',stroke:color,'stroke-width':1.5}));
      if(motion&&step===at){const token=n('circle',{r:4,fill:C.blue,class:'sim-travel-dot'});token.append(n('animateMotion',{path:d,dur:'1.3s',repeatCount:1,fill:'freeze'}));root.append(token);}
    }

    function scatter(group,node){
      const {x,y,w,h}=node,plotHeight=104,X=v=>x+20+v*(w-40),Y=v=>y+57+(1-v)*plotHeight;
      for(let i=1;i<4;i++)group.append(n('line',{x1:x+16,y1:y+57+i*plotHeight/4,x2:x+w-16,y2:y+57+i*plotHeight/4,stroke:'#e8eef5'}));
      if(step>=2)for(let k=0;k<2;k++){
        const cx=step>=5?(k?.69:.29):(k?.78:.22),cy=step>=5?(k?.54:.46):(k?.35:.65);
        const ellipse=n('ellipse',{cx:X(cx),cy:Y(cy),rx:(w-40)*(step>=5?.22:.19),ry:plotHeight*.24,fill:k?C.orange:C.teal,opacity:.08,'data-context-region':k});
        if(step===5&&motion){
          ellipse.append(n('animate',{attributeName:'cx',from:X(k?.78:.22),to:X(k?.69:.29),dur:'.8s',repeatCount:1}),n('animate',{attributeName:'cy',from:Y(k?.35:.65),to:Y(k?.54:.46),dur:'.8s',repeatCount:1}));
        }
        group.append(ellipse);
      }
      if(step>=3)near.forEach(({i})=>group.append(n('path',{d:`M${X(.51)} ${Y(.47)}L${X(points[i].x)} ${Y(points[i].y)}`,stroke:'#8293a6','stroke-width':1,fill:'none','data-neighbor':i})));
      points.forEach((p,i)=>group.append(n('circle',{cx:X(p.x),cy:Y(p.y),r:i===40?5:2.9,fill:step<2?'#a9b6c6':(i===40?step>=4:p.k===1)?C.orange:C.teal,opacity:i===40?1:.75,'data-image':i+1})));
      group.append(n('circle',{cx:X(.51),cy:Y(.47),r:11,fill:'none',stroke:C.ink}));
      if(step>=2)for(let k=0;k<2;k++){
        const xx=X(k?.78:.22),yy=Y(k?.35:.65),color=k?C.orange:C.teal;
        group.append(n('path',{d:`M${xx} ${yy-6}l6 6-6 6-6-6Z`,fill:C.paper,stroke:color,'stroke-width':1.5,'data-anchor':k}));
        if(step>=5){const mx=X(k?.69:.29),my=Y(k?.54:.46);group.append(n('path',{d:`M${mx-5} ${my}H${mx+5}M${mx} ${my-5}V${my+5}`,stroke:color,'stroke-width':1.5,'data-stat-mean':k}));}
      }
      const p=step>=4?[.35,.65]:[.52,.48],half=(w-44)/2;
      ['Real','Fake'].forEach((label,i)=>{
        const xx=x+16+i*(half+12),yy=y+185;
        text(group,xx,yy,label,10,i?C.orange:C.teal);
        text(group,xx+half,yy,step>=2?`${Math.round(p[i]*100)}%`:'—',10,C.muted,500,'end');
        group.append(n('rect',{x:xx,y:yy+7,width:half,height:3,rx:1.5,fill:C.soft}));
        if(step>=2)group.append(n('rect',{x:xx,y:yy+7,width:half*p[i],height:3,rx:1.5,fill:i?C.orange:C.teal}));
      });
      const captions=['41 query chưa nhãn','Embedding giữ nguyên','Prior và anchors','Ba láng giềng của A','Posterior của A đổi','Cập nhật thống kê','Nhãn cuối: Fake'];
      text(group,x+16,y+h-15,`${step+1}/7 · ${captions[step]}`,10,C.muted,500);
    }
    function scores(group,node){
      const p=calculation.p,labels=p.length===6?classes:['Real','Fake'],best=p.indexOf(Math.max(...p)),show=step>=node.stage;
      const {x,y,w,h}=node,tight=w<150,row=tight?38:32,top=y+82;
      p.forEach((value,i)=>{
        const yy=top+i*row;
        if(tight)wrap(group,x+14,yy,labels[i],w-58,10,show&&i===best?C.teal:C.muted);
        else text(group,x+14,yy,labels[i],11,show&&i===best?C.teal:C.muted);
        text(group,x+w-14,yy,show?`${Math.round(value*100)}%`:'—',11,show?C.ink:C.muted,500,'end');
        const barY=yy+(tight?22:7);
        group.append(n('rect',{x:x+14,y:barY,width:w-28,height:4,rx:2,fill:C.soft}));
        if(show)group.append(n('rect',{x:x+14,y:barY,width:(w-28)*value,height:4,rx:2,fill:i===best?C.teal:C.blue}));
      });
      if(p.length===6&&!tight)text(group,x+14,y+h-17,show?`→ ${labels[best]}`:'Chấm trực tiếp sáu lớp',11,show?C.teal:C.muted,550);
    }
    for(const node of nodes){
      const {id,x,y,w,h,title,lines,stage,kind,shape}=node,on=step>=stage,current=step===stage;
      const group=n('g',{'data-pipeline-node':id,'data-region':owner(id),'data-shape':shape,'data-bounds':[x,y,w,h].join(','),'data-stage':stage,'data-state':current?'current':on?'done':'pending',class:'sim-pipeline-node'});
      const accent=on?(kind==='result'?C.teal:C.blue):C.line,ink=on?C.ink:C.muted;
      body(group,node,accent,current);
      if(shape==='photo'){
        group.append(n('image',{x:x+10,y:y+10,width:w-20,height:106,href:c.image,preserveAspectRatio:'xMidYMid meet','data-input-image':id,role:'img','aria-label':'Ảnh bài đăng Fakeddit train d89ibd'}));
        wrap(group,x+14,y+140,title,w-56,12,ink,550);
        icon(group,'image',x+w-35,y+h-38,on?C.blue:C.muted);
      }else if(shape==='scatter'){
        icon(group,node.icon,x+14,y+12,on?C.blue:C.muted);
        wrap(group,x+49,y+28,title,w-64,12,ink,550);
        scatter(group,node);
      }else{
        const centered=shape==='ellipse',inset=['ellipse','hexagon','vector'].includes(shape)?25:14;
        const left=x+inset,width=w-inset*2,headerY=y+(shape==='database'?64:49);
        icon(group,node.icon,centered?x+w/2-12:x+inset,y+(shape==='database'?26:12),on?(shape==='database'?C.orange:kind==='result'?C.teal:C.blue):C.muted);
        const titleHeight=wrap(group,left,headerY,title,width,w<175?12:14,ink,550,17,centered?'middle':'start');
        let textY=headerY+titleHeight+8;
        if(shape==='article'){
          group.append(n('image',{x:x+14,y:y+83,width:w-28,height:58,href:c.image,preserveAspectRatio:'xMidYMid meet','data-input-image':id,role:'img','aria-label':'Ảnh của bài đăng đang mô phỏng'}));
          group.append(n('title',{},c.title));
          wrap(group,x+14,y+157,c.title,w-28,10,C.muted,400,14,'start',3);
        }else if(shape==='document')wrap(group,left,textY,c.title,width,10,C.muted,400,14);
        else if(kind==='scores')scores(group,node);
        else{
          for(const line of lines)textY+=wrap(group,left,textY,line,width,11,C.muted,400,17,centered?'middle':'start');
          if(kind==='result'&&calculation.p.length&&step===recipe.steps.length-1){const p=calculation.p,best=p.indexOf(Math.max(...p));text(group,x+25,y+h-16,p.length===6?classes[best]:['Real','Fake'][best],14,C.teal,550);}
        }
      }
      if(current&&motion)group.append(n('animate',{attributeName:'opacity',from:'.65',to:'1',dur:'.35s',repeatCount:1}));
      root.append(group);
    }
    return root;
  }
  window.MethodStage={draw};
})();
