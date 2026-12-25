/* Fixed-target occlusion measurements from worker records; never fabricated overlays. */
(() => {
  'use strict';
  const $=id=>document.getElementById(id),NS='http://www.w3.org/2000/svg';
  const el=(tag,value,cls)=>{const node=document.createElement(tag);if(value!==undefined)node.textContent=value;if(cls)node.className=cls;return node;};
  const signed=x=>Number.isFinite(x)?`${x>0?'+':''}${x.toFixed(4)}`:'—';
  const tone=x=>x>0?'supports':x<0?'opposes':'unchanged';
  const cpSpan=(text,start,end)=>[Array.from(text.slice(0,start)).length,Array.from(text.slice(0,end)).length];
  const measurements=record=>(record?.evidence?.interventions||[]).filter(row=>!row.control&&Number.isFinite(row.delta));
  let reviewed=[],original='',ready=false;
  function editor(){
    const title=$('title').value;
    if(title!==original){reviewed=[];original=title;}
    const candidates=$('evidence-words');candidates.replaceChildren();
    for(const match of [...title.matchAll(/\S+/gu)].slice(0,48)){
      const span=cpSpan(title,match.index,match.index+match[0].length),button=el('button',match[0],'word-choice');
      button.type='button';button.setAttribute('aria-pressed',String(reviewed.some(([a,b])=>a<=span[0]&&b>=span[1])));
      button.onclick=()=>toggle(span);candidates.append(button);
    }
    const selected=$('evidence-selected');selected.replaceChildren();
    const chars=Array.from(title);
    for(const span of reviewed){const button=el('button',chars.slice(...span).join('')+' ×','selected-word');button.type='button';button.setAttribute('aria-label','Bỏ cụm '+chars.slice(...span).join(''));button.onclick=()=>toggle(span);selected.append(button);}
    $('evidence-selection-note').textContent=`Đã chọn ${reviewed.length}/8 cụm. Không chọn cụm thì chỉ đo vùng ảnh. Có thể bôi đen một cụm trong ô tiêu đề rồi bấm Thêm cụm.`;
  }
  function toggle(span){
    const contained=reviewed.findIndex(([a,b])=>a<=span[0]&&b>=span[1]);
    if(contained>=0)reviewed.splice(contained,1);
    else{
      if(reviewed.length>=8){$('evidence-selection-note').textContent='Tối đa 8 cụm; bỏ một cụm trước khi thêm.';return;}
      if(reviewed.some(([a,b])=>a<span[1]&&b>span[0])){$('evidence-selection-note').textContent='Cụm mới chồng lên cụm đã chọn. Hãy bỏ cụm cũ trước.';return;}
      reviewed.push(span);reviewed.sort((a,b)=>a[0]-b[0]);
    }
    editor();
  }
  function initEditor(){
    if(ready)return;ready=true;
    $('title').addEventListener('input',editor);
    $('explain').onchange=()=>{$('explanation-controls').hidden=!$('explain').checked;};
    $('evidence-add-span').onclick=()=>{
      const area=$('title');if(area.value!==original)editor();
      const span=cpSpan(area.value,area.selectionStart,area.selectionEnd);
      if(span[0]===span[1]||!Array.from(area.value).slice(...span).join('').trim()){$('evidence-selection-note').textContent='Bôi đen một cụm nguyên vẹn trong ô tiêu đề trước.';return;}
      toggle(span);
    };
    $('evidence-clear-spans').onclick=()=>{reviewed=[];editor();};editor();
  }
  function options(){if($('title').value!==original)editor();return {explain:$('explain').checked,language:$('explanation-language').value,spans:[],protected_spans:[],occlusion_grid:Number($('occlusion-grid')?.value||6),text_group_size:Number($('text-group-size')?.value||1)};}
  const reasonLabels={
    EXPLANATION_NOT_RUN:'Chưa yêu cầu đo ảnh hưởng.',EXPLANATION_RULES_NOT_VALIDATED:'Quy tắc xác nhận bằng chứng chưa được kiểm định cho classifier này.',
    NO_STABLE_LOCAL_EVIDENCE:'Chưa có vùng/cụm vượt điều kiện đối chứng.',UNSUPPORTED_SPAN_SEGMENTATION:'Chưa chọn cụm chữ để đo.',
    MATCHED_CONTROLS_INSUFFICIENT:'Một số phép đo chưa đủ đối chứng tương ứng.',EXPLANATION_BUDGET_EXCEEDED:'Đã chạm giới hạn thời gian hoặc số lượt; kết quả có thể chưa đủ.',
    TEXT_SPAN_LIMIT_EXCEEDED:'Số cụm vượt giới hạn đo.'
  };
  function csv(record){
    const head=['task','predicted_name','prediction_status','kind','pair','control','text','start','end','x1','y1','x2','y2','target','rival','before','after','delta','direction','rule','matched','score_kind','score_units','evidence_status','execution_mode','method_version','language'];
    const quote=value=>{let s=String(value??'');if(typeof value==='string'&&/^[\s]*[=+\-@]/.test(s))s="'"+s;return '"'+s.replace(/"/g,'""')+'"';};
    const recordKeys=new Set(['task','predicted_name','prediction_status','evidence_status','execution_mode','method_version','language']);
    const rows=(record.evidence?.interventions||[]).map(row=>head.map(key=>quote(key==='score_units'?record.evidence.score_units:recordKeys.has(key)?record[key]:row[key])).join(','));
    return [head.join(','),...rows].join('\r\n');
  }
  function renderLegacy(record){
    const root=el('div',undefined,'evidence-view'),evidence=record?.evidence||{},rows=measurements(record);
    const title=record?.metadata?.title||'',chars=Array.from(title),target=record?.labels?.[evidence.target]||record?.predicted_name||'—';
    const available=record?.evidence_status==='available';
    root.append(el('h3','Vùng ảnh và cụm chữ ảnh hưởng đến dự đoán'));
    root.append(el('p',`Đang giải thích dự đoán “${target}”`,'evidence-target'));
    const badges=el('div',undefined,'evidence-badges');
    badges.append(el('span',available?'Bằng chứng đạt quy tắc đã kiểm định':rows.length?'Đã đo ảnh hưởng · bằng chứng chưa được xác nhận':'Chưa có phép đo','chip '+(available?'success':'neutral')));
    if(record?.execution_mode!=='live_inference')badges.append(el('span',record?.execution_mode==='saved_result'?'Kết quả đã lưu':'Dữ liệu kiểm thử · không phải dự đoán GPU thật','chip neutral'));
    root.append(badges);
    root.append(el('p',evidence.score_kind==='fixed_rival_margin'?'Điểm đang xem là chênh lệch giữa nhãn được giải thích và lớp đối thủ cố định.':'Điểm đang xem là điểm thô của nhãn được giải thích, không phải phần trăm xác suất.','field-note'));
    const reasons=evidence.evidence_reason_codes||record?.evidence_reason_codes||[];
    if(!rows.length){root.append(el('p','Chưa có phép đo. Bật phân tích ảnh/cụm chữ trong Cấu hình suy luận rồi chạy lại.'));return root;}
    const legend=el('div',undefined,'evidence-legend');
    legend.append(el('span','Góp phần tăng điểm','legend-item supports'),el('span','Góp phần giảm điểm','legend-item opposes'),el('span','Điểm không đổi','legend-item unchanged'));
    root.append(legend,el('p','Màu càng đậm: ảnh hưởng càng lớn trong từng nhóm ảnh hoặc chữ. Phần gạch chân nét đứt chưa được đo. Màu không xác định vùng bị chỉnh sửa.','field-note'));
    const readout=el('section',undefined,'evidence-readout');readout.setAttribute('role','status');readout.setAttribute('aria-live','polite');
    readout.append(el('p','Chọn một vùng ảnh hoặc cụm chữ để xem điều gì thay đổi khi che hoặc bỏ phần đó.'));
    const select=(row,label)=>{
      root.querySelectorAll('[data-pair]').forEach(node=>{const selected=node.dataset.pair===row.pair;node.classList.toggle('is-selected',selected);node.setAttribute('aria-pressed',String(selected));});
      root.classList.toggle('has-selection',row.kind==='image');
      readout.replaceChildren();
      const action=row.kind==='image'?'Che vùng này':'Bỏ cụm này',change=row.after>row.before?'tăng':row.after<row.before?'giảm':'giữ nguyên';
      readout.append(el('h4',`${label} ${row.delta>0?'góp phần tăng':row.delta<0?'góp phần giảm':'chưa làm thay đổi'} điểm “${target}”.`));
      readout.append(el('p',`${action} → điểm ${change}${row.delta===0?'':` ${Math.abs(row.delta).toFixed(4)}`}.`,'evidence-impact-sentence'));
      const scores=el('div',undefined,'evidence-score-comparison');
      for(const [name,value] of [['Trước can thiệp',row.before],['Sau can thiệp',row.after]]){const item=el('div');item.append(el('span',name),el('strong',signed(value)));scores.append(item);}readout.append(scores);
      const before=row.logits_before,after=row.logits_after;
      if(Array.isArray(before)&&Array.isArray(after)&&before.length===record.labels?.length&&after.length===before.length&&before.every(Number.isFinite)&&after.every(Number.isFinite)){
        const winner=values=>values.indexOf(Math.max(...values)),old=record.labels[winner(before)],next=record.labels[winner(after)];
        readout.append(el('p',old===next?`Dự đoán vẫn là “${next}”.`:`Mô hình đổi dự đoán: ${old} → ${next}.`,'evidence-verdict-change'));
      }
      if(row.kind==='text'){
        const compare=el('div',undefined,'evidence-title-comparison'),full=el('div'),removed=el('div');full.append(el('strong','Tiêu đề đầy đủ'),el('p',title));removed.append(el('strong','Sau khi bỏ cụm đã chọn'),el('p',chars.slice(0,row.start).join('')+chars.slice(row.end).join('')));compare.append(full,removed);readout.append(compare);
      }else if(validImage(row)&&/^data:image\/(?:png|jpeg|webp);base64,[a-z0-9+/=\s]+$/i.test(display||'')){
        const preview=el('figure',undefined,'evidence-mask-preview'),stage=el('div',undefined,'evidence-image'),img=el('img');img.src=display;img.alt=`Minh họa vị trí vùng bị che: ${label}`;stage.append(img);
        const mask=el('span',undefined,'evidence-mask');Object.assign(mask.style,{left:`${row.x1/width*100}%`,top:`${row.y1/height*100}%`,width:`${(row.x2-row.x1)/width*100}%`,height:`${(row.y2-row.y1)/height*100}%`});stage.append(mask);preview.append(stage,el('figcaption','Minh họa vị trí can thiệp; điểm trên lấy từ phép đo của worker.'));readout.append(preview);
      }
    };
    const grid=el('div',undefined,'evidence-grid'),imagePanel=el('section',undefined,'evidence-image-panel'),textPanel=el('section',undefined,'evidence-text-panel');
    imagePanel.append(el('h4','Ảnh · chọn vùng để xem ảnh hưởng'));
    const imageRows=rows.filter(row=>row.kind==='image'),size=record.metadata?.image_size||[];
    const [width,height]=size,display=record.metadata?.display_image;
    const validImage=row=>[row.x1,row.y1,row.x2,row.y2].every(Number.isFinite)&&0<=row.x1&&row.x1<row.x2&&row.x2<=width&&0<=row.y1&&row.y1<row.y2&&row.y2<=height;
    const regions=imageRows.filter(validImage),maxDelta=Math.max(...regions.map(row=>Math.abs(row.delta)),1e-12);
    if(Number.isFinite(width)&&width>0&&Number.isFinite(height)&&height>0&&/^data:image\/(?:png|jpeg|webp);base64,[a-z0-9+/=\s]+$/i.test(display||'')){
      const figure=el('div',undefined,'evidence-image');const image=el('img');image.src=display;image.alt='Ảnh đầu vào đã xoay đúng hướng và các vùng được đo ảnh hưởng';image.style.aspectRatio=`${width} / ${height}`;
      const svg=document.createElementNS(NS,'svg');svg.setAttribute('viewBox',`0 0 ${width} ${height}`);svg.setAttribute('aria-label','Các vùng ảnh được đo bằng occlusion');
      regions.forEach((row,index)=>{
        const group=document.createElementNS(NS,'g'),rect=document.createElementNS(NS,'rect'),label=document.createElementNS(NS,'text'),color=row.delta>0?'#087f72':row.delta<0?'#b45309':'#6d7c8b';
        group.setAttribute('role','button');group.setAttribute('aria-pressed','false');group.setAttribute('tabindex','0');group.setAttribute('aria-label',`Vùng ${index+1}: ${row.delta>0?'góp phần tăng điểm':row.delta<0?'góp phần giảm điểm':'điểm không đổi'}`);group.dataset.pair=row.pair;
        for(const [key,value] of Object.entries({x:row.x1,y:row.y1,width:row.x2-row.x1,height:row.y2-row.y1,fill:color,'fill-opacity':.07+.43*Math.abs(row.delta)/maxDelta,stroke:color,'stroke-width':2,'vector-effect':'non-scaling-stroke'}))rect.setAttribute(key,value);
        // SVG units are image pixels, not screen pixels. A fixed minimum font can
        // escape a tiny upload and move the group's click target over its heading.
        const cellWidth=row.x2-row.x1,cellHeight=row.y2-row.y1;
        const labelSize=Math.min(width/28,cellWidth*.25,cellHeight*.18);
        label.setAttribute('x',row.x1+cellWidth*.08);label.setAttribute('y',row.y1+cellHeight*.25);label.setAttribute('font-size',labelSize);label.setAttribute('fill','#12263b');label.setAttribute('paint-order','stroke');label.setAttribute('stroke','white');label.setAttribute('stroke-width',labelSize*.12);label.setAttribute('pointer-events','none');label.setAttribute('aria-hidden','true');label.textContent=String(index+1);
        group.append(rect,label);group.onclick=()=>select(row,`Vùng ${index+1}`);group.onkeydown=event=>{if(event.key==='Enter'||event.key===' '){event.preventDefault();select(row,`Vùng ${index+1}`);}};svg.append(group);
      });
      figure.append(image,svg);imagePanel.append(figure);
    }else imagePanel.append(el('p','Không có ảnh hiển thị phù hợp; tọa độ các vùng vẫn có trong bảng và JSON.','field-note'));
    const ranked=el('div',undefined,'evidence-region-list');
    [...regions].sort((a,b)=>Math.abs(b.delta)-Math.abs(a.delta)).slice(0,8).forEach(row=>{const index=regions.indexOf(row)+1,button=el('button',`Vùng ${index} · ${row.delta>0?'tăng điểm':row.delta<0?'giảm điểm':'không đổi'}`,'influence-chip '+tone(row.delta));button.type='button';button.dataset.pair=row.pair;button.setAttribute('aria-pressed','false');button.onclick=()=>select(row,`Vùng ${index}`);ranked.append(button);});imagePanel.append(ranked);
    textPanel.append(el('h4','Tiêu đề · chọn cụm để xem ảnh hưởng'));
    const spans=rows.filter(row=>row.kind==='text'&&Number.isInteger(row.start)&&Number.isInteger(row.end)&&row.start>=0&&row.end<=chars.length&&row.end>row.start&&chars.slice(row.start,row.end).join('')===row.text).sort((a,b)=>a.start-b.start);
    const textMax=Math.max(...spans.map(row=>Math.abs(row.delta)),1e-12);
    const marked=el('p',undefined,'evidence-marked-title');let cursor=0;
    for(const row of spans){if(row.start<cursor)continue;marked.append(el('span',chars.slice(cursor,row.start).join(''),'evidence-unmeasured'));const button=el('button',row.text,'evidence-word '+tone(row.delta));button.type='button';button.title=row.delta>0?'Góp phần tăng điểm':row.delta<0?'Góp phần giảm điểm':'Điểm không đổi';button.style.setProperty('--influence',String(.12+.30*Math.abs(row.delta)/textMax));button.dataset.pair=row.pair;button.setAttribute('aria-pressed','false');button.onclick=()=>select(row,`Cụm “${row.text}”`);marked.append(button);cursor=row.end;}
    marked.append(el('span',chars.slice(cursor).join(''),'evidence-unmeasured'));textPanel.append(marked);
    if(!spans.length)textPanel.append(el('p','Không có cụm chữ đã đo. Chọn cụm ở trang Cấu hình suy luận để đo cùng ảnh.','field-note'));
    const list=el('div',undefined,'evidence-text-list');
    [...spans].sort((a,b)=>Math.abs(b.delta)-Math.abs(a.delta)).forEach(row=>{const button=el('button',`${row.text} · ${row.delta>0?'tăng điểm':row.delta<0?'giảm điểm':'không đổi'}`,'influence-chip '+tone(row.delta));button.type='button';button.dataset.pair=row.pair;button.setAttribute('aria-pressed','false');button.onclick=()=>select(row,`Cụm “${row.text}”`);list.append(button);});textPanel.append(list);
    grid.append(imagePanel,textPanel);root.append(grid,readout);
    root.append(el('p',available?'Đã đo mức thay đổi điểm; các vùng/cụm đạt quy tắc xác nhận được ghi trong chi tiết.':'Đã đo mức thay đổi điểm. Chưa đủ cơ sở xác nhận các vùng/cụm là bằng chứng giải thích đáng tin cậy.','field-note'));
    const details=el('details',undefined,'evidence-technical');details.append(el('summary','Chi tiết phép đo'));
    if(reasons.length)details.append(el('p',reasons.map(code=>reasonLabels[code]||code).join(' '),'field-note'));
    details.append(el('p',`${evidence.evaluations??'—'}/${evidence.budget??49} lượt dự đoán · ${(evidence.latency_seconds||0).toFixed(2)} s · ${evidence.score_kind==='fixed_rival_margin'?'chênh lệch với lớp đối thủ cố định':'điểm thô của nhãn cố định'} (${evidence.score_units||'model_logit'}). Điểm này không phải phần trăm xác suất. Δ = trước − sau.`,'field-note'));
    const table=el('table'),thead=el('thead'),hr=el('tr');['Phép thử','Trước','Sau','Δ'].forEach(text=>hr.append(el('th',text)));thead.append(hr);const tbody=el('tbody');(evidence.interventions||[]).filter(row=>Number.isFinite(row.delta)).forEach(row=>{const tr=el('tr');[(row.control?'Đối chứng · ':'')+(row.kind==='image'?`Vùng ảnh ${row.pair}`:row.text),signed(row.before),signed(row.after),signed(row.delta)].forEach(text=>tr.append(el('td',text)));tbody.append(tr);});table.append(thead,tbody);details.append(table);
    const actions=el('div',undefined,'evidence-actions'),download=el('button','Tải bảng phép đo CSV','button secondary small');download.type='button';download.onclick=()=>{
      const url=URL.createObjectURL(new Blob(['\ufeff'+csv(record)],{type:'text/csv;charset=utf-8'})),a=el('a');a.href=url;a.download=`influence-${record.task||'task'}.csv`;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
    };actions.append(download,el('span','JSON của yêu cầu chứa đầy đủ phép đo, đối chứng và metadata.','field-note'));details.append(actions);root.append(details);
    return root;
  }
  function renderInfluence(record){
    const root=el('section',undefined,'evidence-view influence-view'),ev=record.evidence;
    const rows=measurements(record),labels=record.labels||[],title=record.metadata?.title||'',chars=Array.from(title);
    const picker=el('select');picker.setAttribute('aria-label','Nhãn cần xem ảnh hưởng');
    labels.forEach((name,i)=>{const option=el('option',name);option.value=String(i);picker.append(option);});picker.value=String(ev.target);
    root.append(picker);const body=el('div');root.append(body);
    const rebuild=()=>{
      body.replaceChildren();const c=Number(picker.value);
      const effect=row=>row.logits_before[c]-row.logits_after[c];
      const legend=el('div',undefined,'evidence-legend');legend.append(el('span','Nâng điểm '+labels[c],'legend-item supports'),el('span','Hạ điểm '+labels[c],'legend-item opposes'));body.append(legend);
      if(!ev.complete)body.append(el('p',`Đã đo ${ev.evaluations-1}/${ev.planned_evaluations-1} phần · ${ev.evidence_reason_codes?.includes("EXPLANATION_MEASUREMENT_FAILED")?"phép đo chưa hoàn tất":"hết thời gian"}. Vùng chưa đo không được tô màu.`,'notice'));
      const grid=el('div',undefined,'evidence-grid'),left=el('section'),right=el('section'),readout=el('section',undefined,'evidence-readout');
      readout.setAttribute('aria-live','polite');readout.append(el('p','Chọn vùng ảnh hoặc cụm chữ để xem điểm trước–sau.'));
      const choose=(row,name)=>{
        readout.replaceChildren(el('h4',name));
        const delta=effect(row),action=row.kind==='image'?'Che vùng':'Bỏ cụm';
        readout.append(el('p',`${action} → điểm ${labels[c]} ${delta>0?'giảm':delta<0?'tăng':'không đổi'}${delta?' '+Math.abs(delta).toFixed(4):''}.`));
        const scores=el('div',undefined,'evidence-score-comparison');
        [['Trước',row.logits_before[c]],['Sau',row.logits_after[c]]].forEach(([name,value])=>{const item=el('div');item.append(el('span',name),el('strong',signed(value)));scores.append(item);});readout.append(scores);
        const before=labels[row.logits_before.indexOf(Math.max(...row.logits_before))],after=labels[row.logits_after.indexOf(Math.max(...row.logits_after))];
        readout.append(el('p',before===after?'Nhãn dự đoán vẫn là '+after+'.':`Nhãn dự đoán: ${before} → ${after}.`));
        root.querySelectorAll('[data-pair]').forEach(node=>{const active=node.dataset.pair===row.pair;node.classList.toggle('is-selected',active);node.setAttribute('aria-pressed',String(active));});
      };
      left.append(el('h4','Ảnh'));const stage=el('div',undefined,'evidence-image');
      const display=record.metadata?.display_image,size=record.metadata?.image_size||[],[width,height]=size;
      if(width>0&&height>0&&/^data:image\/(?:png|jpeg|webp);base64,[a-z0-9+/=\s]+$/i.test(display||'')){
        const image=el('img');image.src=display;image.alt='Ảnh đầu vào và điểm ảnh hưởng';image.style.aspectRatio=`${width} / ${height}`;stage.append(image);
        const svg=document.createElementNS(NS,'svg');svg.setAttribute('viewBox',`0 0 ${width} ${height}`);
        const imageRows=rows.filter(r=>r.kind==='image'&&[r.x1,r.y1,r.x2,r.y2].every(Number.isFinite)&&r.x1>=0&&r.y1>=0&&r.x1<r.x2&&r.y1<r.y2&&r.x2<=width&&r.y2<=height),scale=Math.max(...imageRows.map(r=>Math.abs(effect(r))),1e-12);
        imageRows.forEach((row,i)=>{const delta=effect(row),rect=document.createElementNS(NS,'rect');
          for(const [key,value] of Object.entries({x:row.x1,y:row.y1,width:row.x2-row.x1,height:row.y2-row.y1,fill:delta>=0?'#087f72':'#b45309','fill-opacity':.65*Math.abs(delta)/scale}))rect.setAttribute(key,value);
          rect.setAttribute('role','button');rect.setAttribute('tabindex','0');rect.setAttribute('aria-pressed','false');rect.setAttribute('aria-label',`Vùng ${i+1}: ${signed(delta)}`);rect.dataset.pair=row.pair;
          rect.onclick=()=>choose(row,`Vùng ${i+1}`);rect.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();rect.onclick();}};svg.append(rect);
        });stage.append(svg);
      }else stage.append(el('p','Không có ảnh hiển thị.'));
      left.append(stage);right.append(el('h4','Tiêu đề'));
      const text=el('p',undefined,'evidence-marked-title');let cursor=0;
      const words=rows.filter(r=>r.kind==='text'&&Number.isInteger(r.start)&&Number.isInteger(r.end)&&r.start>=0&&r.end<=chars.length&&r.end>r.start&&chars.slice(r.start,r.end).join('')===r.text).sort((a,b)=>a.start-b.start);
      const textScale=Math.max(...words.map(r=>Math.abs(effect(r))),1e-12);
      for(const row of words){if(row.start<cursor)continue;text.append(el('span',chars.slice(cursor,row.start).join(''),'evidence-unmeasured'));const delta=effect(row),button=el('button',row.text,'evidence-word '+tone(delta));button.type='button';button.dataset.pair=row.pair;button.setAttribute('aria-pressed','false');button.style.setProperty('--influence',String(delta===0?0:.08+.35*Math.abs(delta)/textScale));button.onclick=()=>choose(row,`Cụm “${row.text}”`);text.append(button);cursor=row.end;}
      text.append(el('span',chars.slice(cursor).join(''),'evidence-unmeasured'));right.append(text);
      if(!words.length)right.append(el('p','Chưa có cụm chữ được đo.'));
      grid.append(left,right);body.append(grid,readout);
      body.append(el('p','Màu biểu thị ảnh hưởng khi che/xóa, không xác định vùng giả.','field-note'));
    };
    picker.onchange=rebuild;rebuild();return root;
  }

  function render(record){
    const ev=record?.evidence||{};
    if(ev.method==='occlusion_deletion_v1')return renderInfluence(record);
    if(ev.method!=='joint_integrated_gradients_v1'){
      const old=renderLegacy(record);
      old.append(el('p','Kết quả cũ dùng phép che/xóa. Chạy lại với worker mới để xem phân rã đóng góp.','field-note'));
      return old;
    }
    const root=el('section',undefined,'evidence-view relevance-view');
    const integration=ev.integration_diagnostic;
    if(integration){
      const reasons={converged:'Đạt ngưỡng sai số',time_budget:'Hết thời gian tính',max_steps:'Đạt giới hạn số bước'};
      const attempts=(integration.attempts||[]).map(a=>`${a.steps_completed}/${a.steps} bước`).join(' → ');
      root.append(el('p',`${reasons[integration.stop_reason]||'Đã dừng tích phân'}. Các lượt tính: ${attempts}.`,'field-note'));
    }
    const stages=ev.context_stages;
    const summary=(names,rows)=>{
      const table=el('table',undefined,'relevance-totals'),head=el('tr');
      for(const h of names)head.append(el('th',h));
      table.append(head);
      record.labels.forEach((label,i)=>{
        const tr=el('tr');tr.append(el('th',i===ev.target?'✓ '+label:label));
        for(const value of rows(i))tr.append(el('td',value));
        table.append(tr);
      });
      const wrap=el('div',undefined,'relevance-table-wrap');wrap.append(table);root.append(wrap);
    };
    if(stages){
      const pct=v=>(100*v).toFixed(2)+'%';
      root.append(el('h3','Điểm trước và sau StatA'));
      root.append(el('p',stages.status==='adapted'?'So sánh với '+stages.count+' bài tham chiếu không nhãn.':'StatA không cập nhật được nhóm này. Dùng điểm dự phòng.'));
      if(stages.reference)root.append(el('p','Điểm cuối = '+pct(1-stages.weight)+' điểm tham chiếu + '+pct(stages.weight)+' điểm sau StatA. Điểm ban đầu chỉ dùng để khởi tạo StatA.'));
      summary(['Nhãn','Ban đầu','Sau StatA',...(stages.reference?['Tham chiếu']:[]),'Cuối cùng'],i=>
        [stages.prior[i],stages.posterior[i],...(stages.reference?[stages.reference[i]]:[]),record.raw_scores[i]].map(pct));
      root.append(el('h3','Ảnh và chữ giống mẫu đại diện của lớp ở đâu?'),
        el('p','Bản đồ chỉ giải thích độ tương đồng với vector neo của lớp. Điểm quyết định sau StatA nằm trong bảng trên.'));
    }else if(ev.feature_scores){
      const f=ev.feature_scores;
      root.append(el('h3','Các phần tạo nên điểm Few-shot'),el('p','Cộng bốn cột thành phần để ra điểm thô. Quan hệ ảnh–chữ gồm độ lệch và tích giữa hai vector. Dấu ✓ là nhãn dự đoán.'));
      summary(['Nhãn','Ảnh','Tiêu đề','Quan hệ ảnh–chữ','Hệ số chặn','Điểm thô'],i=>
        [f.image[i],f.title[i],f.relation[i],f.bias[i],record.raw_logits[i]].map(signed));
    }else root.append(el('h3','Vùng ảnh và từ đóng góp vào từng nhãn'));
    if(!ev.complete && !ev.sensitivity){
      const codes=ev.evidence_reason_codes||[];
      const contextualRecord=/contextual/i.test(String(record.method_version||record.method||record.metadata?.regime||''));
      if(contextualRecord&&codes.includes('ATTRIBUTION_SCORER_UNSUPPORTED')){
        root.append(el('p','Kết quả Contextual này chưa có dữ liệu điểm trước/sau StatA và bản đồ theo vector đại diện lớp. Khởi động lại worker với runtime mới rồi chạy lại mẫu; kết quả đã lưu không tự cập nhật.','field-note'));
      }
      root.append(el('p',codes.includes('ATTRIBUTION_SCORER_UNSUPPORTED')?
        (contextualRecord?'Chưa có phần giải thích Contextual trong bản ghi này. Kết quả phân loại vẫn được giữ nguyên.':'Phương pháp này chưa hỗ trợ phân rã đóng góp bằng gradient. Kết quả phân loại vẫn hiển thị ở trên.'):
        codes.includes('ATTRIBUTION_TIME_BUDGET')?'Phân tích chưa hoàn tất trong thời gian cho phép. Chưa hiển thị bản đồ đóng góp.':
        'Chưa tính được đóng góp trên runtime này. Kết quả phân loại vẫn được giữ nguyên.'));
      const messages={
        ATTRIBUTION_TEXT_EMBEDDING_UNSUPPORTED:'Chưa xác định được lớp embedding chữ của mô hình.',
        ATTRIBUTION_OUT_OF_MEMORY:'GPU không đủ bộ nhớ để tính bản đồ đóng góp.',
        ATTRIBUTION_TOKEN_PARITY_FAILED:'Token dùng để giải thích chưa khớp token dùng để dự đoán.',
        ATTRIBUTION_CLASSIFIER_PARITY_FAILED:'Điểm của đường giải thích chưa khớp bộ phân loại.',
        ATTRIBUTION_TEXT_NORMALIZATION_UNSUPPORTED:'Tiêu đề đã được chuẩn hóa; chưa ánh xạ được vị trí từ để giải thích.'
      };
      for(const code of codes){if(messages[code])root.append(el('p',messages[code],'field-note'));}
      const details=el('details');details.append(el('summary','Thông tin kỹ thuật'),el('p',codes.join(', ')));
      const diagnostic=ev.diagnostic||{};
      if(diagnostic.stage)details.append(el('p',`Giai đoạn: ${diagnostic.stage}`));
      if(diagnostic.error_type)details.append(el('p',`Loại lỗi: ${diagnostic.error_type}`));
      root.append(details);return root;
    }
    const picker=el('select');picker.setAttribute('aria-label','Chọn nhãn để xem đóng góp');
    for(const [i,label] of record.labels.entries()){const option=el('option',label);option.value=String(i);picker.append(option);}
    picker.value=String(ev.target);root.append(picker);
    const body=el('div');root.append(body);
    const rebuild=()=>{
      body.replaceChildren();const c=Number(picker.value),label=record.labels[c];
      const limit=i=>.001+.05*Math.abs(ev.logits[i]-ev.baseline[i]);
      const valid=i=>Math.abs(ev.residual[i])<=limit(i);
      if(!ev.complete){
        body.append(el('p','Chưa tính xong đóng góp của từng vùng và từ. Chưa thể xác định phần nào nâng hoặc hạ điểm.'));
        return;
      }
      if(!valid(c)){
        const warning=el('div',undefined,'evidence-readout');
        warning.append(el('strong','Tạm ẩn bản đồ đóng góp của '+label+' vì sai số tích phân lớn.'),
          el('p','Sai số '+Math.abs(ev.residual[c]).toFixed(5)+' vượt ngưỡng hiển thị '+limit(c).toFixed(5)+' sau '+(ev.class_steps?.[c]??ev.steps)+' bước. Kết quả phân loại vẫn giữ nguyên.'),
          el('p','Chưa đủ cơ sở để tô xanh hoặc cam. Độ nhạy chỉ cho biết điểm có thể thay đổi khi đầu vào thay đổi.','field-note'));
        body.append(warning);
        return;
      }
      body.append(el('h4','Đóng góp theo vùng và từ so với đầu vào nền · Integrated Gradients'));
      const legend=el('div',undefined,'evidence-legend');legend.append(el('span','Nâng điểm '+label,'legend-item supports'),el('span','Hạ điểm '+label,'legend-item opposes'));body.append(legend);
      const readout=el('div',undefined,'evidence-readout');readout.setAttribute('role','status');readout.setAttribute('aria-live','polite');
      readout.append(el('p','Chọn vùng ảnh hoặc từ để xem đóng góp cho tất cả các nhãn.'));
      const inspect=(row,name)=>{readout.replaceChildren(el('strong',name));const table=el('table');
        for(const [i,l] of record.labels.entries()){const tr=el('tr');tr.append(el('th',l),el('td',valid(i)?signed(row.values[i]):'Sai số lớn'));table.append(tr);}readout.append(table);};
      const grid=el('div',undefined,'evidence-grid'),left=el('section'),right=el('section');
      left.append(el('h4','Ảnh · đóng góp theo vùng 14 × 14 pixel'));
      const figure=el('div',undefined,'evidence-image'),img=el('img');
      img.src=ev.display_image;img.alt='Ảnh sau tiền xử lý, đúng phần mô hình nhìn thấy';figure.append(img);
      const svg=document.createElementNS(NS,'svg');svg.setAttribute('viewBox',`0 0 ${ev.image_size.join(' ')}`);
      const scale=Math.max(...ev.regions.map(r=>Math.abs(r.values[c])),1e-12);
      ev.regions.forEach((r,i)=>{const rect=document.createElementNS(NS,'rect'),v=r.values[c];
        for(const [k,val] of Object.entries({x:r.x1,y:r.y1,width:r.x2-r.x1,height:r.y2-r.y1,fill:v>=0?'#087f72':'#b45309','fill-opacity':.85*Math.abs(v)/scale}))rect.setAttribute(k,val);
        rect.setAttribute('role','button');rect.setAttribute('tabindex','0');rect.setAttribute('aria-label',`Vùng ${i+1}, đóng góp ${signed(v)}`);
        rect.onclick=()=>inspect(r,`Vùng ${i+1}`);rect.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();rect.onclick();}};svg.append(rect);
      });figure.append(svg);left.append(figure,el('p','Hiển thị đúng ảnh đã resize/crop đưa vào encoder. Màu càng đậm, mức đóng góp càng lớn. Ảnh và chữ có thang màu riêng. Bấm từng vùng để xem số. Màu không xác định nơi bị chỉnh sửa.','field-note'));
      right.append(el('h4','Tiêu đề · đóng góp theo từ'));
      const text=el('p',undefined,'evidence-marked-title'),chars=Array.from(ev.title),textScale=Math.max(...ev.words.map(w=>Math.abs(w.values[c])),1e-12);let cursor=0;
      const selectedWords=new Set();
      for(const word of ev.words){text.append(el('span',chars.slice(cursor,word.start).join('')));const v=word.values[c],b=el('button',word.text,'evidence-word '+tone(v));b.type='button';b.style.backgroundColor=`rgba(${v>=0?'8,127,114':'180,83,9'},${.08+.45*Math.abs(v)/textScale})`;b.title=`Đóng góp ${signed(v)}`;b.setAttribute('aria-pressed','false');b.onclick=()=>{if(selectedWords.has(word))selectedWords.delete(word);else selectedWords.add(word);b.setAttribute('aria-pressed',String(selectedWords.has(word)));const rows=[...selectedWords].sort((a,b)=>a.start-b.start);const values=record.labels.map((_,i)=>rows.reduce((sum,w)=>sum+w.values[i],0));inspect({values},rows.length?rows.map(w=>w.text).join(' … '):'Chưa chọn từ');};text.append(b);cursor=word.end;}
      text.append(el('span',chars.slice(cursor).join('')));right.append(text,el('p','Các từ được tính tự động. Bấm nhiều từ để cộng đóng góp của một nhóm. Đổi nhãn ở phía trên để xem bản đồ tương ứng. Độ đậm được chuẩn hóa riêng trong ảnh và chữ.','field-note'));
      grid.append(left,right);body.append(grid,readout);
      const table=el('table',undefined,'relevance-totals'),heading=el('tr');for(const name of ['Thành phần',...record.labels])heading.append(el('th',name));table.append(heading);
      for(const [name,values] of [['Điểm nền',ev.baseline],['Tổng vùng ảnh',ev.image_total],['Tổng từ',ev.text_total],['Phần token chưa gán vào từ',ev.unassigned_text],['Sai số tích phân',ev.residual],[stages?'Tương đồng với điểm neo':'Điểm dự đoán',ev.logits]]){const tr=el('tr');tr.append(el('th',name));values.forEach((value,i)=>tr.append(el('td',valid(i)||name==='Sai số tích phân'?signed(value):'—')));table.append(tr);}
      const wrap=el('div',undefined,'relevance-table-wrap');wrap.append(table);body.append(el('h4','Tổng đóng góp theo từng nhãn'),wrap);
      body.append(el('p','Điểm nền + vùng ảnh + từ + phần chưa gán + sai số = điểm đang giải thích. Sai số được báo riêng, không chia ngược vào vùng ảnh hoặc từ.','field-note'));
      const maxResidual=Math.max(...ev.residual.map(Math.abs));body.append(el('p',`Sai số tuyệt đối lớn nhất: ${maxResidual.toFixed(6)}. Bản đồ cần được đánh giá thêm về độ ổn định. Điểm không phải phần trăm xác suất.`,'field-note'));
      const details=el('details');details.append(el('summary','Phương pháp và đầu vào nền'),el('p',ev.baseline_description),el('p',`${ev.class_steps?.[c]??ev.steps} bước tích phân. Mốc nền là lựa chọn kỹ thuật và có thể ảnh hưởng đến bản đồ.`));body.append(details);
    };picker.onchange=rebuild;rebuild();return root;
  }
  window.EvidenceUI={initEditor,refreshTitle:editor,options,render,cpSpan,measurements,csv};
})();
