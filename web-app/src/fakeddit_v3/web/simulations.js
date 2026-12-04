/* Educational fixtures only. No uploads, model calls, query labels or GPU jobs. */
(() => {
  'use strict';
  const names = ['Real', 'Satire/Parody', 'False Connection', 'Imposter', 'Manipulated', 'Misleading'];
  const methods = {};
  window.SimulationRecipes.enrich(methods);
  const cases = {
    subtle: {name: 'Fake khó · sai ngữ cảnh', title: 'Trung tâm thương mại vừa khai trương hôm nay', context: 'Tình huống giả lập dùng ảnh quảng cáo để khẳng định một sự kiện mới.', truth: 5,  flat: [.40,.08,.10,.04,.30,.08]},
    edited: {name: 'Fake rõ · nội dung thao túng', title: 'Ảnh quảng cáo có thêm đối tượng được ghép', context: 'Tình huống điểm giả lập về thao túng; ảnh train gốc không bị sửa.', truth: 4,  flat: [.08,.05,.07,.04,.70,.06]},
    genuine: {name: 'Real · thông tin phù hợp', title: 'Các cửa hàng trên quảng cáo đều mang tên phông chữ', context: 'Ảnh và thông tin phù hợp trong tình huống giả lập.', truth: 0,  flat: [.70,.05,.08,.02,.06,.09]},
    borderline: {name: 'Real khó · nguy cơ báo nhầm', title: 'Tên cửa hàng trong quảng cáo là tên các phông chữ', context: 'Nội dung được quy ước Real để minh họa chi phí của việc hạ ngưỡng.', truth: 0,  flat: [.50,.05,.09,.03,.13,.20]}
  };
  function argmax(scores) { return scores.reduce((best, value, i) => value > scores[best] ? i : best, 0); }
  cases.dataset={name:'Mẫu Fakeddit train · d89ibd',title:'the stores on this mall ad are all font names',context:'Tiêu đề gốc của mẫu train d89ibd.',truth:0,flat:[.70,.05,.08,.02,.06,.09]};
  for(const c of Object.values(cases))c.image='/simulations-sample.jpg';
  const state = Object.fromEntries(Object.keys(methods).map(key => [key, {step: 0, example: 'dataset'}]));
  let active = 'system', ready = false;
  const $ = id => document.getElementById(id);
  const el = (tag, text, cls) => { const n=document.createElement(tag); if (text !== undefined) n.textContent=text; if (cls) n.className=cls; return n; };
  const fmt = value => `${Math.round(value*100)}%`;
  let timer=null;
  let playbackSpeed=1;
  const points=Array.from({length:40},(_,i)=>{
    const k=i<20?0:1,j=i%20,a=j*2.399963,r=Math.sqrt((j+.5)/20);
    return {x:(k?.69:.29)+Math.cos(a)*r*.19,y:(k?.54:.46)+Math.sin(a)*r*.24,k};
  });
  points.push({x:.51,y:.47,k:1});
  const near=points.slice(0,40).map((p,i)=>({i,d:(p.x-.51)**2+(p.y-.47)**2})).sort((a,b)=>a.d-b.d).slice(0,3);
  function stop(){if(timer!==null){clearInterval(timer);timer=null;}if($('sim-play'))$('sim-play').textContent='▶ Chạy mô phỏng';}
  function move(delta){stop();state[active].step=Math.max(0,Math.min(methods[active].steps.length-1,state[active].step+delta));render();}
  function render(){
    const current=state[active],method=methods[active],c=cases[current.example],step=current.step,last=step===method.steps.length-1;
    const caption=[method.steps[step],method.explanations[step]];
    const calculation=window.SimulationRecipes.calculation(method,c,step);
    $('sim-method-title').textContent='Đang mô phỏng: '+method.name;
    const preview=$('sim-input-preview');preview.replaceChildren();preview.dataset.modality=method.modality;
    const thumbnail=el('img');thumbnail.src=c.image;thumbnail.alt='Ảnh bài đăng Fakeddit train d89ibd';thumbnail.width=72;thumbnail.height=88;
    const inputText=el('div','', 'sim-input-copy');inputText.append(el('strong','Ảnh + tiêu đề','sim-input-label'),el('p',c.title),el('span','Bài đăng train d89ibd · điểm và diễn biến là minh họa','sim-input-origin'));
    preview.append(thumbnail,inputText);
    const math=$('sim-calculation');math.replaceChildren(el('strong','Phép tính đang thực hiện'),el('code',calculation.formula),el('p',calculation.numbers),el('output',calculation.result));
    $('sim-method-note').textContent=method.note;
    $('sim-source').textContent='Đối chiếu mã nguồn: '+method.source;
    $('sim-case').value=current.example;
    $('sim-case').disabled=active==='contextual' || active==='system';
    $('sim-stage').textContent=`Bước ${step+1}/${method.steps.length} · ${caption[0]}`;
    $('sim-prev').disabled=step===0;$('sim-next').disabled=last;
    const visual=$('sim-visual');
    visual.replaceChildren(window.MethodStage.draw({host:visual,method:method.kind,recipe:method,calculation,step,c,example:current.example,points,near}));
    const timeline=$('sim-timeline');timeline.replaceChildren();
    method.steps.forEach((label,i)=>{
      const b=el('button',`${String(i+1).padStart(2,'0')} ${label}`);b.type='button';
      b.setAttribute('aria-pressed',String(i===step));b.onclick=()=>{stop();current.step=i;render();};timeline.append(b);
    });
    const explanation=$('sim-explanation');
    explanation.replaceChildren(el('p',caption[1]));
    const output=$('sim-output');output.replaceChildren();
    output.append(el('span',`${step+1} / ${method.steps.length}`,'sim-step-number'),el('p',caption[1]));
    if(last && calculation.p.length){
      const pred=argmax(calculation.p);
      const binary=calculation.p.length===2;
      output.append(el('strong',binary?['Real','Fake'][pred]:names[pred],'sim-output-label'));
      const matches=binary?pred===Number(c.truth!==0):pred===c.truth;
      output.append(el('span',matches?'Khớp nhãn minh họa':'Không khớp nhãn minh họa','sim-outcome'));
    }
  }
  function select(key) {
    stop();active=key;
    const family=methods[active].family;
    for(const button of $('sim-families').children)button.setAttribute('aria-pressed',String(button.dataset.family===family));
    $('sim-tabs').replaceChildren();
    for(const [key,method] of Object.entries(methods).filter(([,m])=>m.family===family)){
      const button=el('button',method.name);button.type='button';button.id=`sim-tab-${key}`;button.dataset.method=key;button.setAttribute('role','tab');button.setAttribute('aria-controls','sim-workspace');button.setAttribute('aria-selected',String(key===active));button.tabIndex=key===active?0:-1;button.onclick=()=>select(key);
      button.onkeydown=event=>{const keys=Object.keys(methods).filter(k=>methods[k].family===family),i=keys.indexOf(active);let next;if(event.key==='ArrowRight')next=keys[(i+1)%keys.length];if(event.key==='ArrowLeft')next=keys[(i+keys.length-1)%keys.length];if(event.key==='Home')next=keys[0];if(event.key==='End')next=keys.at(-1);if(next){event.preventDefault();select(next);document.getElementById(`sim-tab-${next}`)?.focus();}};
      $('sim-tabs').append(button);
    }
    $('sim-workspace')?.setAttribute('aria-labelledby',`sim-tab-${active}`);
    render();
  }
  function init() {
    if(ready) { render(); return; }
    ready=true;
    for(const [key,name] of Object.entries(window.SimulationRecipes.groups).filter(([key])=>Object.values(methods).some(m=>m.family===key))){const b=el('button',name);b.type='button';b.dataset.family=key;b.onclick=()=>select(Object.keys(methods).find(k=>methods[k].family===key));$('sim-families').append(b);}
    const presentation=$('view-simulations');
    $('sim-present').onclick=()=>{
      const on=presentation.classList.toggle('simulation-presenting');
      $('sim-present').textContent=on?'Thoát trình chiếu':'Trình chiếu';
      $('sim-present').setAttribute('aria-pressed',String(on));
    };
    window.addEventListener?.('keydown',event=>{
      if(!presentation.classList.contains('simulation-presenting') || /INPUT|TEXTAREA|SELECT/.test(event.target?.tagName))return;
      if(event.key==='Escape'){$('sim-present').click();return;}
      if(event.key==='ArrowRight'){event.preventDefault();move(1);}
      if(event.key==='ArrowLeft'){event.preventDefault();move(-1);}
      if(event.code==='Space'){event.preventDefault();$('sim-play').click();}
    });
    $('sim-speed').onchange=()=>{
      playbackSpeed=Number($('sim-speed').value);if(timer!==null){stop();$('sim-play').click();}
    };
    for(const [key,c] of Object.entries(cases)) { const option=el('option',c.name);option.value=key;$('sim-case').append(option); }
    $('sim-case').onchange=()=> {stop();state[active].example=$('sim-case').value;state[active].step=0;render();};
    $('sim-prev').onclick=()=>move(-1);
    $('sim-next').onclick=()=>move(1);
    $('sim-restart').onclick=()=>{stop();state[active].step=0;render();};
    $('sim-play').onclick=()=>{
      if(timer!==null){stop();return;}
      if(state[active].step===methods[active].steps.length-1)state[active].step=0;
      render();$('sim-play').textContent='Ⅱ Tạm dừng';
      timer=setInterval(()=>{state[active].step++;render();if(state[active].step===methods[active].steps.length-1)stop();},3200/playbackSpeed);
    };
    let lastWidth=0;
    if(typeof ResizeObserver!=='undefined')new ResizeObserver(()=>{const width=$('sim-visual').getBoundingClientRect().width;if(Math.abs(width-lastWidth)>1){lastWidth=width;render();}}).observe($('sim-visual'));
    window.addEventListener?.('hashchange',()=>{stop();if(presentation.classList.contains('simulation-presenting'))$('sim-present').click();});
    document.addEventListener?.('visibilitychange',()=>{if(document.hidden)stop();});
    select(active);
  }
  window.MethodSimulations={init,argmax,methods,selectMethod:select};
})();
