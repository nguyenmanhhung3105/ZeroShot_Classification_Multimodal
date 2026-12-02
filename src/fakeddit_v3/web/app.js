const $ = id => document.getElementById(id);
let current;
async function request(path, payload) {
  const response = await fetch(path, {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || 'Không thể xử lý yêu cầu');
  return result;
}
function show(record) {
  current=record; $('content').hidden=false;
  const origin=record.metadata.source_execution_mode || record.execution_mode;
  $('message').textContent=origin==='synthetic_demo' ? 'MINH HỌA TỔNG HỢP · Điểm từ mô hình giả chưa huấn luyện, không phải kết quả Fakeddit.' : `Chế độ: ${record.execution_mode}`;
  $('label').textContent=record.predicted_name ? (record.task==='2way' ? record.predicted_name : `${record.predicted_name} · ${record.derived_group}`) : 'Đầu vào không hợp lệ';
  const scores=record.calibrated_scores || record.raw_scores;
  $('score').textContent=scores ? `${(100*Math.max(...scores)).toFixed(1)}%${record.calibration_status==='uncalibrated' ? ' · softmax thô' : ''}` : '—';
  $('states').textContent=`Dự đoán: ${record.prediction_status} · Bằng chứng: ${record.evidence_status} · ${record.calibration_status}`;
  $('reason').textContent=[...record.prediction_reason_codes,...record.evidence_reason_codes].join(' · ');
  const image=record.metadata.display_image;
  $('figure').hidden=!image; $('preview').src=typeof image==='string' && image.startsWith('data:image/png;base64,') ? image : '';
  $('overlay').replaceChildren();
  if (record.evidence_status==='available' && record.metadata.image_size) {
    const [w,h]=record.metadata.image_size; $('overlay').setAttribute('viewBox',`0 0 ${w} ${h}`);
    for (const item of record.evidence.interventions || []) {
      if (item.control || item.kind!=='image' || !record.evidence.selected_pairs.includes(item.pair)) continue;
      const rect=document.createElementNS('http://www.w3.org/2000/svg','rect');
      for (const [k,v] of Object.entries({x:item.x1,y:item.y1,width:item.x2-item.x1,height:item.y2-item.y1,fill:'#bdd97b55',stroke:'#284b24','stroke-width':Math.max(w,h)/160})) rect.setAttribute(k,v);
      $('overlay').append(rect);
    }
  }
  const title=record.metadata.title || ''; const points=Array.from(title);
  const active=(record.evidence_status==='available' ? record.evidence.interventions || [] : []).filter(x=>x.kind==='text' && !x.control && record.evidence.selected_pairs.includes(x.pair));
  $('marked-title').replaceChildren();
  points.forEach((char,i)=>{const node=document.createElement(active.some(s=>i>=s.start&&i<s.end)?'mark':'span');node.textContent=char;$('marked-title').append(node);});
  $('explanation').textContent=record.explanation;
  $('branches').textContent=record.branch_contributions ? `Đóng góp logit ảnh / tiêu đề / quan hệ: ${record.branch_contributions.map(x=>x.toFixed(4)).join(' / ')}` : 'Phương án này không có phân rã ba nhánh.';
  $('details').textContent=JSON.stringify(record,null,2);
}
$('form').addEventListener('submit',async event=>{
  event.preventDefault(); $('run').disabled=true; $('message').textContent='Đang xử lý…';
  try {
    const file=$('image').files[0]; if (!file || file.size>5500000) throw new Error('Cần ảnh nhỏ hơn 5,5 MB.');
    const image=await new Promise((resolve,reject)=>{const reader=new FileReader();reader.onload=()=>resolve(reader.result.split(',')[1]);reader.onerror=reject;reader.readAsDataURL(file);});
    show(await request('/infer',{image,title:$('title').value,language:$('language').value,task:$('task').value,explain:$('explain').checked,spans:JSON.parse($('spans').value)}));
  } catch(error) {$('message').textContent=error.message;} finally {$('run').disabled=false;}
});
$('saved').addEventListener('change',async()=>{try{const file=$('saved').files[0];if(file.size>8000000)throw new Error('JSON quá lớn');show(await request('/replay',JSON.parse(await file.text())));}catch(error){$('message').textContent=error.message;}});
$('download').addEventListener('click',()=>{if(!current)return;const url=URL.createObjectURL(new Blob([JSON.stringify(current,null,2)],{type:'application/json'}));const link=document.createElement('a');link.href=url;link.download='fakeddit-result.json';link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);});
fetch('/status').then(r=>r.json()).then(status=>{$('mode').textContent=`${status.mode} · ${status.regime || 'unknown'}`;for(const option of $('task').options){option.disabled=!(status.tasks || ['6way']).includes(option.value);}if(status.mode==='replay_only'){$('run').disabled=true;$('message').textContent='Chế độ xem lại: mở JSON đã lưu. Chưa nạp mô hình.';}}).catch(()=>{$('mode').textContent='Mất kết nối';});
