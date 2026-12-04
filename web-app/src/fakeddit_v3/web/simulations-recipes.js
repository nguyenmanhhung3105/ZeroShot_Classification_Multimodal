/* Only pipelines implemented in this project; fixture scores never run inference. */
(() => {
  'use strict';
  const softmax=values=>{const e=values.map(x=>Math.exp(x-Math.max(...values)));const sum=e.reduce((a,b)=>a+b);return e.map(x=>x/sum);};
  const unit=values=>{const norm=Math.hypot(...values);return values.map(x=>x/norm);};
  const groups={system:'Tổng quan dự án',zero:'Zero-shot',adaptation:'Contextual zero-shot',fewshot:'Few-shot'};
  function enrich(methods){
    // Reserve the first slot for the project overview before the detailed methods.
    methods.system=null;
    Object.assign(methods,{
      zero:{name:'Zero-shot · ảnh và tiêu đề',family:'zero',kind:'blend',modality:'image_title',catalogId:'clip_image_title',signature:'0,75 điểm ảnh + 0,25 điểm tiêu đề',
        source:'zero_demo.py · FrozenPromptHead',note:'MetaCLIP2 đóng băng; prototype mô tả lớp và fusion logit cố định. Không học classifier/gate bằng nhãn. Demo worker hỗ trợ hai task độc lập.',
        steps:['Ảnh và tiêu đề','Embedding đóng băng','Prototype mô tả lớp','Cosine hai nhánh','Fusion cố định','Nhãn trực tiếp'],
        explanations:['Nhận ảnh và tiêu đề gốc của cùng bài đăng.','Mã hóa ảnh và tiêu đề thành vector đơn vị bằng MetaCLIP2; không cập nhật encoder.','Text encoder mã hóa mô tả lớp; trung bình và chuẩn hóa thành prototype.','Ảnh và tiêu đề được so với prototype riêng của từng nhánh.','Gộp logit 0,75 ảnh + 0,25 tiêu đề, rồi mới tính softmax.','Task 2-way dùng hai anchors/logit riêng. Task 6-way chọn trực tiếp trong sáu lớp.']},
      contextual:{name:'Contextual zero-shot · ảnh–tiêu đề',family:'adaptation',kind:'stata',modality:'image_title',catalogId:'contextual',
        source:'zero_context.py · ContextualZeroHead',note:'Pipeline nghiên cứu dùng đặc trưng ảnh–tiêu đề, prior và batch query không nhãn. Có trong dự án; chưa được phục vụ bởi worker native hiện tại. Các điểm/chấm dưới đây chỉ minh họa cơ chế.',
        steps:['Nhóm bài đăng','Embedding ảnh–tiêu đề','Prior theo task','Ngữ cảnh nhóm','Posterior StatA','Fusion theo cấu hình','Nhãn trực tiếp'],
        explanations:['Nhận query cùng nhóm ngữ cảnh không nhãn; không truyền ground truth vào scorer.','q = [√0,75 v; √0,25 t], kết hợp hai embedding đóng băng.','Task 2-way dùng prompt prior; task 6-way dùng nhánh prior theo cấu hình.','Ngữ cảnh được hình thành từ nhóm query; kết quả phụ thuộc grouping seed và batch.','StatA cập nhật posterior từ prior và thống kê nhóm; không fit classifier từ nhãn query.','Nếu có fusion_head, gộp nhánh cơ sở và posterior theo context_weight đã khóa.','Chọn lớp trong hai hoặc sáu đầu ra theo task. Đổi context có thể làm thay đổi điểm.']},
      few:{name:'Few-shot · prior và shared covariance',family:'fewshot',kind:'flat',modality:'image_title',catalogId:'fewshot_flat',
        source:'block_heads.py · semantic covariance / head export',note:'Học head trên support có nhãn; encoder đóng băng. Prior từ prompt và shared covariance được gộp thành affine head. Không có gate định tuyến hai tầng.',
        steps:['Support và bài đăng','Feature ảnh–tiêu đề–quan hệ','Head đã học','Logit theo lớp','Hiệu chuẩn và nhãn'],
        explanations:['Head được học trước từ support train; bài đăng mới không mang nhãn vào predict.','Feature gồm v, t và các block quan hệ như |v−t|, v⊙t, cosine; scaling được fit trên support.','Estimator có prior prompt và estimator shared covariance được phối hợp theo recipe đã khóa.','Fold scaling/coefficient thành một affine head z = W*h + b; có thể xuất dưới dạng ba nhánh tương đương.','Temperature/threshold phải thuộc đúng classifier. Task được dự đoán trực tiếp; trạng thái bằng chứng được đo riêng. Bundle demo hiện chỉ hỗ trợ sáu lớp.']}
    });
    methods.system={name:'Tổng quan mô hình dự án',family:'system',kind:'system',modality:'image_title',catalogId:'system',source:'zero_demo.py · zero_context.py · block_heads.py',note:'Ba phương pháp dùng chung encoder đóng băng: zero-shot cố định, contextual zero-shot và few-shot. Mỗi task dùng classifier riêng; trạng thái bằng chứng được đánh giá độc lập.',
      steps:['Ảnh và tiêu đề','Embedding đóng băng','Chọn phương pháp','Logit theo task','Hiệu chuẩn phù hợp','Nhãn và bằng chứng'],
      explanations:[
        'Ảnh và tiêu đề gốc của cùng bài đăng là hai đầu vào độc lập.',
        'Hai encoder đóng băng đưa dữ liệu vào không gian biểu diễn chung.',
        'Zero-shot cố định dùng prototype; contextual dùng thêm query không nhãn; few-shot dùng head đã học từ support.',
        'Mỗi hướng chấm điểm bằng phương pháp riêng, với classifier riêng cho từng task.',
        'Temperature và chính sách review phải đi cùng classifier đã đánh giá.',
        'Chọn nhãn trong hai hoặc sáu lớp; trạng thái bằng chứng được đánh giá riêng.'
      ]};
    return methods;
  }
  function calculation(recipe,c,step){
    if(recipe.kind==='system')return {p:[],formula:[
      'Ảnh I + tiêu đề gốc → tiền xử lý riêng cho hai nguồn',
      'v = unit(fI(I)); t = unit(fT(title)); encoder đóng băng',
      'Chọn zero-shot cố định / contextual / head few-shot',
      'classifier(task) → z ∈ ℝ² hoặc z ∈ ℝ⁶',
      'z → temperature/policy của đúng classifier',
      'argmax(score) → nhãn; bằng chứng được đo riêng'
    ][step],numbers:recipe.explanations[step],result:'Mô phỏng cấu trúc mô hình; không thực thi inference.'};
    let p,formula,numbers,result;
    if(recipe.kind==='blend'){
      const image=[.72,.28],title=[.28,.72];const z=image.map((x,i)=>.75*x+.25*title[i]);p=softmax(z);
      formula='z = 0,75 × cosine_ảnh + 0,25 × cosine_tiêu_đề; p = softmax(z)';
      numbers=`s_ảnh = [0,72; 0,28]; s_chữ = [0,28; 0,72] → z = [${z.map(x=>x.toFixed(2)).join('; ')}]`;
      result=`Real ${(p[0]*100).toFixed(1)}% · Fake ${(p[1]*100).toFixed(1)}% · softmax thô`;
    }else if(recipe.kind==='stata'){
      p=step>=4?[.35,.65]:[.52,.48];
      formula=step===1?'q = [√0,75 v; √0,25 t]':step>=5?'p = (1 − w)p_base + w p_context':'p_context = StatA(q, anchors, class_prior, grouping_seed)';
      numbers='Ví dụ 41 query không nhãn trong sơ đồ; đây không phải batch_size cấu hình thực nghiệm.';
      result=`Điểm minh họa: Real ${(p[0]*100).toFixed(0)}% · Fake ${(p[1]*100).toFixed(0)}%`;
    }else{
      p=c.flat;
      formula=step===2?'W* = (1 − λ)W_prior + λ s W_cov; b* tương ứng':'z = W*h + b; p = softmax(z / T)';
      numbers='Feature/scaling, hệ số phối hợp và T lấy từ artifact đã fit; không chọn lại bằng nhãn đầu vào.';
      result='Sáu điểm minh họa: '+p.map(x=>(x*100).toFixed(0)+'%').join(' · ');
    }
    if(step===0){formula='Ảnh I + tiêu đề t → bộ mã hóa đóng băng';numbers='Ảnh và văn bản của cùng bài đăng';result='Chưa thực hiện suy luận trên ảnh này';}
    if(step===1 && recipe.kind!=='stata'){formula=recipe.kind==='flat'?'h = [v; t; |v−t|; v⊙t; v·t]':'v = unit(fI(I)); t = unit(fT(title))';numbers='Ví dụ unit([3;4]) = [0,6;0,8]';result='Embedding được giữ nguyên trong quá trình phân loại';}
    if(step===1&&recipe.kind==='flat')numbers='v,t ∈ ℝ^d; h ∈ ℝ^(4d+1). Scaling của h chỉ được fit trên support.';
    if(recipe.kind==='blend'&&step===2){formula='a_c = unit(mean(unit(TextEncoder(prompt_c))))';numbers='Tạo prototype cho từng lớp, riêng cho nhánh ảnh và nhánh tiêu đề; dùng bộ prototype của task đã chọn.';result='Prototype không học bằng nhãn của query';}
    if(recipe.kind==='blend'&&step===3){formula='sI,c = v · aI,c; sT,c = t · aT,c';numbers='sI = [0,72; 0,28]; sT = [0,28; 0,72] trong ví dụ hai lớp.';result='Hai vector điểm cosine; chưa gộp xác suất';}
    if(recipe.kind==='blend'&&step===5){formula='ŷ = argmax_c softmax(0,75 sI + 0,25 sT)_c';numbers='2-way dùng hai logit trực tiếp; 6-way dùng sáu logit riêng. Ví dụ này đang minh họa hai lớp.';}
    if(recipe.kind==='stata'&&step===2){formula='2-way: prior = softmax(100 qAᵀ); 6-way: prior = prior_head(v,t)';numbers='Anchors, prior và số lớp phải thuộc cùng task; không dùng ground truth của query.';result='Prior đầu vào cho StatA';}
    if(recipe.kind==='stata'&&step===3){formula='groups = group(query_embeddings, grouping_seed, batch_size)';numbers='41 điểm chỉ minh họa; kích thước nhóm và seed thực tế lấy từ cấu hình đã khóa.';result='Nhóm ngữ cảnh không nhãn; embedding giữ nguyên';}
    if(recipe.kind==='flat'&&step===2){numbers='Fit W_prior từ prompt prior + support; fit W_cov từ trung bình lớp và covariance có shrinkage trên cùng support.';result='Phối hợp estimator theo recipe; không fit lại bằng query';}
    if(recipe.kind==='flat'&&step===3){numbers='Fold scaling support và hệ số phối hợp vào W*, b*; tính đồng thời sáu logit cho bài đăng mới.';result='Sáu logit cạnh tranh trực tiếp; không có gate định tuyến';}
    if(recipe.kind==='flat'&&step===4){formula='p = softmax(z / T); ŷ = argmax_c p_c';numbers='T và chính sách review thuộc đúng classifier. Bundle demo hiện hỗ trợ 6-way; nhãn và bằng chứng là hai trạng thái riêng.';}
    return {formula,numbers,result,p};
  }
  window.SimulationRecipes={enrich,calculation,softmax,unit,groups};
})();
