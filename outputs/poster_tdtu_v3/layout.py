from pathlib import Path
s=(Path(__file__).resolve().parent.parent/'poster_tdtu_v1/build_poster.py').read_text()
exec(s.split('rect(0,0,W,H,BG)')[0])
OUT=Path(__file__).resolve().parent
D=json.loads((OUT/'metrics_verified.json').read_text())['metrics']
P='6264A1';INK='253A4C';MUTED='5C6D7C';PALE='F1F1E8';BLUE='267A95';LIGHT='EEF4F7'
def heading(x,y,w,title):
 rect(x,y,w,29,PALE);txt(x+9,y+21,title,18,P,True)
def small(x,y,title,ss,w=160,h=68,fill=LIGHT):
 rect(x,y,w,h,fill);txt(x+10,y+22,title,16,P,True);lines(x+10,y+42,ss,14,INK,19)
def arrow(x,y,d='→'):txt(x,y,d,24,P,True)
def label(x,y,s):txt(x,y,s,15,BLUE,True)
def f(v):return f'{100*v:.2f}'.replace('.',',')
def mf(k):
 v=D[k];return f(v['macro_f1'])+((' ± '+f(v['macro_f1_std'])) if v['macro_f1_std'] is not None else '')
rect(0,0,1200,1698,P);rect(28,290,1144,1370,WHITE)
txt(55,54,'NGHIÊN CỨU KHOA HỌC SINH VIÊN',28,WHITE,True)
txt(56,86,'Khoa Công nghệ thông tin · Đại học Tôn Đức Thắng',19,'E3E3F2')
lines(55,137,['Phân loại nội dung đa phương thức zero-shot','sử dụng mô hình thị giác–ngôn ngữ tiền huấn luyện'],29,WHITE,37,True)
lines(56,217,['SVTH: [Họ tên] · MSSV: [Mã số]','GVHD: [Học hàm, học vị và họ tên]'],19,WHITE,27)
txt(57,270,'Zero-Shot Multi-Modal Content Classification Using Pre-Trained Vision–Language Models',15,'E3E3F2')
rect(1018,121,126,130,WHITE);lines(1030,170,['QR BÁO CÁO','[Chờ URL]'],15,INK,26)
txt(966,55,'TDTU · CNTT',22,WHITE,True)
heading(51,311,521,'GIỚI THIỆU');heading(594,311,552,'TẬP DỮ LIỆU')
lines(61,372,['Nội dung mạng xã hội gồm cả hình ảnh và tiêu đề.','Việc phân loại cần tận dụng hai nguồn thông tin','nhưng dữ liệu gán nhãn tốn chi phí thu thập.'],18,INK,25)
lines(61,458,['Mục tiêu: xây dựng và đánh giá phân loại zero-shot','với MetaCLIP2 đóng băng; khảo sát tham chiếu','không nhãn và mức cải thiện khi có ít nhãn.'],18,INK,25)
rect(64,536,129,43,LIGHT);txt(76,564,'Ảnh + tiêu đề',17,INK,True);arrow(204,568)
rect(244,536,145,43,'EBEDF7');txt(256,564,'VLM đóng băng',17,P,True);arrow(400,568)
lines(438,550,['Real / Fake','hoặc 6 lớp'],16,INK,22)
lines(606,369,['Fakeddit · hai task độc lập: 2-way và 6-way.','Validate: 2.997 cặp (499 Real / 2.498 Fake).','Train tham chiếu: 2.999 cặp; test chưa mở.'],17,INK,25)
labels=['True','Satire / Parody','False Connection','Imposter Content','Manipulated Content','Misleading Content']
counts=[499,500,499,500,500,499]
for i,(name,n) in enumerate(zip(labels,counts)):
 col=i//3;row=i%3;x=607+col*266;yy=462+row*28
 rect(x,yy-20,248,26,'F4F6F8');txt(x+7,yy,name,15,INK);txt(x+214,yy,str(n),15,P,True)
lines(607,558,['Few-shot: 384 support/seed (64/lớp nguồn); thêm','377 nhãn train để chọn cấu hình, không fit head.'],16,INK,23)
heading(51,609,1095,'PHƯƠNG PHÁP THỰC HIỆN')
# Continuous method region with a compact list and a branching architecture.
steps=[('Mã hóa đa phương thức',['Ảnh → image encoder; tiêu đề và','mô tả lớp → text encoder đóng băng.']),('Zero-shot không tham chiếu',['Cosine với prototype mô tả lớp;','fusion điểm ảnh 0,75 / tiêu đề 0,25.']),('Thích nghi không nhãn',['Nhãn giả → proxy, memory, density;','StatA cập nhật theo batch query.']),('Mở rộng few-shot',['Fit head từ support: prior prompt','và shared covariance; không đổi VLM.']),('Đánh giá và giải thích',['Đo metric từng task; kiểm ảnh hưởng','bằng che ảnh / xóa cụm sau dự đoán.'])]
for i,(title,ss) in enumerate(steps):
 yy=667+i*73;rect(62,yy,25,25,P);txt(69,yy+19,str(i+1),16,WHITE,True);txt(99,yy+18,title,17,INK,True);lines(99,yy+41,ss,14,MUTED,20)
label(414,665,'MÃ HÓA DÙNG CHUNG · TRỌNG SỐ BACKBONE GIỮ NGUYÊN')
small(415,680,'Ảnh / tiêu đề',['Mô tả lớp riêng task'],158,65);arrow(582,722)
small(619,680,'MetaCLIP2',['Ảnh v · văn bản t'],166,65);arrow(797,722)
small(835,680,'Prototype lớp',['Cosine → điểm gốc'],291,65)
# Separately identify each regime; no false serial arrows between independent branches.
label(414,774,'A · ZERO-SHOT THÍCH NGHI KHÔNG NHÃN')
small(415,789,'Train reference',['Pseudo-label','Proxy + memory','Refined density'],192,104)
arrow(619,848)
small(656,789,'6-way',['90% refined v2','+ 10% context StatA','Batch: 75 query'],224,104)
small(902,789,'2-way riêng',['Style prompts','StatA · batch 150','Không collapse 6-way'],224,104)
label(414,925,'B · FEW-SHOT · 384 NHÃN SUPPORT / SEED')
small(415,940,'Feature VTR',['v, t, |v−t|, v×t','và cosine(v,t)'],192,84)
arrow(619,992)
small(656,940,'Head học từ support',['Prior từ prompt','+ shared covariance'],224,84)
arrow(890,992)
small(928,940,'Hai classifier',['Head 2-way','Head 6-way'],198,84)
lines(415,1050,['Luồng sau dự đoán: score → review; che ảnh/xóa cụm → chạy lại scorer.','Evidence là pilot, hiện chưa đủ ổn định để xác nhận vùng/cụm giải thích.'],14,MUTED,21)
heading(51,1096,771,'KẾT QUẢ THỰC NGHIỆM');heading(844,1096,302,'KẾT LUẬN')
# Complete metrics table with separate regimes and matched eval set.
txt(62,1149,'Cùng 2.997 mẫu dev · đơn vị % · mean ± SD khi có 5 lượt',15,INK,True)
cols=[62,280,359,477,570,663,742]
for x,t in zip(cols,['Chế độ / phương án','Task','Macro-F1','P macro','R macro','Accuracy','Nhãn fit']):txt(x,1179,t,13,P,True)
rows=[('ZS · prompt fusion','2-way','baseline_2way','0'),('ZS · prompt fusion','6-way','baseline_6way','0'),('ZS thích nghi · style/context','2-way','context_2way','0'),('ZS thích nghi · fusion 90/10','6-way','context_6way','0'),('Few-shot · prior/covariance','2-way','few_2way','384'),('Few-shot · prior/covariance','6-way','few_6way','384')]
for i,(name,task,key,budget) in enumerate(rows):
 yy=1204+i*25
 if i%2==0:rect(59,yy-18,754,25,'F3F5F8')
 vals=[name,task,mf(key),f(D[key]['macro_precision']),f(D[key]['macro_recall']),f(D[key]['accuracy']),budget]
 for x,t in zip(cols,vals):txt(x,yy,t,12.5,INK,key.startswith('context'))
lines(62,1363,['SD của ZS: 5 seed chia batch; SD few-shot: 5 seed chọn support.','384 nhãn fit + 377 nhãn chọn cấu hình; dev được xem nhiều lần.'],12.5,MUTED,18)
# Figure a, component comparison with true zero baseline 0–100.
txt(62,1417,'(a) Đối chứng thành phần · 6-way Macro-F1',14,P,True)
for tick in [0,25,50,75,100]:
 x=228+tick*1.43;rect(x,1432,0.6,117,'DDE3EA');txt(x-7,1570,str(tick),11,MUTED)
for i,(name,key) in enumerate([('Prompt fusion','baseline_6way'),('+ Proxy-memory','zs6_v1'),('+ Refined density','zs6_v2'),('+ Context 10%','context_6way')]):
 yy=1438+i*29;txt(63,yy+14,name,12.5,INK);v=D[key]['macro_f1']*100;rect(228,yy,1.43*v,19,P if i==3 else '9CA3C9');txt(228+1.43*v+7,yy+14,f(D[key]['macro_f1']),12,P,True)
# Figure b mean normalized confusion, not mean-count macro metric.
txt(444,1417,'(b) Nhầm lẫn 6-way · trung bình 5 batch seed',13,P,True)
cm=D['context_6way']['mean_row_normalized_confusion'];ab=['T','S','FC','I','M','ML'];cell=24;xx=501;yy=1441
for j,abv in enumerate(ab):txt(xx+j*cell+5,yy-7,abv,11,MUTED)
for i,row in enumerate(cm):
 txt(xx-24,yy+i*cell+16,ab[i],11,MUTED)
 for j,val in enumerate(row):
  rgb=tuple(round(245+(c-245)*val) for c in (80,86,151));col=''.join(f'{c:02X}' for c in rgb)
  rect(xx+j*cell,yy+i*cell,cell-1,cell-1,col);txt(xx+j*cell+3,yy+i*cell+16,str(round(val*100)),10,WHITE if val>.55 else INK)
lines(446,1601,['Hàng: nhãn thật; cột: dự đoán. Ô: % theo hàng.','T/S/FC/I/M/ML theo thứ tự nhãn ở mục Tập dữ liệu.'],11.5,MUTED,16)
# Conclusions are findings, supported constraints, and a concrete limitation.
con=[('1 · KẾT QUẢ ZERO-SHOT',['6-way: 44,46 → 54,73% Macro-F1.','2-way: 56,64 → 63,97%.','Ứng viên transductive, phụ thuộc','ngữ cảnh batch; chưa thay default.']),('2 · FEW-SHOT & PHÂN TÍCH',['79,46% (2-way), 76,59% (6-way).','Ít nhãn giúp tăng rõ so với ZS;','chuyển cải tiến ZS sang few-shot','chưa tạo mức tăng ổn định.']),('3 · GIỚI HẠN & HƯỚNG TIẾP',['Chọn nhiều lần trên dev; chưa test.','Score thô chưa được hiệu chuẩn.','Evidence pilot còn insufficient.','Khóa cấu hình, kiểm định độc lập.'])]
for i,(title,ss) in enumerate(con):
 yy=1150+i*143;txt(854,yy,title,14,P,True);lines(854,yy+28,ss,13.5,INK,22)
lines(854,1600,['Nguồn: Fakeddit; MetaCLIP2;','InMaP; StatA. Chi tiết và artifact','đối chiếu trong hồ sơ kèm bản nháp.'],11.5,MUTED,17)
txt(56,1682,'KHOA CÔNG NGHỆ THÔNG TIN · TDTU',15,WHITE,True);txt(777,1682,'BẢN RÀ SOÁT 03 · CHƯA CHỐT IN',14,WHITE)
exec(s[s.index('svg=[f'):])
