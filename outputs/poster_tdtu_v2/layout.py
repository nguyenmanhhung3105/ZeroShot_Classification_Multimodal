from pathlib import Path
base=Path(__file__).resolve().parent.parent/'poster_tdtu_v1'/'build_poster.py'
s=base.read_text()
exec(s.split('rect(0,0,W,H,BG)')[0])
OUT=Path(__file__).resolve().parent
PURPLE='6667A6'; PALE='F0F1E8'; INK='344B61'; MUTED='627388'; TEAL=PURPLE
rect(0,0,W,H,PURPLE)
rect(30,355,1140,1305,'FFFFFF')
txt(60,65,'NGHIÊN CỨU KHOA HỌC SINH VIÊN',30,WHITE,True)
txt(62,101,'Khoa Công nghệ thông tin',23,'E2E2F1')
txt(885,60,'ĐẠI HỌC',19,WHITE);txt(885,89,'TÔN ĐỨC THẮNG',22,WHITE,True)
lines(62,159,['Phân loại nội dung đa phương thức zero-shot','sử dụng mô hình thị giác–ngôn ngữ tiền huấn luyện'],29,WHITE,39,True)
lines(62,253,['SVTH: [Họ tên sinh viên]   ·   MSSV: [Mã số sinh viên]','GVHD: [Học hàm, học vị và họ tên giảng viên]'],22,WHITE,33)
txt(62,321,'Zero-Shot Multi-Modal Content Classification Using Pre-Trained Vision–Language Models',17,'E2E2F1')
rect(998,139,139,145,WHITE);lines(1012,187,['QR BÁO CÁO','Chờ liên kết'],17,INK,30)
def heading(x,y,w,title):
 rect(x,y,w,34,PALE);txt(x+12,y+25,title,21,INK,True)
heading(58,381,520,'GIỚI THIỆU');heading(602,381,540,'TẬP DỮ LIỆU')
lines(70,452,['Nội dung trực tuyến kết hợp hình ảnh và tiêu đề,','trong khi dữ liệu gán nhãn thường tốn chi phí.','Đề tài khai thác MetaCLIP2 đóng băng để phân loại','zero-shot; khảo sát thích nghi không nhãn và','mở rộng few-shot với ít mẫu được gán nhãn.'],21,INK,29)
# Input illustration, explicitly not a real evaluated prediction.
rect(75,611,122,80,'ECF0F6');txt(100,645,'HÌNH ẢNH',18,PURPLE,True);txt(98,674,'+ tiêu đề',18,INK)
txt(212,663,'→',31,PURPLE,True)
rect(253,609,301,37,'E8F2F0');txt(270,636,'Real / Fake',21,INK,True)
rect(253,658,301,37,'F0EBF6');txt(270,685,'Sáu loại nội dung',21,INK,True)
txt(76,728,'Mục tiêu: giảm phụ thuộc vào nhãn huấn luyện.',19,MUTED)
lines(615,453,['Fakeddit · cặp ảnh–tiêu đề và nhãn nội dung.','Tham chiếu: 2.999 mẫu train; đánh giá: 2.997 dev.','Hai task chạy độc lập; thước đo chính: Macro-F1.'],20,INK,29)
labels=[('True','Nội dung thật'),('Satire / Parody','Châm biếm / nhại'),('False Connection','Liên kết sai'),('Imposter Content','Mạo danh'),('Manipulated Content','Bị thao túng'),('Misleading Content','Gây hiểu nhầm')]
for i,(l,v) in enumerate(labels):
 yy=558+i*27
 if i%2==0:rect(613,yy-20,513,27,'F4F6F8')
 txt(624,yy,l,18,INK,True);txt(882,yy,v,18,INK)
txt(615,743,'Test chưa mở; nhãn thật không đi vào bước thích nghi.',17,MUTED)
heading(58,776,1084,'PHƯƠNG PHÁP THỰC HIỆN')
# One method section: list on left and architecture on right.
steps=[('Chuẩn bị dữ liệu',['Kiểm tra cặp ảnh–tiêu đề,','tách train/dev và giữ test đóng.']),('Trích xuất đặc trưng',['Mã hóa ảnh và văn bản bằng','MetaCLIP2 đóng băng.']),('Thiết lập zero-shot',['Mô tả lớp → prototype;','kết hợp điểm ảnh và tiêu đề.']),('Thích nghi không nhãn',['Tạo nhãn giả trên train;','học proxy và tạo memory.']),('Đánh giá và mở rộng',['So sánh baseline; few-shot','được báo cáo riêng ngân sách.'])]
for i,(title,ss) in enumerate(steps):
 yy=842+i*70
 rect(73,yy,30,30,PURPLE);txt(81,yy+23,str(i+1),19,WHITE,True);txt(117,yy+21,title,20,INK,True);lines(117,yy+45,ss,17,MUTED,21)
# Architecture occupying the larger right region.
txt(441,849,'KIẾN TRÚC PHÂN LOẠI ẢNH–TIÊU ĐỀ',20,INK,True)
def box(x,y,w,h,title,subs,fill='F0F1F8'):
 rect(x,y,w,h,fill);txt(x+12,y+27,title,19,PURPLE,True);lines(x+12,y+53,subs,17,INK,23)
box(437,879,184,92,'ĐẦU VÀO',['Ảnh + tiêu đề','Mô tả nhãn lớp'])
txt(632,937,'→',28,PURPLE,True)
box(669,879,205,92,'ENCODER',['Ảnh / văn bản','Đóng băng trọng số'])
txt(887,937,'→',28,PURPLE,True)
box(925,879,195,92,'ĐIỂM GỐC',['Cosine similarity','Fusion 0,75 / 0,25'])
txt(759,1007,'↓',28,PURPLE,True)
box(437,1026,204,117,'TRAIN KHÔNG NHÃN',['2.999 cặp tham chiếu','Prompt → nhãn giả','Không dùng nhãn thật'])
txt(651,1096,'→',28,PURPLE,True)
box(691,1026,207,117,'PROXY + MEMORY',['6 proxy theo lớp','50 cặp / lớp','Trọng số memory: 0,25'])
txt(910,1096,'→',28,PURPLE,True)
box(951,1026,169,117,'DỰ ĐOÁN',['Điểm sáu lớp','Nhãn argmax'])
lines(438,1181,['Nhánh 2-way: scorer riêng + StatA thích nghi theo batch query.','Few-shot: học head từ support có nhãn; là thí nghiệm mở rộng riêng.'],17,MUTED,25)
heading(58,1241,731,'KẾT QUẢ THỰC NGHIỆM');heading(813,1241,329,'KẾT LUẬN')
txt(74,1311,'Macro-F1 trên cùng 2.997 mẫu dev (%)',20,INK,True)
# compact result table as reference poster.
for j,(label,v1,v2) in enumerate([('6-way',a,b),('2-way',c,d)]):
 yy=1356+j*76;txt(74,yy+20,label,20,INK,True)
 rect(169,yy,240,21,'F0F2F6');rect(169,yy,2.4*v1,21,'A7B3C5');txt(424,yy+18,num(v1),18,MUTED)
 rect(169,yy+30,240,21,'F0F2F6');rect(169,yy+30,2.4*v2,21,PURPLE);txt(424,yy+49,num(v2),18,PURPLE,True)
 txt(527,yy+23,'Baseline',17,MUTED);txt(527,yy+49,'Có thích nghi',17,PURPLE,True)
lines(75,1522,['Sáu lớp: +6,78 điểm với proxy + memory không nhãn.','Hai lớp: 60,77 ± 0,57%; 5 seed chia batch StatA.','Few-shot: 76,19 ± 0,78%; 64 nhãn/lớp, 5 support seed,','1.497 dev — chưa kế thừa ứng viên zero-shot mới.'],18,INK,25)
conclusions=[('1',['Thích nghi không nhãn','cải thiện kết quả dev.']),('2',['Zero-shot và few-shot','tách rõ ngân sách nhãn.']),('3',['Chưa xác nhận test độc lập;','chưa chứng minh hiểu sự thật.'])]
for i,(n,ss) in enumerate(conclusions):
 yy=1305+i*82
 rect(824,yy,306,72,'F5F5FA');rect(833,yy+18,28,28,PURPLE);txt(841,yy+39,n,18,WHITE,True);lines(872,yy+29,ss,17,INK,23)
lines(827,1570,['Đã chọn nhiều lần trên dev.','Cần xác nhận sau khi khóa phương án.'],16,MUTED,23)
txt(60,1681,'KHOA CÔNG NGHỆ THÔNG TIN · TRƯỜNG ĐẠI HỌC TÔN ĐỨC THẮNG',17,WHITE,True)
# Reuse exports only; all new layout elements remain editable.
export=s[s.index('svg=[f'):]
exec(export)
print('V2: exactly five section headings; reference layout retained')
