from pathlib import Path
from html import escape as esc
from zipfile import ZipFile, ZIP_DEFLATED
import json
import xml.etree.ElementTree as ET

OUT=Path(__file__).resolve().parent
ROOT=OUT.parent.parent
W,H=1200,1698
NAVY='102B46'; INK='17324A'; MUTED='50677B'; TEAL='007F86'; CYAN='53DFD1'; BG='EFF4F7'; WHITE='FFFFFF'; LINE='D8E3EA'; ORANGE='B9751A'
items=[]
def rect(x,y,w,h,fill,stroke=None):items.append(dict(kind='rect',x=x,y=y,w=w,h=h,fill=fill,stroke=stroke))
def txt(x,y,s,size=21,color=INK,bold=False):items.append(dict(kind='text',x=x,y=y,s=s,size=size,color=color,bold=bold))
def lines(x,y,ss,size=21,color=INK,gap=30,bold=False):
 for i,s in enumerate(ss):txt(x,y+i*gap,s,size,color,bold)
def section(x,y,n,title):
 rect(x,y,35,35,TEAL);txt(x+9,y+25,n,21,WHITE,True);txt(x+48,y+26,title,25,INK,True)
def panel(x,y,w,h):rect(x,y,w,h,WHITE)
def node(x,y,w,title,sub):
 rect(x,y,w,82,'E7F4F3');txt(x+15,y+30,title,21,TEAL,True);txt(x+15,y+59,sub,18,MUTED)
def arrow(x,y):txt(x,y,'→',31,TEAL,True)

cfg=json.loads((ROOT/'configs/fakeddit_v3/zero_candidate_v1.json').read_text())
r={x['name']:x for x in cfg['results']}
a=r['6way_main_baseline']['metrics']['macro_f1']*100
b=r['proxy_memory_0.25']['metrics']['macro_f1']*100
c=r['2way_main_baseline']['metrics']['macro_f1']*100
d=r['binary_stata_blend_0.25']['grouping_seed_mean']['macro_f1']*100
def num(v):return f'{v:.2f}'.replace('.',',')
rect(0,0,W,H,BG)
rect(0,0,W,326,NAVY);rect(0,0,13,326,CYAN)
txt(48,48,'DỰ ÁN CÔNG NGHỆ THÔNG TIN  /  2026',20,CYAN,True)
txt(850,42,'ĐẠI HỌC TÔN ĐỨC THẮNG',18,WHITE,True)
txt(850,70,'KHOA CÔNG NGHỆ THÔNG TIN',16,'B5C9D9')
lines(48,112,['Phân loại nội dung ảnh–tiêu đề','bằng mô hình thị giác–ngôn ngữ'],46,WHITE,56,True)
lines(50,215,['Zero-Shot Multi-Modal Content Classification','Using Pre-Trained Vision–Language Models'],21,'B5C9D9',28)
txt(50,286,'SV: [Họ và tên]  ·  MSSV: [Mã số]  ·  GVHD: [Học hàm, họ và tên]',21,WHITE)
rect(48,347,1104,105,TEAL)
txt(70,381,'KẾT QUẢ NỔI BẬT · SÁU LỚP',18,WHITE,True)
txt(70,427,f'+{num(b-a)} điểm Macro-F1',35,WHITE,True)
lines(650,388,['Thích nghi từ 2.999 cặp tham chiếu không nhãn.','Đánh giá trên 2.997 mẫu dev; chưa mở test.'],20,WHITE,30)
panel(48,474,540,216);panel(610,474,542,216)
section(68,494,'1','BÀI TOÁN & MỤC TIÊU')
lines(68,555,['Kết hợp ảnh và tiêu đề để phân loại nội dung.','Zero-shot: không dùng nhãn thật để fit bộ phân loại.','Khảo sát khả năng cải thiện bằng tham chiếu','không nhãn và phần mở rộng few-shot.'],20,gap=29)
section(630,494,'2','DỮ LIỆU & THIẾT LẬP')
lines(630,555,['Fakeddit · MetaCLIP2 Worldwide đóng băng.','Hai task độc lập: Real/Fake và sáu loại nội dung.','Thước đo chính: Macro-F1; đối chiếu cùng tập dev.','Giữ test đóng trong quá trình lựa chọn phương án.'],20,gap=29)
panel(48,712,1104,318);section(68,732,'3','PHƯƠNG PHÁP ZERO-SHOT')
node(70,794,230,'Ảnh + tiêu đề','Hai encoder đóng băng');arrow(310,844)
node(350,794,245,'Mô tả sáu lớp','Tạo điểm và nhãn giả');arrow(607,844)
node(650,794,235,'Proxy + memory','Tham chiếu không nhãn');arrow(897,844)
node(940,794,190,'Phân loại','Điểm theo lớp')
lines(72,916,['Sáu lớp: proxy thích nghi + bộ nhớ 50 cặp/lớp; kết hợp với điểm prompt gốc.','Hai lớp: scorer riêng + StatA không nhãn theo batch; không suy từ argmax sáu lớp.'],20,gap=29)
rect(70,975,1060,34,'F0F5F7');txt(82,999,'Không dùng nhãn thật trong bước thích nghi; cohort tham chiếu được lấy quota theo nhãn từ trước.',17,MUTED)
panel(48,1052,1104,292);section(68,1072,'4','KẾT QUẢ THỰC NGHIỆM');txt(760,1098,'Macro-F1 (%) · dev · cao hơn tốt hơn',18,MUTED)
# Two separately labelled charts, shared absolute scale 0–100.
for x,title,v1,v2,detail in [(70,'SÁU LỚP',a,b,'Proxy + memory · tham chiếu train'),(635,'HAI LỚP',c,d,'Prompt + StatA · batch query')]:
 txt(x,1154,title,21,INK,True)
 for yy,label,v,color in [(1180,'Baseline',v1,'8FA3B5'),(1223,'Cải thiện',v2,TEAL)]:
  txt(x,yy+23,label,19,MUTED);rect(x+115,yy,300,27,'EDF2F5');rect(x+115,yy,3*v,27,color);txt(x+425,yy+23,num(v),23,color,True)
 txt(x,1290,detail,18,MUTED)
 txt(x,1320,'2.997 mẫu dev' if x==70 else '60,77 ± 0,57 qua 5 seed chia batch',18,MUTED)
panel(48,1366,540,186);panel(610,1366,542,186)
section(68,1386,'5','MỞ RỘNG FEW-SHOT')
txt(68,1461,'76,19 ± 0,78%',36,ORANGE,True)
lines(68,1497,['Macro-F1 sáu lớp · 64 mẫu có nhãn/lớp · 5 seed.','1.497 mẫu dev; phương pháp và tập đánh giá riêng.'],18,gap=26)
section(630,1386,'6','KẾT LUẬN & GIỚI HẠN')
lines(630,1447,['Tham chiếu không nhãn giúp tăng Macro-F1 dev.','Chưa chứng minh khả năng xác minh sự thật.','Đã chọn nhiều lần trên dev; cần xác nhận độc lập.','Few-shot chưa kế thừa ứng viên zero-shot mới.'],18,gap=26)
rect(48,1570,1104,84,NAVY)
lines(67,1597,['Nguồn: Fakeddit (Nakamura et al., 2020) · MetaCLIP 2 (Xu et al., 2025) · InMaP (Qian et al., 2023).','BẢN NHÁP 01 · Chờ thông tin tác giả, logo chuẩn, hình demo và liên kết QR. Số liệu: hồ sơ dự án 02/12/2026.'],17,WHITE,26)
txt(48,1680,'THIẾT KẾ A1 DỌC · 594 × 841 mm',14,MUTED)
txt(840,1680,'BẢN DUYỆT NỘI DUNG · CHƯA CHỐT IN',14,MUTED)

svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="1698" viewBox="0 0 {W} {H}">']
for it in items:
 if it['kind']=='rect':svg.append(f'<rect x="{it["x"]}" y="{it["y"]}" width="{it["w"]}" height="{it["h"]}" fill="#{it["fill"]}"/>')
 else:svg.append(f'<text x="{it["x"]}" y="{it["y"]}" font-family="Arial, sans-serif" font-size="{it["size"]}" font-weight="{700 if it["bold"] else 400}" fill="#{it["color"]}">{esc(it["s"])}</text>')
svg.append('</svg>');(OUT/'poster.svg').write_text('\n'.join(svg))
(OUT/'poster.html').write_text('''<!doctype html><html lang="vi"><meta charset="utf-8"><title>Poster TDTU · bản nháp 01</title><style>@page{size:594mm 841mm;margin:0}*{box-sizing:border-box}html,body{margin:0;background:#d8e3ea}svg{display:block;width:100%;height:auto}@media print{html,body{width:594mm;height:841mm;background:white}svg{width:594mm;height:841mm}}</style>'''+''.join(svg))
# Native PowerPoint shapes/text, using the supplied package as a compatible shell.
pns='http://schemas.openxmlformats.org/presentationml/2006/main';ans='http://schemas.openxmlformats.org/drawingml/2006/main'
ET.register_namespace('p',pns);ET.register_namespace('a',ans)
def el(parent,ns,tag,attrs=None):return ET.SubElement(parent,'{'+ns+'}'+tag,attrs or {})
slide=ET.Element('{'+pns+'}sld',{'showMasterSp':'0'});cs=el(slide,pns,'cSld');tree=el(cs,pns,'spTree');nv=el(tree,pns,'nvGrpSpPr');el(nv,pns,'cNvPr',{'id':'1','name':''});el(nv,pns,'cNvGrpSpPr');el(nv,pns,'nvPr');el(tree,pns,'grpSpPr')
SX=21374100/W;SY=30276800/H
for i,it in enumerate(items,2):
 sp=el(tree,pns,'sp');nv=el(sp,pns,'nvSpPr');el(nv,pns,'cNvPr',{'id':str(i),'name':f'Poster {i}'});el(nv,pns,'cNvSpPr',{'txBox':'1'} if it['kind']=='text' else {});el(nv,pns,'nvPr');pr=el(sp,pns,'spPr');xf=el(pr,ans,'xfrm')
 if it['kind']=='rect':x,y,w,h=it['x'],it['y'],it['w'],it['h']
 else:x,y,w,h=it['x'],it['y']-it['size']*.91,W-it['x']-15,it['size']*1.4
 el(xf,ans,'off',{'x':str(round(x*SX)),'y':str(round(y*SY))});el(xf,ans,'ext',{'cx':str(round(w*SX)),'cy':str(round(h*SY))});geom=el(pr,ans,'prstGeom',{'prst':'rect'});el(geom,ans,'avLst')
 if it['kind']=='rect':f=el(pr,ans,'solidFill');el(f,ans,'srgbClr',{'val':it['fill']})
 else:el(pr,ans,'noFill')
 ln=el(pr,ans,'ln');el(ln,ans,'noFill')
 if it['kind']=='text':
  body=el(sp,pns,'txBody');bp=el(body,ans,'bodyPr',{'wrap':'none','lIns':'0','rIns':'0','tIns':'0','bIns':'0','anchor':'t'});el(bp,ans,'noAutofit');el(body,ans,'lstStyle');p=el(body,ans,'p');run=el(p,ans,'r');rp=el(run,ans,'rPr',{'lang':'vi-VN','sz':str(round(it['size']*SX/12700*100)),'b':'1' if it['bold'] else '0'});f=el(rp,ans,'solidFill');el(f,ans,'srgbClr',{'val':it['color']});el(rp,ans,'latin',{'typeface':'Arial'});el(run,ans,'t').text=it['s']
clr=el(slide,pns,'clrMapOvr');el(clr,ans,'masterClrMapping')
source=Path('/Users/hung/Downloads/Mẫu_poster dự án CNTT.pptx')
with ZipFile(source) as zin,ZipFile(OUT/'poster_editable.pptx','w',ZIP_DEFLATED) as zout:
 for info in zin.infolist():
  if info.filename=='ppt/slides/slide1.xml':data=ET.tostring(slide,encoding='utf-8',xml_declaration=True)
  elif info.filename.startswith('docProps/thumbnail'):continue
  else:data=zin.read(info.filename)
  zout.writestr(info,data)
(OUT/'design_elements.json').write_text(json.dumps(items,ensure_ascii=False,indent=2))
print('Created SVG, HTML and editable PPTX;',len(items),'elements')
