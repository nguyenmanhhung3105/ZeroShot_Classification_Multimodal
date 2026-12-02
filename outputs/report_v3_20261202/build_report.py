from pathlib import Path
import json,re
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'reports/52300102_52300107_DACNTT_V3_20261202';D=json.loads((Path(__file__).parent/'metrics.json').read_text())
def rec(name,task):return next(r for r in D['records'] if r['name']==name and r['task']==task)
def number(x):return f'{100*x:.2f}'.replace('.',',')
def value(r,k='macro_f1',std=False):
 v=number(r[k]);e=r.get(k+'_std');return ('$'+v+r'\pm'+number(e)+'$') if std and e and r['runs']>1 else v
def table(caption,label,header,rows,spec='@{}Lrrr@{}'):
 return '\n'+r'\begin{table}[H]\centering\BodyFont'+'\n'+r'\caption{'+caption+'}\n'+r'\label{'+label+'}\n'+r'\begin{tabularx}{\linewidth}{'+spec+'}\n'+r'\toprule'+'\n'+header+r'\\\midrule'+'\n'+'\n'.join(' & '.join(row)+r'\\' for row in rows)+'\n'+r'\bottomrule'+'\n'+r'\end{tabularx}\end{table}'+'\n'
def figure(name,caption,label,width=r'\linewidth'):
 return '\n'+r'\begin{figure}[H]\centering'+'\n'+r'\includegraphics[width='+width+']{'+name+'}\n'+r'\caption{'+caption+'}\n'+r'\label{'+label+'}\n'+r'\end{figure}'+'\n'
old=(ROOT/'archive/legacy_v2_20261129/report/main.tex').read_text();preamble=old[:old.index(r'\hypersetup{pageanchor=true}')]
preamble=preamble.replace('% Ví dụ thực nghiệm lấy từ prediction đã lưu; đổi ảnh cần đối chiếu lại ID và nhãn.','% Bản mới: nội dung và số liệu theo mã hiện tại, chốt bằng chứng ngày 02/12/2026.\n% Bản cũ trong archive/legacy_v2_20261129/report được giữ nguyên.')
preamble=preamble.replace('ngày 16 tháng 11 năm 2026','ngày 02 tháng 12 năm 2026')
preamble=preamble.replace(r'\renewcommand{\arraystretch}{1.15}',r'\renewcommand{\arraystretch}{1.23}').replace(r'\setlength{\tabcolsep}{4pt}',r'\setlength{\tabcolsep}{5pt}\setlength{\extrarowheight}{1pt}')
# Allow booktabs white space; no vertical rules or smaller fonts in result tables.
body=r'''
\hypersetup{pageanchor=true}
\pagenumbering{roman}
\DauTrangDau{LỜI CẢM ƠN}
Trân trọng ghi nhận sự hướng dẫn của TS. Lương Thị Ngọc Khánh trong quá trình thực hiện đề tài. Các công bố và mã nguồn của cộng đồng nghiên cứu thị giác--ngôn ngữ cung cấp cơ sở cho việc xây dựng đối chứng, lựa chọn giao thức đánh giá và phân tích kết quả.

\SummaryHeading{\TenDeTai}{TÓM TẮT}
Báo cáo nghiên cứu phân loại ảnh kèm tiêu đề trên Fakeddit bằng MetaCLIP2 Worldwide đóng băng. Hai nhiệm vụ được xây dựng độc lập: phân biệt Real/Fake và phân loại sáu lớp. Các đối chứng gồm CLIP theo tên lớp, DCLIP theo mô tả, WaffleCLIP và các cách kết hợp prototype với tiêu đề. Phương pháp triển khai khai thác biểu diễn cặp ảnh--tiêu đề, bộ nhớ tham chiếu được gán nhãn giả, proxy lớp và thích nghi StatA theo nhóm query. Trên 2.997 mẫu validate, đối chứng prompt cố định đạt Macro-F1 56,64\% ở hai lớp và 44,46\% ở sáu lớp. Style Prompt--StatA đạt $63,97\pm0,33$\% ở hai lớp. Reference-Prior Context Fusion đạt $54,73\pm0,06$\% ở sáu lớp, trong khi sử dụng toàn bộ đầu ra contextual đạt $58,17\pm0,16$\% với đánh đổi Recall lớn hơn. Phần mở rộng few-shot sử dụng 384 mẫu support mỗi seed và 377 mẫu train riêng để chọn cấu hình, đạt Macro-F1 $79,46\pm0,99$\% và $76,59\pm0,66$\% tương ứng. Phân tích tập trung vào đóng góp của từng thành phần, độ nhạy theo tập tham chiếu và lỗi theo lớp. Các kết quả được diễn giải trong phạm vi đánh giá phát triển trên tập validate đã sử dụng để lựa chọn phương án.

\SummaryHeading{Zero-Shot Multi-Modal Content Classification Using Pre-Trained Vision--Language Models}{ABSTRACT}
This report studies image--title classification on Fakeddit with a frozen MetaCLIP2 Worldwide encoder. Binary Real/Fake classification and six-class classification are evaluated as separate tasks. Baselines include class-name CLIP, description-based classification, WaffleCLIP, and image--title prototype fusion. The implemented approach combines paired representations, pseudo-labeled reference memory, class proxies, and batch-context StatA adaptation. On 2,997 validation samples, the fixed-prompt baseline obtains 56.64\% binary and 44.46\% six-class Macro-F1. Style Prompt--StatA reaches $63.97\pm0.33$\% binary Macro-F1. Reference-Prior Context Fusion reaches $54.73\pm0.06$\% six-class Macro-F1; the full contextual branch reaches $58.17\pm0.16$\% with larger class-recall trade-offs. A supervised extension uses 384 support samples per seed and 377 separate training samples for configuration selection, achieving $79.46\pm0.99$\% and $76.59\pm0.66$\% Macro-F1. Comparisons distinguish prompt variation, query grouping, and support sampling. Findings concern the validation cohort used during method development; changes in classification quality are assessed separately from the interpretation of model scores.

\clearpage\tableofcontents
\clearpage\phantomsection\addcontentsline{toc}{section}{DANH MỤC HÌNH VẼ}\listoffigures
\clearpage\phantomsection\addcontentsline{toc}{section}{DANH MỤC BẢNG BIỂU}\listoftables
\DauTrangDau{DANH MỤC CÁC CHỮ VIẾT TẮT}
\noindent\begin{tabularx}{\linewidth}{@{}p{.20\linewidth}L@{}}\toprule
VLM & Vision--Language Model; mô hình thị giác--ngôn ngữ\\
CLIP & Contrastive Language--Image Pre-training\\
ViT & Vision Transformer\\
DCLIP & Classification by Description; phân loại bằng mô tả lớp\\
StatA & Statistical Anchor; neo thống kê trong thích nghi không nhãn\\
VT & Visual--Text; đặc trưng ảnh và tiêu đề\\
VTR & Visual--Text--Relation; ảnh, tiêu đề và đặc trưng tương tác\\
BA & Balanced Accuracy; trung bình Recall theo lớp\\
Support & Tập mẫu train có nhãn dùng học head\\
Query & Mẫu cần phân loại\\
Reference & Tập mẫu tham chiếu dùng trong thích nghi\\
Prototype & Vector đại diện lớp từ prompt\\
Proxy & Vector đại diện lớp được điều chỉnh từ nhãn giả\\\bottomrule
\end{tabularx}
\clearpage\pagenumbering{arabic}

% ============================================================================
% CHƯƠNG 1: BÀI TOÁN, PHẠM VI VÀ ĐÓNG GÓP
% ============================================================================
\Chapter{MỞ ĐẦU VÀ TỔNG QUAN}
\subsection{Bối cảnh nghiên cứu}
Bài đăng trực tuyến thường kết hợp ảnh với tiêu đề ngắn. Hai thành phần có thể bổ sung thông tin, nhưng nhãn nội dung không chỉ phụ thuộc vật thể xuất hiện trong ảnh. Việc phân biệt một ảnh đã chỉnh sửa với một liên kết sai giữa ảnh và tiêu đề đòi hỏi các tín hiệu khác nhau. Đây là bài toán thích hợp để khảo sát khả năng chuyển giao của mô hình thị giác--ngôn ngữ, đồng thời kiểm tra giới hạn của phép gộp điểm tương đồng.

CLIP biểu diễn ảnh và văn bản trong không gian chung, cho phép phân loại bằng cách so ảnh với prompt mô tả lớp \cite{clip}. DCLIP bổ sung mô tả đặc trưng; WaffleCLIP sử dụng các biến thể prompt ngẫu nhiên \cite{dclip,waffle}. Thực nghiệm kiểm tra khả năng chuyển các cách tạo prototype này sang hệ nhãn nội dung Fakeddit, đồng thời tách đóng góp của prototype, tiêu đề và thích nghi bằng dữ liệu không nhãn.

\subsection{Mục tiêu và phạm vi}
Mục tiêu là xây dựng và đánh giá quy trình phân loại nội dung dựa trên VLM tiền huấn luyện, với zero-shot là hướng chính và few-shot là phần mở rộng có giám sát. Hai nhiệm vụ được tách rõ: head hai lớp nhận nhãn Real/Fake trực tiếp; head sáu lớp nhận sáu nhãn Fakeddit. Kết quả nhị phân không được thay bằng phép suy từ nhãn sáu lớp.

Hai kiểu đầu vào là chỉ ảnh và ảnh kèm tiêu đề gốc. Đối chứng chỉ ảnh phục vụ phân tích prototype; phương pháp đa phương thức sử dụng cả ảnh lẫn tiêu đề. Prompt tên lớp là cấu hình của bộ phân loại, khác với tiêu đề mẫu. Vì vậy, text encoder vẫn tham gia tạo prototype trong chế độ chỉ ảnh.

Nghiên cứu sử dụng MetaCLIP2 Worldwide ViT-H/14 đóng băng \cite{metaclip}. Các nhóm phương pháp khác nhau ở cách xây prototype, nguồn tham chiếu, bước thích nghi và việc sử dụng nhãn train. Việc lựa chọn trên validate được công bố như một phần của quá trình phát triển, thay vì coi mọi cấu hình đã khảo sát là phép xác nhận độc lập.

\subsection{Các đóng góp thực nghiệm}
Báo cáo trình bày ba kết quả triển khai. Thứ nhất, các ý tưởng CLIP, DCLIP và WaffleCLIP được chuyển sang cùng backbone, hệ nhãn và tập mẫu để phân tích tác động của prototype. Thứ hai, biểu diễn cặp ảnh--tiêu đề được kết hợp với proxy, bộ nhớ nhãn giả và StatA theo nhóm query; hai nhiệm vụ có prior và cấu hình thích nghi riêng. Thứ ba, head Semantic--Covariance cung cấp đối chứng few-shot với ngân sách support và tập chọn cấu hình tách biệt.

Các phân tích kèm theo gồm ma trận nhầm lẫn, Recall theo lớp, độ nhạy đối với tập tham chiếu và so sánh cùng ngân sách nhãn. Hệ thống lưu dự đoán, cấu hình và nhận dạng tập mẫu, cho phép tính lại metric mà không suy luận backbone lần nữa.

\subsection{Tổ chức báo cáo}
Chương 2 trình bày cơ sở biểu diễn, prompt và thích nghi. Chương 3 mô tả các phương pháp triển khai cùng nguồn thông tin mà mỗi phương pháp sử dụng. Chương 4 xác định dữ liệu, cấu hình và quy tắc so sánh. Chương 5 phân tích kết quả. Chương 6 tổng hợp các kết luận được hỗ trợ bởi thực nghiệm.

% ============================================================================
% CHƯƠNG 2: CƠ SỞ LÝ THUYẾT VÀ NGHIÊN CỨU LIÊN QUAN
% ============================================================================
\Chapter{CƠ SỞ LÝ THUYẾT VÀ NGHIÊN CỨU LIÊN QUAN}
\subsection{Biểu diễn thị giác--ngôn ngữ}
Với ảnh $I$ và tiêu đề $t$, hai bộ mã hóa tạo vector chuẩn hóa
\begin{equation}
v=\frac{f_I(I)}{\|f_I(I)\|_2},\qquad u=\frac{f_T(t)}{\|f_T(t)\|_2}.
\end{equation}
Độ tương đồng cosine giữa hai vector chuẩn hóa bằng tích vô hướng. Trong CLIP, tiền huấn luyện tương phản đưa các cặp ảnh--văn bản tương ứng đến gần nhau. Khi chuyển sang phân loại, văn bản mô tả nhãn được dùng làm điểm tham chiếu \cite{clip}.
'''
body+=figure('clip_overview.png','Tiền huấn luyện CLIP và phân loại zero-shot','fig:clip')
body+=r'''Hình~\ref{fig:clip} phân biệt tiền huấn luyện trên các cặp ảnh--văn bản với suy luận zero-shot bằng prompt lớp. Trục ảnh và trục văn bản tạo ma trận tương đồng; ở bước phân loại, lớp có điểm phù hợp cao nhất được chọn. Các phép đo trong báo cáo sử dụng trọng số tiền huấn luyện cố định.

ViT chia ảnh thành patch, chiếu patch sang vector và kết hợp thông tin vị trí trước khi xử lý bằng Transformer Encoder \cite{vit}. MetaCLIP2 mở rộng công thức huấn luyện CLIP sang dữ liệu web nhiều ngôn ngữ; trong đề tài, checkpoint Worldwide cung cấp biểu diễn ảnh và tiêu đề, còn bộ ra quyết định được xây dựng riêng \cite{metaclip}.
'''
body+=figure('vit_overview.png','Kiến trúc Vision Transformer','fig:vit')
body+=r'''Trong Hình~\ref{fig:vit}, các patch tạo thành chuỗi đầu vào; khối bên phải thể hiện attention và MLP của encoder. Head phân loại có giám sát trong hình thuộc kiến trúc ViT gốc. Các phương pháp của đề tài sử dụng embedding của VLM thay cho việc dùng trực tiếp head này.

\subsection{CLIP, DCLIP và WaffleCLIP}
Với tập prompt $\mathcal P_c$ của lớp $c$, prototype chuẩn hóa được tính bởi
\begin{equation}
a_c=\unit\left(\frac{1}{|\mathcal P_c|}\sum_{p\in\mathcal P_c}\unit(f_T(p))\right).
\end{equation}
CLIP theo tên lớp sử dụng prompt gọi tên nhãn. DCLIP thay một tên gọi ngắn bằng nhiều mô tả đặc trưng, rồi tổng hợp điểm phù hợp \cite{dclip}. Trong chuyển thể Fakeddit, descriptor được viết theo taxonomy của dữ liệu; các descriptor này không phải đầu ra GPT-3 nguyên bản của bài báo.
'''
body+=figure('dclip_descriptors.png','Biểu diễn lớp bằng tên gọi và mô tả','fig:dclip',r'.76\linewidth')
body+=r'''Hình~\ref{fig:dclip} minh họa việc thay điểm tham chiếu tên lớp bằng tập mô tả chi tiết. Cách tổng hợp và chuẩn hóa prototype có thể thay đổi thứ hạng lớp, nên hiệu quả của descriptor được đánh giá cùng một quy tắc đọc điểm.

WaffleCLIP tạo các biến thể tên lớp bằng từ và ký tự ngẫu nhiên, sau đó tổng hợp biểu diễn để phân loại \cite{waffle}. Đây là đối chứng giúp phân biệt lợi ích của ngữ nghĩa mô tả với lợi ích do tổng hợp nhiều prompt. Phương pháp gốc còn khảo sát khái niệm khái quát; trong các bảng Fakeddit, tên phương án luôn gắn với cách tạo prototype thực sự được chạy.
'''
body+=figure('waffleclip_overview.png','Tạo và tổng hợp prompt trong WaffleCLIP','fig:waffle')
body+=r'''Hình~\ref{fig:waffle} thể hiện các prompt biến thể đi qua cùng text encoder và đóng góp vào biểu diễn lớp. Các ảnh minh họa CLIP, DCLIP và WaffleCLIP được kế thừa từ nghiên cứu gốc; cấu hình đối chứng Fakeddit được mô tả riêng ở Chương 3 và Chương 4.

\subsection{Proxy và tham chiếu không nhãn}
Prototype văn bản là đại diện lớp từ mô tả. Proxy là đại diện được điều chỉnh trong không gian đặc trưng từ các gán lớp giả. InMaP khai thác dữ liệu không nhãn để học proxy thị giác với sự hỗ trợ của text proxy \cite{inmap}. Phương pháp triển khai trong báo cáo chuyển thể ý tưởng này sang biểu diễn cặp ảnh--tiêu đề và kết hợp bộ nhớ tham chiếu. Nhãn giả được tạo từ điểm mô hình; nhãn giả sai có thể làm sai lệch proxy hoặc bộ nhớ.

Cần phân biệt hai nguồn thích nghi. Tham chiếu train không nhãn tạo trạng thái dùng lại khi dự đoán từng query. Ngược lại, thích nghi transductive sử dụng các query trong cùng nhóm để cập nhật phân phối lớp; một query có thể đổi kết quả khi các query còn lại thay đổi.

\subsection{Neo thống kê của StatA}
StatA biểu diễn phân bố đặc trưng mỗi lớp bằng Gaussian và điều chuẩn các tham số về một neo từ tri thức văn bản \cite{stata}. Khi số mẫu được gán vào lớp nhỏ, neo có vai trò lớn hơn trong bước cập nhật. Phân phối gán lớp kết hợp likelihood, prior và liên kết láng giềng trong nhóm.
'''
body+=figure('stata_realistic_batch_original.png','Nhóm query có số lớp xuất hiện hạn chế','fig:stata')
body+=r'''Trong Hình~\ref{fig:stata}, đường bao đen đánh dấu một nhóm ảnh; màu viền ứng với lớp trong chú giải. Nhóm chỉ chứa AnnualCrop, River và Highway, trong khi danh mục còn có Residential và HerbaceousVegetation. Khi một lớp không có mẫu hoặc chỉ có ít mẫu, thống kê từ nhóm hiện tại khó đại diện cho lớp đó. Hình minh họa bối cảnh trong nghiên cứu StatA; cơ chế triển khai của đề tài được cụ thể hóa ở Mục~\ref{sec:context-method}.

\subsection{Các chỉ số đánh giá}
Với lớp $c$, $TP_c$ đếm dự đoán đúng lớp $c$, $FP_c$ đếm mẫu thuộc lớp khác bị dự đoán thành $c$, còn $FN_c$ đếm mẫu thuộc $c$ bị nhận sang lớp khác. Các chỉ số theo lớp là
\begin{equation}
P_c=\frac{TP_c}{TP_c+FP_c},\quad R_c=\frac{TP_c}{TP_c+FN_c},\quad
F1_c=\frac{2TP_c}{2TP_c+FP_c+FN_c}.
\end{equation}
Với $N$ mẫu và $C$ lớp,
\begin{equation}
\mathrm{Acc}=\frac{\#\{i:\hat y_i=y_i\}}{N},\qquad
\mathrm{Macro\!\mbox{-}\!F1}=\frac1C\sum_c F1_c,\qquad
\mathrm{BA}=\frac1C\sum_c R_c.
\end{equation}
Mẫu số bằng 0 được quy ước cho kết quả 0. Accuracy cho biết tỷ lệ đúng trên toàn tập. Macro-F1 cho các lớp cùng trọng số nhưng xét cả Precision và Recall; BA chỉ trung bình Recall. Trong binary, Recall Real thấp tương ứng với báo nhầm nội dung Real thành Fake; Recall Fake thấp tương ứng với bỏ sót Fake. Hai nhóm lỗi được đọc cùng nhau, đặc biệt khi số Real và Fake chênh lệch.

Kết quả nhiều seed được báo bằng mean và độ lệch chuẩn mẫu, với mẫu số $K-1$. Seed prompt, seed chia nhóm query và seed support phản ánh các nguồn biến thiên khác nhau. Thanh sai số không phải khoảng tin cậy; chênh lệch mean trên validate đã dùng để phát triển không tự trở thành kết luận có ý nghĩa thống kê \cite{metrics}.

% ============================================================================
% CHƯƠNG 3: PHƯƠNG PHÁP TRIỂN KHAI
% ============================================================================
\Chapter{PHƯƠNG PHÁP TRIỂN KHAI}
\subsection{Luồng xử lý và hai nhiệm vụ độc lập}
Ảnh và tiêu đề gốc đi qua bộ mã hóa đóng băng, tạo $v,u\in\mathbb R^d$. Hai kiểu đầu vào cùng dùng vector ảnh; cấu hình ảnh--tiêu đề bổ sung vector tiêu đề. Đầu ra gồm nhãn dự đoán và vector điểm theo đúng thứ tự lớp. Mỗi nhiệm vụ có prototype hoặc head riêng.

Nhị phân sử dụng hai cột Real và Fake. Sáu lớp sử dụng thứ tự True, Satire/Parody, False Connection, Imposter Content, Manipulated Content và Misleading Content. Việc gộp năm loại Fake trong xây anchor binary được thực hiện trước suy luận; bộ phân loại binary vẫn có hai điểm đầu ra độc lập, không lấy argmax sáu lớp rồi đổi nhãn.

\subsection{Đối chứng prompt và kết hợp hai phương thức}
Gọi $a_c^I,a_c^T$ là prototype ảnh và tiêu đề của lớp $c$. Đối chứng đa phương thức cố định tính
\begin{equation}
s_c=0{,}75v^\top a_c^I+0{,}25u^\top a_c^T.
\end{equation}
Trong chế độ chỉ ảnh, điểm lớp chỉ dùng $v^\top a_c^I$. Với binary, anchor Fake được tổng hợp từ các anchor thuộc năm subtype; anchor Real tương ứng với True. Vector tổng hợp được chuẩn hóa để giữ cách so sánh cosine.

Bốn họ prototype được khảo sát: bộ mô tả hiện tại, DCLIP chuyển thể, WaffleCLIP và Waffle--semantic. Waffle--semantic kết hợp hai prototype đã chuẩn hóa theo tỷ lệ 0,5--0,5 rồi chuẩn hóa lại. Đây là biến thể kết hợp descriptor, khác với việc phân tích cảm xúc tiêu đề.

Trong phép chuyển thể, có hai cách dùng prototype cũ: thay trực tiếp prototype ảnh, hoặc trộn 0,5 với prototype ảnh hiện tại. Prototype tiêu đề và trọng số ảnh--tiêu đề được giữ cố định. Thiết kế này phân biệt ảnh hưởng của nội dung mô tả với ảnh hưởng của việc thay toàn bộ hệ tham chiếu lớp.

\subsection{Biểu diễn cặp và bộ nhớ nhãn giả}
Biểu diễn dùng chung cho thích nghi là
\begin{equation}
q=[\sqrt{0{,}75}\,v;\sqrt{0{,}25}\,u].
\end{equation}
Nếu $v$ và $u$ có norm bằng 1 thì $q$ cũng có norm bằng 1. Tích vô hướng của hai vector cặp bằng tổng độ tương đồng ảnh và tiêu đề có trọng số. Đây là phép kết hợp hai nguồn biểu diễn, chưa đồng nghĩa kiểm chứng sự thật của bài đăng.

Tập tham chiếu gồm 2.999 cặp train. Prompt tạo phân phối nhãn giả; proxy được học theo phân phối này trong 200 bước với temperature 0,04. Bộ mã hóa không cập nhật. Một bộ nhớ lớp giữ các cặp tham chiếu được chọn theo độ tách biệt với lớp cạnh tranh. Trong biến thể sửa bộ nhớ, margin được tính từ phân phối đã tinh chỉnh, thay vì chỉ dựa vào điểm prompt ban đầu.

Với bộ nhớ $\mathcal M_c$ có $M$ mẫu, điểm lớp từ độ tương đồng được tổng hợp bằng
\begin{equation}
m_c(q)=\frac1\beta\log\left(\frac1M\sum_{r\in\mathcal M_c}\exp(\beta q^\top r)\right),\qquad\beta=30.
\end{equation}
Điểm bộ nhớ được kết hợp với cosine prompt theo tỷ lệ 0,5--0,5, rồi chuẩn hóa thành vector điểm lớp. Nhánh proxy và nhánh bộ nhớ tiếp tục được gộp. Nhãn thật của tham chiếu không đi vào phép chọn margin hoặc cập nhật proxy; nhãn được dùng khi chuẩn bị quota dữ liệu và khi đánh giá sau dự đoán.

Hai recipe được giữ để đối chứng. Prior tham chiếu trước contextual sử dụng 50 mẫu nhớ mỗi lớp và bước tinh chỉnh gán lớp. Prior sửa bộ nhớ sử dụng 200 mẫu mỗi lớp, margin sau refinement và tỷ lệ proxy--memory 0,5--0,5. Tên phương án gắn với recipe cụ thể, tránh gán toàn bộ mức tăng cho riêng một thao tác.

\subsection{Thích nghi contextual và fusion thận trọng}
\label{sec:context-method}
Với hai lớp, Style Prompt--StatA tạo hai anchor riêng từ bank style, ghép theo cùng trọng số ảnh--tiêu đề. Prior được tính từ cosine giữa query và anchor. Các query được chia nhóm tối đa 150 mẫu, ba láng giềng mỗi mẫu và 10 vòng cập nhật tham số. Likelihood temperature bằng 50.

Với sáu lớp, Repaired-Margin Memory cung cấp prior lớp và centroid từ pseudo-reference cung cấp anchor. StatA xử lý nhóm tối đa 75 query, dùng ba láng giềng, 10 vòng cập nhật và likelihood temperature 25. Phân phối gán lớp được cập nhật từ likelihood Gaussian, prior và quan hệ láng giềng; sau đó trung bình, covariance lớp được điều chỉnh với neo cố định. Các bước lặp giữ nguyên trọng số backbone.

Phương án Reference-Prior Context Fusion kết hợp prior tham chiếu trước contextual với posterior mới:
\begin{equation}
p_{\mathrm{fusion}}(c\mid q)=0{,}9p_{\mathrm{ref}}(c\mid q)+0{,}1p_{\mathrm{context}}(c\mid q).
\end{equation}
Trọng số nhỏ giữ phần lớn quyết định của prior, đồng thời bổ sung thông tin từ nhóm query. Đối chứng contextual đầy đủ dùng trực tiếp $p_{\mathrm{context}}$. Hai cấu hình được so sánh cả Macro-F1 lẫn Recall từng lớp.

Đây là thích nghi không nhãn có phụ thuộc context: khi đổi các mẫu cùng nhóm, đầu ra có thể thay đổi. Nhóm query và tập tham chiếu là hai nguồn thông tin riêng. Recipe binary dùng anchor style và query context; recipe sáu lớp còn khai thác tập tham chiếu train không nhãn.

\subsection{Đối chứng graph tham chiếu}
Đối chứng graph xây cấu trúc láng giềng từ tập train không nhãn và các anchor lớp. Query được dự đoán dựa trên biểu diễn cặp và cấu trúc đã cố định. Trong phép ghép với prototype, $k=5$, hệ số $\gamma=5$ và mức trộn graph $\alpha=0,3$. Đây là nhánh có thích nghi từ tham chiếu; bảng kết quả tách nó khỏi fusion prompt thuần.

\subsection{Mở rộng few-shot Semantic--Covariance}
Few-shot nhận 384 mẫu support mỗi seed. Đặc trưng gồm năm block
\begin{equation}
h(v,u)=[v;u;|v-u|;v\odot u;v^\top u].
\end{equation}
Ba block cuối mô tả tương tác thống kê của hai vector. Việc sử dụng chúng trong classifier không tự chứng minh mô hình suy luận được quan hệ đúng--sai về ngữ nghĩa.

Trên support, mỗi coordinate được trừ mean; các block được chuẩn hóa theo centered RMS norm. Scale của ba block tương tác được nhân 2 để thay đổi mức điều chuẩn tương đối. Estimator thứ nhất học một head tuyến tính có prior hệ số từ prompt bằng cross-entropy và L2 quanh prior. Estimator thứ hai sử dụng mean lớp và shared covariance với shrinkage
\begin{equation}
\Sigma=0{,}3S+0{,}7\tau I,\qquad\tau=\frac{\operatorname{tr}(S)}{\dim(h)}.
\end{equation}
Hai bộ coefficient được căn thang bằng thống kê điểm trên support, rồi kết hợp theo tỷ lệ 0,9--0,1. Mean và scale được gộp vào coefficient, nên suy luận dùng một phép affine trên đặc trưng thô. Thống kê query và nhãn validate không được dùng để học coefficient.

Ở binary, support gồm 64 Real và 320 Fake; lựa chọn cân bằng loss điều chỉnh đóng góp hai lớp trong cả thành phần prior và covariance. Sáu lớp có 64 mẫu mỗi lớp. Tham số $C$ được chọn trên 377 mẫu train giữ riêng ngoài hợp support của năm seed: binary chọn $C=1$ có cân bằng loss, sáu lớp chọn $C=10$. Ngân sách nhãn được báo riêng cho support và lựa chọn cấu hình.

% ============================================================================
% CHƯƠNG 4: DỮ LIỆU VÀ GIAO THỨC
% ============================================================================
\Chapter{DỮ LIỆU VÀ THIẾT KẾ THỰC NGHIỆM}
\subsection{Fakeddit và ý nghĩa hệ nhãn}
Fakeddit cung cấp ảnh, văn bản và các mức phân loại nội dung từ dữ liệu Reddit. Nhãn được xây dựng bằng distant supervision, phù hợp khảo sát phân loại đa phương thức ở quy mô lớn \cite{fakeddit}. Một mẫu trong báo cáo gồm ảnh, tiêu đề gốc, ID và nhãn theo hệ Fakeddit. Các metric đo mức độ khớp với nhãn này, không phải phán quyết xác minh sự thật ngoài bộ dữ liệu.
'''
body+=table('Ý nghĩa sáu lớp Fakeddit','tab:labels','Lớp & Nội dung phân biệt',[
['True / Real','Nội dung thuộc nhóm True theo nhãn dữ liệu.'],['Satire/Parody','Nội dung châm biếm hoặc nhại.'],['False Connection','Liên kết giữa các thành phần nội dung không phù hợp.'],['Imposter Content','Nội dung mạo danh nguồn hoặc chủ thể.'],['Manipulated Content','Nội dung có thao tác chỉnh sửa.'],['Misleading Content','Nội dung trình bày theo cách gây hiểu sai.']], '@{}p{.31\linewidth}L@{}')
body+=r'''Đối với nhị phân, True được ánh xạ sang Real; năm lớp còn lại sang Fake. Cách gộp tạo mất cân bằng mạnh ở binary ngay cả khi sáu lớp gần cân bằng. Vì vậy, Macro-F1 và Recall Real/Fake được dùng cùng Accuracy.

\subsection{Chuẩn bị tập mẫu và kiểm chất lượng}
Tập nghiên cứu được chọn từ các split train và validate chính thức. Cohort ban đầu lấy 500 mẫu mỗi lớp, giữ ảnh giải mã được và tiêu đề có ít nhất năm từ. Quy tắc đếm từ phiên bản chất lượng xét bảo thủ chuỗi chữ cái viết giãn, giữ dấu nháy trong từ và không sửa tiêu đề để đoán ý nghĩa. Mẫu được nhận dạng bằng ID, fingerprint, hash ảnh và nhóm trùng lặp.

Sau kiểm chất lượng, train còn 2.999 và validate còn 2.997 cặp. Một mẫu train và ba mẫu validate bị loại theo tiêu chí số từ hoặc ảnh quảng cáo đã được ghi nhận. Không bù quota sau khi loại. Việc đánh giá sử dụng đúng cohort đã điều chỉnh; các bảng 1.497 mẫu là vai trò chọn mô hình kế thừa trong validate, còn bảng 2.997 mẫu dùng toàn bộ validate sau kiểm chất lượng.
'''
body+=table('Quy mô dữ liệu được sử dụng','tab:cohorts','Tập / vai trò & Số mẫu & Mục đích',[
['Train tham chiếu','2.999','Tạo tham chiếu không nhãn; lấy support có nhãn cho few-shot.'],['Validate toàn bộ','2.997','Đánh giá hai nhiệm vụ và các phương án contextual.'],['Validate chọn mô hình','1.497','So sánh prompt, prototype và graph trên cùng cohort.'],['Support mỗi seed','384','Học head few-shot; lặp lại theo năm lựa chọn support.'],['Train chọn cấu hình','377','Chọn $C$ và cân bằng loss, ngoài hợp support.']], '@{}p{.32\linewidth}rL@{}')
body+=table('Phân bố lớp trên validate','tab:distribution','Lớp & Validate toàn bộ & Vai trò chọn mô hình',[[n,str(a),str(b)] for n,a,b in zip(['True / Real','Satire/Parody','False Connection','Imposter Content','Manipulated Content','Misleading Content'],[499,500,499,500,500,499],[249,250,249,250,250,249])]+[['Tổng','2.997','1.497']], '@{}Lrr@{}')
body+=r'''Validate toàn bộ có 499 Real và 2.498 Fake. Một bộ phân loại luôn chọn Fake đạt Accuracy khoảng 83,35\%, nhưng Recall Real bằng 0. Con số này minh họa vì sao Accuracy đơn lẻ dễ gây hiểu sai ở binary. Đối với sáu lớp, quy mô các lớp gần bằng nhau nên Accuracy và BA thường gần nhau, trong khi Macro-F1 còn phụ thuộc Precision của từng lớp.

Cohort được chuẩn bị theo quota có sử dụng nhãn. Cụm ``tham chiếu không nhãn'' mô tả giai đoạn fit và suy luận: thuật toán dùng ảnh, tiêu đề và nhãn giả, không dùng nhãn thật của reference trong cập nhật proxy hoặc StatA. Việc lựa chọn trên validate và quota dữ liệu được phân biệt với thao tác học classifier bằng nhãn support.

\subsection{Backbone, seed và cấu hình}
Các đối chứng mới sử dụng cùng MetaCLIP2 Worldwide ViT-H/14, tokenizer XLM-V và ngữ cảnh 77 token. Ảnh được tiền xử lý theo checkpoint. Prompt và tiêu đề phải tương thích bộ mã hóa đang dùng; định danh checkpoint, tokenizer và cấu hình được kiểm trước khi ghép artifact. Các phép đo lấy từ dự đoán đã hoàn tất, với số mẫu và nguồn biến thiên ghi riêng trong từng nhóm.
'''
body+=table('Cấu hình chính','tab:settings','Thành phần & Thiết lập',[
['Backbone','MetaCLIP2 Worldwide ViT-H/14 đóng băng; ảnh 224 px.'],['Fusion prompt','0,75 ảnh và 0,25 tiêu đề; prototype trung bình chuẩn hóa.'],['WaffleCLIP','Bảy seed prompt 0--6 trong đối chứng chuyển thể.'],['StatA đối chứng','Nhóm 75; ba láng giềng; 10 vòng; grouping seed 0, 1, 2.'],['Style--StatA binary','Nhóm 150; likelihood temperature 50; ba láng giềng.'],['Contextual sáu lớp','Nhóm 75; likelihood temperature 25; ba láng giềng.'],['Seed contextual','11, 23, 37, 53, 71; biến thiên do chia nhóm query.'],['Few-shot','384 support/seed; seed 11, 23, 37, 53, 71.'],['Head được chọn','Binary $C=1$, loss cân bằng; sáu lớp $C=10$.']], '@{}p{.31\linewidth}L@{}')
body+=r'''Likelihood temperature trong StatA điều chỉnh độ mạnh likelihood khi suy luận, khác với temperature scaling dùng hiệu chỉnh confidence. Các điểm softmax trong phép so sánh được dùng để chọn nhãn; diễn giải chúng như xác suất đáng tin cần được tách khỏi đánh giá Accuracy và Macro-F1.

\subsection{Nguyên tắc so sánh}
Mỗi so sánh trực tiếp giữ nguyên tập ID, hệ nhãn và backbone. Bảng prompt chỉ ảnh tách khỏi bảng ảnh--tiêu đề. Các nhánh graph, proxy và memory được ghi nhận có dùng tham chiếu không nhãn; nhánh contextual còn dùng các query cùng nhóm. Few-shot được báo riêng vì có học bằng nhãn train.

Với nhiều seed, metric được tính cho từng lượt trước khi lấy trung bình; không chọn seed có điểm cao nhất. Với ma trận nhầm lẫn tổng hợp, số đếm được trung bình qua các seed rồi chuẩn hóa theo hàng. Năm grouping seed và năm tập tham chiếu là hai yếu tố giao nhau, không được coi 25 tổ hợp là 25 phép lặp độc lập.

Validate đã được dùng nhiều lần trong quá trình lựa chọn phương án. Các mức tăng, độ lệch chuẩn và độ nhạy trong báo cáo mô tả kết quả phát triển trên cohort này. Từ đó có thể đánh giá cơ chế và đánh đổi, nhưng không suy trực tiếp thành mức hiệu năng trên một quần thể dữ liệu mới.

% ============================================================================
% CHƯƠNG 5: KẾT QUẢ VÀ PHÂN TÍCH
% ============================================================================
\Chapter{KẾT QUẢ VÀ PHÂN TÍCH}
\subsection{Đối chứng chỉ ảnh trên cùng 1.497 mẫu}
Bảng~\ref{tab:image-baselines} so sánh cách tạo prototype khi chỉ ảnh là đầu vào mẫu. Tất cả phương án dùng MetaCLIP2 và cùng sáu lớp; DCLIP và WaffleCLIP là chuyển thể prompt sang Fakeddit. Kết quả không được hiểu là tái lập toàn bộ benchmark của bài báo gốc.
'''
rs=[]
for name,title in [('class_name_clip','CLIP theo tên lớp'),('dclip_unit_image','DCLIP chuyển thể'),('waffle_unit_image','WaffleCLIP chuyển thể'),('legacy_unit_image_reference_native','Prototype mô tả hiện tại')]:
 r=rec(name,'6way')
 rs.append([title,value(r,'accuracy',True),value(r,'macro_f1',True),value(r,'balanced_accuracy',True)])
body+=table('Đối chứng chỉ ảnh trên 1.497 mẫu, sáu lớp (\%)','tab:image-baselines','Phương pháp & Accuracy & Macro-F1 & BA',rs)
body+=r'''WaffleCLIP chuyển thể cao hơn CLIP theo tên lớp về Macro-F1, còn DCLIP chuyển thể thấp hơn. Prototype mô tả hiện tại đạt 43,08\%, cao hơn ba đối chứng này. Kết quả cho thấy việc mô tả đúng phạm vi nhãn Fakeddit có ảnh hưởng lớn hơn giả định rằng cứ tăng số descriptor thì chất lượng sẽ tăng. Bảng chỉ xác định tác động quan sát trong cấu hình đã chạy, không tách riêng mọi khác biệt về cách viết prompt.

\subsection{Chuyển thể DCLIP và WaffleCLIP vào ảnh--tiêu đề}
Ở Bảng~\ref{tab:transfer}, cột thay trực tiếp dùng prototype chuyển thể ở nhánh ảnh; cột trộn prototype giữ thêm một nửa prototype hiện tại. Nhánh tiêu đề và trọng số ảnh--tiêu đề không thay đổi. Cột graph bổ sung cấu trúc tham chiếu train không nhãn.
'''
rs=[]
for f,title in [('native','Prototype hiện tại'),('dclip','DCLIP'),('waffle','WaffleCLIP'),('waffle_semantic','Waffle--semantic')]:rs.append([title]+[value(rec(m+'_'+f,'6way'),std=True) for m in ['replacement_vt_control','augmented_vt','augmented_graph']])
body+=table('Macro-F1 ảnh--tiêu đề trên 1.497 mẫu, sáu lớp (\%)','tab:transfer','Prototype ảnh & Thay trực tiếp & Trộn prototype & Trộn + graph',rs,'@{}Lrrr@{}')
body+=r'''DCLIP đạt 22,06\% khi thay trực tiếp, tăng lên 39,32\% khi trộn với prototype hiện tại và 41,21\% khi thêm graph. WaffleCLIP có diễn biến tương tự, từ 27,58\% lên 43,31\% và 45,40\%. Tuy nhiên, hai nhánh vẫn thấp hơn mốc prototype hiện tại tương ứng 45,23\% và 47,85\%. Trộn giúp giữ lại thông tin của prototype hiện tại; kết quả không ủng hộ việc thay toàn bộ prototype bằng mô tả cũ trong cấu hình này.

Giá trị $\pm$ ở các hàng Waffle là độ lệch chuẩn qua bảy seed prompt. Các hàng tất định không gán độ lệch chuẩn bằng 0 để tạo cảm giác có nhiều lượt lặp. Những số này không được đặt cạnh kết quả 2.997 mẫu như một xếp hạng chung, vì phạm vi đánh giá khác nhau.

\subsection{Zero-shot và thích nghi trên 2.997 mẫu}
Bảng~\ref{tab:full-zero} giữ cùng toàn bộ validate, tách hai nhiệm vụ và nguồn thích nghi. Các mean contextual lấy trên đủ năm grouping seed.
'''
rs=[]
for task,name,title in [('2way','fixed_prompt','Hai lớp / prompt cố định'),('2way','style_stata','Hai lớp / Style--StatA'),('6way','fixed_prompt','Sáu lớp / prompt cố định'),('6way','reference_prior','Sáu lớp / reference prior'),('6way','context_fusion','Sáu lớp / context 10\%'),('6way','context_raw','Sáu lớp / context đầy đủ')]:
 r=rec(name,task);rs.append([title,value(r,'accuracy',True),value(r,'macro_f1',True),value(r,'balanced_accuracy',True)])
body+=table('Kết quả zero-shot và thích nghi trên validate toàn bộ (\%)','tab:full-zero','Nhiệm vụ / phương án & Accuracy & Macro-F1 & BA',rs)
body+=r'''Ở hai lớp, Style--StatA tăng Macro-F1 từ 56,64\% lên 63,97\%, tương ứng 7,32 điểm phần trăm theo số chưa làm tròn. Recall Real tăng từ 32,87\% lên khoảng 51,62\%, trong khi Recall Fake của phương án mới khoảng 81,77\%. Accuracy 76,75\% vẫn thấp hơn quy tắc luôn chọn Fake, nhưng quy tắc đó bỏ sót toàn bộ Real. Macro-F1 và Recall hai lớp cho biết phần cải thiện mà Accuracy đơn lẻ che khuất.

Mức tăng binary gồm cả thay bank prior và thay quy mô nhóm. Toàn bộ mức tăng so với prompt cố định phản ánh recipe kết hợp, không được quy riêng cho một thay đổi thuật toán.

Ở sáu lớp, reference prior đạt 52,92\%, cao hơn prompt cố định 44,46\%. Context 10\% tăng tiếp lên 54,73\%, còn contextual đầy đủ đạt 58,17\%. Các chênh lệch lần lượt phản ánh thêm nguồn tham chiếu, thay cách gán prior và bổ sung cấu trúc query; chúng không phải ba phép thay độc lập chỉ khác một tham số.
'''
body+=figure('zero_shot_comparison.png','So sánh Macro-F1 trên validate toàn bộ','fig:zero-comparison')
body+=r'''Hình~\ref{fig:zero-comparison} tách hai nhiệm vụ ở hai ô. Thanh sai số của contextual biểu thị biến thiên do chia nhóm, không phải do học lại backbone. Đối chứng prompt cố định là tất định. Các cột giúp đọc mức tăng trong từng nhiệm vụ; số lớp và phân bố binary khác sáu lớp nên không dùng chiều cao cột để kết luận nhiệm vụ nào đã được giải quyết tốt hơn.

\subsection{Đánh đổi Recall và ma trận nhầm lẫn}
'''
rs=[]
for i,title in enumerate(['True / Real','Satire/Parody','False Connection','Imposter','Manipulated','Misleading']):rs.append([title]+[number(rec(name,'6way')['recall'][i]) for name in ['reference_prior','context_fusion','context_raw']])
body+=table('Recall sáu lớp trên 2.997 mẫu (\%)','tab:recall','Lớp & Reference prior & Context 10\% & Context đầy đủ',rs)
body+=r'''Contextual đầy đủ đạt Macro-F1 cao nhất trong nhóm, nhưng Recall Imposter và Misleading giảm lần lượt khoảng 4,36 và 7,82 điểm so reference prior. Context 10\% giữ mức tác động nhỏ hơn lên quyết định gốc. Sự khác biệt này giải thích việc chọn một phương án theo Macro-F1 trung bình có thể khác lựa chọn theo giới hạn suy giảm ở từng lớp.
'''
body+=figure('recall_tradeoff.png','Recall theo lớp của các mức thích nghi','fig:recall')
body+=r'''Trong Hình~\ref{fig:recall}, mỗi nhóm cột ứng với một lớp và mỗi màu là một phương án. Độ cao không tăng đồng đều giữa các lớp. Các lớp có Recall tăng là nguồn lợi ích; các lớp giảm là chi phí cần xét cùng mức tăng Macro-F1.
'''
body+=figure('sixway_confusion.png','Ma trận nhầm lẫn của các phương án sáu lớp','fig:confusion')
body+=r'''Hình~\ref{fig:confusion} dùng hàng là nhãn dữ liệu và cột là nhãn dự đoán; mỗi hàng được chuẩn hóa về 100\%. Ô đường chéo biểu thị Recall của lớp đó. Các ô ngoài đường chéo cho biết lỗi chuyển sang lớp nào. Ba ma trận dùng cùng tập mẫu, nên sự thay đổi màu ở cùng một hàng thể hiện dịch chuyển quyết định giữa các phương án, thay vì khác biệt quy mô lớp.

\subsection{Độ nhạy với tập tham chiếu}
Ngoài tập tham chiếu đầy đủ, năm tập con 90\% được kết hợp với năm grouping seed. Kết quả theo từng tập tham chiếu trước hết được trung bình qua grouping seed; độ lệch chuẩn sau đó được tính giữa năm tập con. Đây là nguồn biến thiên khác với thanh sai số ở Bảng~\ref{tab:full-zero}.
'''
rs=[]
for w,label in [(0,'Reference prior'),(.1,'Context 10\%'),(1,'Context đầy đủ')]:
 r=next(x for x in D['reference_sensitivity'] if x['weight']==w);rs.append([label,'$'+number(r['reference_marginal_mean'])+r'\pm'+number(r['reference_marginal_std'])+'$',number(r['worst_matched_recall_delta'])])
body+=table('Độ nhạy sáu lớp theo tập tham chiếu (\%)','tab:sensitivity','Phương án & Macro-F1 theo tập con & $\Delta$ Recall xấu nhất',rs,'@{}Lrr@{}')
body+=r'''Context 10\% đạt $54,54\pm0,33$\% qua các tập con, với mức giảm Recall ghép cặp xấu nhất khoảng 2,20 điểm phần trăm so reference prior tương ứng. Contextual đầy đủ đạt mean cao hơn, $58,29\pm0,19$\%, nhưng mức giảm xấu nhất khoảng 8,42 điểm. Độ ổn định của Macro-F1 trung bình vì vậy không bảo đảm mọi lớp được bảo toàn. Tiêu chí giới hạn suy giảm Recall cung cấp thông tin bổ sung cho việc chọn mức trộn.

\subsection{Few-shot có cùng ngân sách support}
Các phương án dưới đây dùng 384 support mỗi seed và 377 mẫu train riêng để chọn cấu hình. Head hai lớp được học trực tiếp. Các chỉ số là mean và độ lệch chuẩn qua năm support seed, khác với grouping seed của contextual.
'''
rs=[]
for task,name,title in [('2way','fewshot_unbalanced','Hai lớp / loss không cân bằng'),('2way','fewshot_semantic_covariance','Hai lớp / loss cân bằng'),('6way','fewshot_C100','Sáu lớp / $C=100$'),('6way','fewshot_semantic_covariance','Sáu lớp / $C=10$')]:
 r=rec(name,task);rs.append([title,value(r,'accuracy',True),value(r,'macro_f1',True),value(r,'balanced_accuracy',True)])
body+=table('Few-shot Semantic--Covariance trên 2.997 mẫu (\%)','tab:fewshot','Nhiệm vụ / cấu hình & Accuracy & Macro-F1 & BA',rs)
body+=r'''Cân bằng loss binary làm Macro-F1 tăng từ 72,42\% lên 79,46\%, tương ứng 7,04 điểm phần trăm ở cùng support và họ head. Accuracy giảm nhẹ từ 88,26\% xuống 88,13\%, còn BA tăng từ 68,02\% lên 80,72\%. Sự cải thiện chủ yếu nằm ở việc nhận diện hai lớp cân đối hơn, thay vì tăng tổng số mẫu đúng. Cả năm support seed đều có Macro-F1 tăng trong phép so sánh này.
'''
body+=figure('fewshot_balance.png','Ảnh hưởng của cân bằng loss trong binary','fig:fewshot')
body+=r'''Hình~\ref{fig:fewshot} đặt Accuracy cạnh Macro-F1 để thể hiện hai tiêu chí dẫn tới cách đọc khác nhau. Với sáu lớp, đổi $C=100$ sang $C=10$ chỉ tăng Macro-F1 khoảng 0,11 điểm. Mức chênh lệch này nhỏ hơn độ lệch chuẩn giữa support seed và được xem là thay đổi cấu hình có tác động hạn chế trên cohort khảo sát.

Few-shot đạt điểm cao hơn zero-shot nhưng dùng thêm nhãn để học coefficient và chọn cấu hình. Chênh lệch giữa hai chế độ phản ánh cả nguồn giám sát, không phải một đối chứng công bằng chỉ về công thức suy luận. Kết quả few-shot được giữ như phần mở rộng có khai báo ngân sách, không thay cho đóng góp zero-shot của đề tài.

\subsection{Diễn giải điểm và kết luận thực nghiệm}
Metric phân loại đánh giá nhãn argmax, trong khi độ tin cậy đánh giá ý nghĩa của mức điểm. Posterior contextual có thể tập trung mạnh vào một lớp dù lớp đó sai. Vì vậy, điểm softmax và mức tăng Macro-F1 được trình bày riêng; một điểm cao không tự trở thành bằng chứng xác thực ảnh hoặc tiêu đề.

Các đối chứng trả lời ba vấn đề chính. Mô tả và chuẩn hóa prototype có ảnh hưởng lớn khi chuyển sang hệ nhãn Fakeddit; DCLIP/WaffleCLIP chuyển thể không vượt prototype hiện tại trong các phép ghép đã đo. Tham chiếu không nhãn và context query giúp tăng Macro-F1, nhưng mức thích nghi mạnh có thể làm giảm Recall một số lớp. Khi có nhãn support, cân bằng loss binary tạo cải thiện lớn hơn việc điều chỉnh nhẹ $C$ ở sáu lớp. Những kết luận này gắn với cùng cohort, backbone và recipe đã nêu.

% ============================================================================
% CHƯƠNG 6: KẾT LUẬN
% ============================================================================
\Chapter{KẾT LUẬN}
\subsection{Kết quả đạt được}
Quy trình phân loại đã triển khai hai nhiệm vụ độc lập trên ảnh và tiêu đề Fakeddit, sử dụng MetaCLIP2 Worldwide đóng băng. Các đối chứng CLIP theo tên lớp, DCLIP và WaffleCLIP được đặt trong cùng điều kiện về backbone và tập mẫu. Phân tích ảnh--tiêu đề tách vai trò của prototype hiện tại, mô tả chuyển thể và graph tham chiếu.

Trên 2.997 validate, Style Prompt--StatA đạt Macro-F1 $63,97\pm0,33$\% ở hai lớp. Reference-Prior Context Fusion đạt $54,73\pm0,06$\% ở sáu lớp, cân bằng mức tăng với giới hạn suy giảm Recall tốt hơn nhánh contextual đầy đủ trong kiểm tra độ nhạy. Nhánh đầy đủ đạt $58,17\pm0,16$\%, thể hiện tiềm năng cùng đánh đổi theo lớp. Few-shot với 384 support mỗi seed và tập train chọn cấu hình riêng đạt $79,46\pm0,99$\% binary và $76,59\pm0,66$\% sáu lớp.

\subsection{Phạm vi của kết luận}
Các kết quả mô tả quá trình phát triển trên validate đã sử dụng nhiều lần, với nguồn biến thiên được khai báo cho từng bảng. Tập tham chiếu có quota dựa trên nhãn ở khâu chuẩn bị; thuật toán thích nghi không dùng nhãn thật trong fit hoặc suy luận. Few-shot có dùng nhãn support và nhãn chọn cấu hình, nên được tách khỏi zero-shot.

Đóng góp được xác định bằng thay đổi metric, lỗi theo lớp và khả năng tái kiểm từ artifact. Sự tương tác giữa vector ảnh và tiêu đề, hoặc việc thay nhãn khi đổi context, chưa đồng nghĩa xác minh được quan hệ ngữ nghĩa hay sự thật ngoài bộ dữ liệu. Với phạm vi đó, báo cáo cung cấp so sánh có kiểm soát giữa prompt, tham chiếu không nhãn, thích nghi theo nhóm và học head bằng support.

% ============================================================================
% TÀI LIỆU THAM KHẢO
% ============================================================================
\frontsection{TÀI LIỆU THAM KHẢO}
\begingroup\BodyFont
\renewcommand{\section}[2]{}
\begin{thebibliography}{99}
\bibitem{clip} A. Radford và cộng sự, ``Learning Transferable Visual Models From Natural Language Supervision,'' \textit{ICML}, PMLR 139, tr. 8748--8763, 2021. \url{https://proceedings.mlr.press/v139/radford21a.html}.
\bibitem{vit} A. Dosovitskiy và cộng sự, ``An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale,'' \textit{ICLR}, 2021. \url{https://arxiv.org/abs/2010.11929}.
\bibitem{metaclip} Y.-S. Chuang và cộng sự, ``Meta CLIP 2: A Worldwide Scaling Recipe,'' \textit{NeurIPS}, 2025. \url{https://arxiv.org/abs/2507.22062}.
\bibitem{dclip} S. Menon và C. Vondrick, ``Visual Classification via Description from Large Language Models,'' \textit{ICLR}, 2023. \url{https://arxiv.org/abs/2210.07183}.
\bibitem{waffle} K. Roth, J. M. Kim, A. S. Koepke, O. Vinyals, C. Schmid và Z. Akata, ``Waffling around for Performance: Visual Classification with Random Words and Broad Concepts,'' \textit{ICCV}, 2023. \url{https://arxiv.org/abs/2306.07282}.
\bibitem{inmap} Q. Qian, Y. Xu và J. Hu, ``Intra-Modal Proxy Learning for Zero-Shot Visual Categorization with CLIP,'' \textit{NeurIPS}, 2023. \url{https://arxiv.org/abs/2310.19752}.
\bibitem{stata} M. Zanella, C. Fuchs, C. De Vleeschouwer và I. Ben Ayed, ``Realistic Test-Time Adaptation of Vision-Language Models,'' \textit{CVPR}, tr. 25103--25112, 2025. \url{https://arxiv.org/abs/2501.03729}.
\bibitem{fakeddit} K. Nakamura, S. Levy và W. Y. Wang, ``Fakeddit: A New Multimodal Benchmark Dataset for Fine-grained Fake News Detection,'' \textit{LREC}, tr. 6149--6157, 2020. \url{https://aclanthology.org/2020.lrec-1.755/}.
\bibitem{metrics} J. Opitz, ``A Closer Look at Classification Evaluation Metrics and a Critical Reflection of Common Evaluation Practice,'' \textit{TACL}, tập 12, tr. 820--836, 2024. \url{https://aclanthology.org/2024.tacl-1.46/}.
\end{thebibliography}\endgroup
\end{document}
'''
(OUT/'main.tex').write_text(preamble+body)
print('Wrote new report',len((preamble+body).split()),'space-delimited words')
