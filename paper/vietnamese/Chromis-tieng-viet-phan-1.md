---
title: 'Chromis: Mô hình hóa bộ gen tầm xa bằng kiến trúc lai hai chiều và biểu diễn k-mer đối xứng bổ sung ngược'
author: Viet Linh Nguyen · Hanoi University of Industry · 2022606767@st.haui.edu.vn
lang: vi-VN
---

**Bản dịch tiếng Việt — phần 1.** Tài liệu này dịch phần tóm tắt, giới thiệu và nghiên cứu liên quan của bản thảo tiếng Anh. Các mục phương pháp, thực nghiệm, kết quả, thảo luận và phụ lục chưa được dịch trong tài liệu này. Khi trích dẫn hoặc đối chiếu số liệu, sử dụng bản tiếng Anh đã nộp.

Mã nguồn và dữ liệu liên quan: <https://github.com/vietlinhh02/chromis>

# Tóm tắt

Chúng tôi giới thiệu Chromis, một mô hình chuỗi DNA hai chiều kết hợp Gated DeltaNet, cơ chế chú ý thưa theo khối được đặt xen kẽ theo chu kỳ và các biểu diễn nhúng k-mer bổ sung ngược (reverse-complement, RC) ở từng tầng, với độ phân giải đến từng nucleotide. Trong số học chính xác, cấu trúc hai mạch tạo ra các logit dự đoán token bị che hiệp biến theo phép bổ sung ngược và các dự đoán ở cấp độ chuỗi bất biến theo phép biến đổi này.

Khi số tham số hoạt động và lượng dữ liệu huấn luyện trên GRCh38 được cân bằng, Chromis đạt perplexity cho token bị che thấp nhất trên chr22 trong sáu biến thể, ở mức 2,3378. Tuy nhiên, trong cùng phép phân tích loại bỏ thành phần, MCC trên NT-18 với đầu dò tuyến tính đóng băng thấp hơn mô hình SSM hai chiều.

Tiếp tục tiền huấn luyện từ 1,13 lên 2,70 tỷ nucleotide đã xử lý giúp giảm perplexity từ 4,46% đến 4,78% trên các lô kiểm thử được ghép tương ứng ở cả ba độ dài ngữ cảnh. AUROC của đầu dò đóng băng trên NT-18 tăng từ 0,8197 lên 0,8240, với giá trị p danh nghĩa của phép kiểm định Wilcoxon ghép cặp là 0,0237. Độ chính xác của đầu dò đóng băng trên GB-8 đạt 77,64%; kết quả tinh chỉnh từng phần đạt 87,84% trên 6/8 tác vụ, trong đó năm tác vụ có ba hạt giống ngẫu nhiên và một tác vụ có hai hạt giống. Với checkpoint được huấn luyện mở rộng, không quan sát thấy trường hợp đổi nhãn khi bổ sung ngược ở các đầu dò đóng băng trên NT-18 và GB-8.

Điểm đánh giá biến thể theo phương pháp zero-shot thay đổi ít theo độ dài ngữ cảnh; trong khi đó, đầu dò ClinVar có giám sát tăng từ 0,687 ở 1 kbp lên 0,721 ở 32 kbp. Trong một phép đo hệ thống riêng cho họ mô hình 25M có dùng gradient checkpointing, kiến trúc lai đạt 16,25 kbp/s tại độ dài 131.072 bp, so với 3,30 kbp/s của chú ý dày đặc, nhưng sử dụng bộ nhớ GPU đỉnh cao hơn: 11,86 so với 8,45 GB. Việc loại bỏ nhánh k-mer đã huấn luyện làm tăng hàm mất mát dự đoán token bị che trên tập giữ lại, cho thấy checkpoint sử dụng nhánh này để dự đoán.

# 1. Giới thiệu

Các tác vụ dự đoán trên bộ gen có thể phụ thuộc vào cả đặc điểm trình tự cục bộ lẫn ngữ cảnh ở xa (Avsec và cộng sự, 2021; Linder và cộng sự, 2025; Dalla-Torre và cộng sự, 2025). Cơ chế chú ý dày đặc cho phép mọi vị trí tương tác với mọi vị trí khác, nhưng chi phí tính toán tăng theo bình phương độ dài chuỗi (Vaswani và cộng sự, 2017). Ngược lại, các bộ trộn chuỗi hồi quy truyền một trạng thái có kích thước cố định qua các vị trí, nhờ đó giảm chi phí phụ thuộc vào độ dài chuỗi và giúp xử lý các cửa sổ dài khả thi hơn (Schiff và cộng sự, 2024; Yang và cộng sự, 2025).

Lựa chọn bộ trộn chuỗi là vấn đề khác với lựa chọn biểu diễn đầu vào. Việc token hóa theo từng nucleotide giữ cho tọa độ token thẳng hàng với vị trí trên bộ gen, trong khi phép tra cứu k-mer tường minh cung cấp thông tin về các nucleotide lân cận ở cùng độ phân giải. Tính nhất quán theo phép bổ sung ngược còn đòi hỏi các ràng buộc đối với mô hình và các đầu ra tác vụ, bên cạnh lựa chọn token hóa.

**Thiết kế và đánh giá.** Mô hình kết hợp hồi quy theo quy tắc delta (Yang và cộng sự, 2025) với cơ chế chú ý thưa theo khối xuất hiện định kỳ, lấy cảm hứng từ Yuan và cộng sự (2025). Các phép tra cứu tại từng tầng điều chỉnh biểu diễn nhúng đa gram (Huang và cộng sự, 2025) cho bảng chữ cái bốn nucleotide. Các phép tra cứu này giữ tọa độ token ở độ phân giải một nucleotide trên mỗi vị trí và sử dụng khóa chính xác cho các cửa sổ nucleotide chuẩn. Thiết kế hai mạch tạo ra ràng buộc đối xứng một cách độc lập với lựa chọn token hóa.

Đánh giá tập trung vào ba câu hỏi: kiến trúc thay đổi khả năng dự đoán token bị che trên dữ liệu giữ lại như thế nào khi lượng dữ liệu huấn luyện được cân bằng; việc huấn luyện lâu hơn làm thay đổi kết quả tác vụ hạ nguồn đến mức nào; và cách triển khai đánh đổi thông lượng với bộ nhớ ra sao khi độ dài ngữ cảnh tăng.

**Hình 1 — Kiến trúc Chromis.** Hai luồng thẳng hàng theo tọa độ sử dụng chung biểu diễn nhúng token. Các khối xương sống lặp lại kết hợp ba tầng Gated DeltaNet hai chiều và một tầng chú ý thưa hai chiều. Mỗi tầng bổ sung đặc trưng 3-mer và 6-mer, sau đó áp dụng bộ trộn và các kết nối dư của mạng truyền thẳng. Đầu dự đoán nucleotide bị che căn chỉnh các nhãn bổ sung để tạo logit hiệp biến theo RC. Đầu phân loại gộp các đặc trưng đã lấy trung bình giữa hai mạch để tạo dự đoán bất biến theo RC. Hình gốc có trong bản tiếng Anh.

**Đóng góp.** Bài báo trình bày ba đóng góp chính:

1. **Kiến trúc Chromis.** Thiết kế kiến trúc lai hai chiều theo tỷ lệ 3:1, kết hợp các tầng Gated DeltaNet hai chiều hiệp biến RC chính xác với cơ chế chú ý toàn cục thưa theo khối có RoPE, được bố trí định kỳ. Bộ nhớ thu thập khối có độ phức tạp $O(N_b K B d_h)$. Kiến trúc đi kèm các biểu diễn nhúng k-mer bổ sung ngược tại từng tầng (RC-PLE) cho $k\in\{3,6\}$, với cơ chế tránh rò rỉ nhãn.
2. **Bảo đảm hình thức.** Chứng minh các tính chất: hiệp biến RC chính xác cho mô hình ngôn ngữ che token và bất biến RC chính xác cho phân loại chuỗi qua mọi khối, bao gồm RoPE và chọn khối thưa; không rò rỉ mục tiêu MLM qua RC-PLE; và độ phức tạp bộ nhớ, tính toán có thành phần tuyến tính chi phối, cho phép xử lý 131 kbp trên một GPU.
3. **Đánh giá thực nghiệm có kiểm soát và khả năng diễn giải.** Trong ngân sách tính toán công khai, có thể tái lập và giới hạn ở 2.500 đơn vị Colab, nghiên cứu đánh giá các biến thể Transformer dày đặc, Bi-SSM, Bi-DeltaNet thuần, kiến trúc lai không có RC-PLE và Chromis. Các thí nghiệm gồm tiền huấn luyện mô hình 60M với ngữ cảnh tăng dần từ 4k lên 16k rồi 32k bp; đánh giá trên 18 tác vụ Nucleotide Transformer và tám tác vụ Genomic Benchmarks; dự đoán ảnh hưởng biến thể zero-shot ở 1k–32k bp; đo hiệu năng ở 1k–131k bp; và phân tích các motif sinh học theo độ sâu của bảng RC-PLE.

# 2. Nghiên cứu liên quan

**Mô hình nền tảng DNA và hệ gen điều hòa.** Các mô hình ngôn ngữ bộ gen tự giám sát ban đầu điều chỉnh phương pháp mô hình ngôn ngữ che token kiểu BERT (Devlin và cộng sự, 2019), sử dụng token hóa k-mer chồng lấn như DNABERT (Ji và cộng sự, 2021), mã hóa cặp byte như DNABERT-2 (Zhou và cộng sự, 2024), hoặc 6-mer không chồng lấn được mở rộng trên tập dữ liệu đa loài như Nucleotide Transformer v1/v2 (Dalla-Torre và cộng sự, 2025). Các mô hình này hiệu quả trên những bộ đánh giá phân loại điều hòa ngắn khoảng 0,2–6 kbp, bao gồm bộ 18 tác vụ Nucleotide Transformer và Genomic Benchmarks (Gresova và cộng sự, 2023). Tuy nhiên, tự chú ý có độ phức tạp bậc hai giới hạn phạm vi ngữ cảnh, còn token hóa thô làm giảm độ chính xác biểu diễn biến thể ở mức một nucleotide.

Các mô hình điều hòa tầm xa có giám sát như Enformer (Avsec và cộng sự, 2021) và Borzoi (Linder và cộng sự, 2025) đạt phạm vi 196–524 kbp bằng các tầng tích chập giảm độ phân giải trước các tầng Transformer toàn cục. Chúng cho thấy sự cần thiết về mặt sinh học của ngữ cảnh dài, nhưng dựa vào các tín hiệu hệ gen chức năng có giám sát thay vì tiền huấn luyện tự giám sát. Để mô hình hóa tự giám sát ở độ phân giải từng nucleotide trên ngữ cảnh dài, HyenaDNA (Nguyen và cộng sự, 2023) thay chú ý bằng tích chập dài ẩn; Caduceus (Schiff và cộng sự, 2024) đưa ra bộ xương Mamba hai chiều hiệp biến RC (Gu và cộng sự, 2024); và Evo (Nguyen và cộng sự, 2024) mở rộng kiến trúc lai StripedHyena cho bộ gen sinh vật nhân sơ. Chromis tiếp tục hướng nghiên cứu này bằng cách thay SSM suy giảm thuần túy bằng hồi quy tuyến tính theo quy tắc delta xen kẽ chú ý toàn cục thưa theo khối, đồng thời khôi phục khả năng biểu diễn k-mer cục bộ ở độ phân giải 1 bp thông qua RC-PLE.

**Hồi quy tuyến tính, chú ý thưa và bộ nhớ theo tầng.** Các mô hình không gian trạng thái chọn lọc như Mamba (Gu và cộng sự, 2024) và Mamba-2 với tính đối ngẫu không gian trạng thái có cấu trúc (Dao và Gu, 2024) mô hình hóa chuỗi với độ phức tạp $O(L)$ và hiệu quả phần cứng. Gated DeltaNet (Yang và cộng sự, 2025) mở rộng Mamba-2 bằng cách kết hợp độ suy giảm phụ thuộc dữ liệu với phép cập nhật quy tắc delta tương tự biến đổi Householder: mô hình chọn lọc xóa các liên kết khóa–giá trị đã cũ trước khi ghi liên kết mới. Cách làm này cải thiện khả năng hồi tưởng liên kết so với các SSM chỉ cộng dồn, trong khi vẫn giữ khả năng song song hóa theo đoạn.

Trong khi đó, chú ý chính xác có xét chi phí vào/ra như FlashAttention-2 (Dao, 2024) tăng tốc chú ý dày đặc nhưng vẫn cần số phép tính bậc $O(L^2)$. Điều này thúc đẩy các cơ chế thưa theo khối phù hợp với phần cứng như Native Sparse Attention (Yuan và cộng sự, 2025), kết hợp cửa sổ trượt cục bộ với lựa chọn top-$K$ khối theo hướng từ thô đến tinh. Ở một hướng khác, Over-Tokenized Transformers (Huang và cộng sự, 2025) và các kiến trúc nhúng n-gram theo tầng tách bộ nhớ từ vựng tĩnh khỏi số phép tính hoạt động của bộ trộn chuỗi, qua đó bổ sung biểu diễn cục bộ tĩnh. Theo hiểu biết của tác giả, Chromis là mô hình nền tảng bộ gen đầu tiên kết hợp Gated DeltaNet hai chiều hiệp biến RC, chú ý toàn cục thưa theo khối với RoPE xuất hiện định kỳ, và nhúng k-mer theo tầng dùng khóa cơ số 4 chính xác, không va chạm, ở độ phân giải từng nucleotide.

**Hiệp biến bổ sung ngược trong hệ gen.** Do DNA mạch kép mã hóa cùng thông tin sinh học trên mạch thuận và mạch bổ sung ngược, việc áp đặt đối xứng RC tạo ra một thiên kiến quy nạp về cấu trúc. Shrikumar và cộng sự (2017) đưa ra cách chia sẻ tham số bổ sung ngược cho mạng tích chập; Caduceus (Schiff và cộng sự, 2024) mở rộng nguyên lý này sang mô hình không gian trạng thái hai mạch sâu, trong đó các kênh ẩn của mạch thuận và mạch bổ sung ngược biến đổi tương ứng. Chromis duy trì hiệp biến hai mạch chính xác qua ba thành phần mà tính hiệp biến không hiển nhiên: biểu diễn nhúng k-mer đa tỉ lệ với độ dài lẻ và chẵn theo từng tầng, Gated DeltaNet hai chiều định hướng theo mạch, và chú ý toàn cục thưa theo khối có RoPE.

---

*Hết phần 1. Bản tiếng Anh chứa phần phương pháp, kết quả, thảo luận, tài liệu tham khảo và phụ lục; các phần đó chưa có trong bản dịch này.*
