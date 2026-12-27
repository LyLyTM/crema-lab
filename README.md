# crema-lab

Mô phỏng exact (số hữu tỉ `Fraction`, thư viện chuẩn thuần) cơ chế
**score-centering + phạt KL về reference EMA trong RL cho LLM khi
trainer/generator lệch nhau và dữ liệu cũ (stale)** — lấy cảm hứng từ
paper *CREMA: Stable RL in LLMs without importance ratios or router
replay* (arXiv:2612.40955, nộp 24/12/2026,
https://arxiv.org/abs/2612.40955).

> **Phạm vi trung thực:** lab này chỉ đọc abstract của paper. Nó
> **không** tái lập Mistral 5 Nano / Reasoning Gym, hay số 93,2%
> Pass@1 của CREMA, 63,5% score-centering đơn độc, 1,4% REINFORCE+KL
> không centering, 47,1% CISPO+router replay của tác giả. Lab tự hình
> thức hoá câu hỏi ở quy mô nhỏ nhất giải được exact: **score-centering
> gỡ đúng phần nào của lệch trainer/generator, phạt KL về reference
> (cố định hay EMA) giữ hệ ở đâu, và importance ratio trả giá gì?**

## Mô hình

- **Một token, 3 hành động**, reward `r = (1, 3/4, 0)` (tốt / trung
  bình / xấu). Ba policy: trainer `p`, generator `g` sinh mẫu
  (mặc định cũ và lệch: `g = (1/10, 4/5, 1/10)` — mê hành động trung
  bình), reference `ref` (khởi đầu đều).
- **Gradient kỳ vọng trong không gian logit** khi mẫu đến từ `g`:
  REINFORCE thường `v_a = g_a r_a − p_a E_g[r]`; score-centering
  (trừ baseline `E_g[r]`) cho `v_a = g_a (r_a − E_g[r])` — **`p`
  triệt tiêu exact**.
- **Phạt KL:** gradient KL exact là hàm siêu việt, nên lab dùng xấp
  xỉ bậc hai của nó (Pearson chi-square), hạng tử hồi phục
  `−beta (p_a/ref_a − 1)`. Nhờ đó điểm cố định có dạng đóng: **tilt
  affine của reference theo action-value của generator**. Bản bất
  đồng bộ: `ref` là EMA của trainer (hệ số `alpha`), generator cập
  nhật định kỳ mỗi `G` bước, hoặc trễ `L` bước.
- **Cập nhật trainer:** trọng số nhân `p_a (1 + eta v_a)` chuẩn hoá
  lại; trạng thái mô phỏng được chiếu mỗi bước lên lưới hữu tỉ mẫu
  số 10^4 (làm tròn largest-remainder, tất định) vì Fraction lặp
  thuần làm mẫu số phình không kiểm soát. Mọi đại lượng giải tích
  (drift, điểm cố định, ngưỡng, moment của estimator) là exact không
  chiếu; động lực mô phỏng exact theo phép chiếu đã nêu.
- **Estimator từng mẫu:** plain / centered / importance ratio
  `p_a/g_a` có clip — mean, trace variance, bias² so gradient
  on-policy đều exact.

## Phát hiện chính (hiệu chuẩn mặc định, exact)

- **Score-centering biến drift thành hằng số mù vị trí:** drift
  centred là `(3/100, 1/25, −7/100)` với *mọi* trainer `p` — và
  argmax của nó là hành động **trung bình** (`r=3/4`), không phải
  hành động tốt nhất, vì generator cũ dồn 4/5 xác suất vào đó.
  Centering gỡ sự phụ thuộc vào `p` (phần gây mất ổn định khi
  trainer/generator lệch), nhưng cái giá là drift không còn biết
  trainer đang ở đâu: chạy dài, `p` sụp về hành động trung bình
  (qua ngưỡng `p_max > 9/10` ở bước 444, reward cuối 0,7513).
- **Centering cắt phương sai estimator ~5 lần:** trace variance
  0,1600 → 0,0326 ở `p` đều; mean của estimator centred đúng bằng
  drift hằng ở trên.
- **Neo reference cố định tạo điểm cố định trong, có ngưỡng beta
  exact:** điểm cố định là tilt affine
  `p_a = ref_a (1 + (gA_a − c)/beta)`, `c = Σ ref_a gA_a`. Với
  `beta = 1/10`: `p = (13/30, 7/15, 1/10)`, reward 0,7833. Ngưỡng
  dương exact `beta* = 7/100`: dưới ngưỡng, tilt đòi xác suất âm —
  không còn điểm cố định trong, hệ chạy ra biên (sụp). Beta càng
  lớn càng bám reference đều và reward càng thấp (0,6233 ở
  `beta=1/2`): neo mạnh mua ổn định bằng reward.
- **Reference EMA chỉ trì hoãn sụp, không xoá sụp:** `alpha=1` thì
  `ref ≡ p`, phạt triệt tiêu exact, trùng hệt centred thuần;
  `alpha=0` trùng neo cố định. Ở giữa, thời điểm sụp lùi theo
  `alpha` nhỏ dần (bước 536 ở `alpha=1/5`, 853 ở `1/20`, chưa sụp
  sau 2000 bước ở `1/100` nhưng `p_max` đã 0,8528 và vẫn hướng về
  hành động trung bình) — vì neo di động theo trainer thì không còn
  điểm cố định trong nào để giữ. Ngược lại ở chân trời ngắn 48 bước,
  `alpha` lớn cho reward cao hơn (0,8280 ở `alpha=1` so 0,7477 ở
  `alpha=0`): neo yếu thắng ngắn hạn, thua dài hạn.
- **Refresh generator đổi hướng sụp:** cập nhật `g := p` mỗi
  `G=10` bước biến drift thành dạng replicator on-policy
  `p_a (r_a − E_p[r])`; hệ vẫn tập trung (sụp ở bước 108) nhưng sụp
  về hành động **tốt nhất**, reward 0,9905 sau 2000 bước. Ở 48 bước:
  không refresh 0,7869, `G=20` 0,8823, `G=10` 0,8991, `G=1` 0,9113.
  Trễ bất đồng bộ ăn mòn nhẹ: lag `L=1..20` reward 0,9113 → 0,8990.
- **REINFORCE thường không sụp trong mô hình kỳ vọng này — nó hội tụ
  về điểm lệch của generator:** điểm cố định `p ∝ g·r = (1/7, 6/7, 0)`,
  reward 11/14 ≈ 0,7857, mất hẳn support của hành động xấu. (Sụp về
  0% trong paper cần nhiễu mẫu/chuỗi dài mà mô hình kỳ vọng một
  token không có — xem giới hạn.)
- **Importance ratio mua không-bias bằng phương sai:** ratio không
  clip cho mean đúng gradient on-policy nhưng trace variance 0,7326
  (gấp ~22 lần centred); clip ở 1/2, 1, 2 cắt variance còn
  0,0338 / 0,0871 / 0,2838 đổi lấy bias² 0,0535 / 0,0363 / 0,0119.
  Hệ số phình `E_g[(p/g)²] = 1 + chi²(p‖g)` tăng 2,3611 → 9,8011
  khi trainer rời generator từ đều tới `(0,99; 0,009; 0,001)`.
- **Census 36 ô `alpha × beta × G`** (32 bước): ô tốt nhất là
  `alpha=1, beta=1/20, G=1` (reward 0,9233) — tức khi generator
  refresh liên tục, neo KL/EMA không còn việc để làm trong chân
  trời ngắn; không ô nào sụp trong 32 bước.
- **Lệch theo token cộng dồn theo chuỗi:** chi² token 0,8227 của
  policy sau refresh thành chi² chuỗi `(1+chi²)^T − 1` = 120,8 ở
  `T=8`, 1,48e4 ở `T=16`, trong khi `P(chuỗi toàn hành động tốt)`
  rơi 0,7529 → 0,0107 — phạt KL theo token phải thắng lãi kép này.

## Chạy

```bash
python3 -m unittest discover -s tests   # 30 test
python3 -m benchmarks.run               # 11 bảng, ~2 giây
```

## Giới hạn

- Chỉ đọc abstract; giao thức CREMA gốc (KL baseline, hệ số, lịch
  EMA/refresh thật) chưa đối chiếu toàn văn.
- Phạt KL được thay bằng xấp xỉ chi-square bậc hai; tilt affine là
  hệ quả của xấp xỉ đó, tilt KL exact là dạng mũ.
- Một token, reward cố định, gradient kỳ vọng (không nhiễu mẫu trong
  động lực; nhiễu chỉ đo ở moment estimator), trạng thái chiếu lưới
  10^4. Sụp do nhiễu/chuỗi/termination của paper nằm ngoài mô hình.

## English summary

Exact rational toy model of score-centering + KL-to-EMA for LLM RL
under trainer/generator mismatch, inspired by the abstract of
arXiv:2612.40955 (not a reproduction). One token, three actions,
stale generator favouring the mediocre action. Findings: centering
makes the expected drift a constant vector independent of the trainer
(and its argmax is the mediocre action), cutting estimator variance
~5x but eventually collapsing onto that action; a fixed reference
creates an interior affine-tilt fixed point with an exact positivity
threshold beta* = 7/100; an EMA reference only delays collapse
(alpha=1 is exactly unanchored); periodic generator refresh redirects
concentration onto the best action; unclipped importance ratios are
unbiased at ~22x the centred variance, clipping trades bias for
variance; token-level divergence compounds exponentially over
sequences.
