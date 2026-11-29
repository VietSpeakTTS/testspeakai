# doctiengviet — đọc tiếng Việt (TTS)

Nghiên cứu & công cụ TTS tiếng Việt: ZeroTTS (động cơ hiện tại + clone giọng) và VietSpeak-MOSS
(model nhanh tự phát triển). Ưu tiên số 1 của người dùng: **tốc độ**. Trả lời người dùng bằng tiếng Việt, ngắn gọn.

## Bộ nhớ dài hạn — `memory/`

| File | Đọc khi |
|---|---|
| `memory/TASKS.md` | bắt đầu phiên / hỏi "làm gì tiếp" |
| `memory/PROGRESS.md` | cần biết đang tới đâu |
| `memory/ARCHITECTURE.md` | cần biết file, venv, đường dẫn model/dữ liệu |
| `memory/DECISIONS.md` | **trước khi sửa code** hoặc đổi hướng |
| `memory/REQUIREMENTS.md` | chọn giữa các hướng, đánh giá "đạt" |
| `memory/BUGS.md` | gặp lỗi — tìm theo thông báo lỗi trước |
| `memory/LESSONS.md` | thiết kế thí nghiệm / trước việc chạy nhiều giờ |
| `memory/CHANGELOG.md` | cần lịch sử thay đổi file |

**Không đọc toàn bộ `memory/` mỗi lần.** Dùng bảng trên + Grep theo mã (`D-009`, `B-008`, `L-003`) để chỉ đọc phần liên quan đến nhiệm vụ.

## Quy tắc

1. **Phiên mới:** đọc `memory/TASKS.md` và mục "Trạng thái hiện tại" trong `memory/PROGRESS.md`; chỉ mở thêm file khác khi nhiệm vụ cần.
2. **Trước khi sửa code:** Grep `memory/DECISIONS.md` theo tên file/chủ đề; không làm ngược một quyết định cũ mà không ghi quyết định mới ("thay thế D-xxx").
3. **Làm xong một việc:** cập nhật `memory/PROGRESS.md` (trạng thái + nhật ký theo ngày) và tick `memory/TASKS.md`.
4. **Gặp lỗi:** ghi `memory/BUGS.md` theo mẫu `B-xxx`: triệu chứng/thông báo lỗi → nguyên nhân → cách sửa → file liên quan.
5. **Kinh nghiệm có giá trị** (số đo, bẫy, điều trái trực giác): ghi `memory/LESSONS.md` theo mẫu `L-xxx`, kèm số liệu.
6. **Nhiệm vụ chưa xong / phát sinh:** cập nhật `memory/TASKS.md` trước khi kết thúc phiên.
7. **Commit mã nguồn và bộ nhớ cùng nhau** trong cùng một commit; ghi `memory/CHANGELOG.md` khi đổi file code.
8. **Push** lên GitHub (repo private) chỉ khi người dùng cho phép. Remote: `origin` (xem `git remote -v`).
9. **Không lưu API key, mật khẩu, token, secret** trong code, bộ nhớ hay commit. Không commit dữ liệu giọng/model (đã có `.gitignore`).
10. **Sau khi context bị compact:** đọc lại `memory/TASKS.md` + trạng thái trong `memory/PROGRESS.md`, rồi các mục DECISIONS/BUGS liên quan đến việc đang dở.
11. **Đường dẫn Windows / dấu `\`:** không viết `\` trong heredoc hay chuỗi Python thường (`\v`, `\t`, `\1` thành ký tự điều khiển — B-005, B-016). Dùng `/`, chuỗi `r"..."` trong file viết bằng Write/Edit; sau khi ghi file bằng script, kiểm: `grep -rlP '[\x00-\x08\x0b\x0c\x0e-\x1f]' memory tools research`.

## Định dạng bộ nhớ (tương thích Obsidian)
- Mỗi file có YAML frontmatter (`title`, `tags`, `updated`) — cập nhật `updated` khi sửa.
- Liên kết chéo bằng `[[FILE]]` hoặc `[[FILE#D-009 — …]]`; callout `> [!info]`, `> [!warning]`.
- Mục mới thêm vào CUỐI theo số thứ tự tăng dần; không đánh số lại mục cũ.
- Ngày tuyệt đối dạng `YYYY-MM-DD`.

## Lệnh hay dùng
- ZeroTTS đọc: `.venv-zerotts\Scripts\python test_zerotts.py <giọng>`
- Clone giọng: `.venv-zerotts\Scripts\python tools\clone_voice.py mau.wav --name <ma_giong> --display "Tên"`
- v1 đọc: `.venv-tts\Scripts\python research\moss_vietspeak\synth_v1.py <ckpt> "văn bản" -o ra.wav`
- MFA: `/c/Users/Admin/miniforge3/Scripts/conda.exe run --no-capture-output -n mfa mfa ... --no_use_mp -j 4`
