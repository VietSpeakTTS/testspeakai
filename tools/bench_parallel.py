"""Đo thông lượng ZeroTTS khi chạy N tiến trình song song (mỗi tiến trình đọc 1 phần câu)."""
import sys, time
from concurrent.futures import ProcessPoolExecutor
SENTS = [
 "Ngày xưa, vào đời Hùng Vương thứ mười tám, nhà vua có một người con gái tên là Mị Nương.",
 "Vua cha muốn kén cho con một người chồng thật xứng đáng.",
 "Một người ở vùng núi Tản Viên, tên là Sơn Tinh, có tài lạ.",
 "Người kia ở miền biển, tên là Thủy Tinh, tài năng cũng không kém.",
 "Sáng hôm sau, Sơn Tinh đến trước, mang đủ lễ vật và rước Mị Nương về núi.",
 "Thủy Tinh đến sau, không lấy được vợ, nổi giận đùng đùng.",
 "Nước sông dâng lên bao nhiêu, đồi núi cao lên bấy nhiêu.",
 "Cuối cùng, Thủy Tinh đuối sức, đành phải rút quân về.",
]
_tts = None
def init(th):
    global _tts
    from zerotts import ZeroTTS
    _tts = ZeroTTS(r"D:\models\zerotts", intra_op_num_threads=th)
def run(s):
    a = _tts.synthesize(s, voice="maichi")
    return a.size / _tts.sample_rate
if __name__ == "__main__":
    workers, th = int(sys.argv[1]), int(sys.argv[2])
    with ProcessPoolExecutor(workers, initializer=init, initargs=(th,)) as ex:
        list(ex.map(run, ["Xin chào."] * workers))          # khởi động
        t = time.time(); dur = sum(ex.map(run, SENTS)); el = time.time() - t
    print(f"{workers} tiến trình x {th} luồng: {dur:.1f}s audio / {el:.1f}s -> RTF {el/dur:.2f}")
