"""Dùng chung cho synth.py (v0) và synth_v1.py — KHÔNG import model.py để tránh trùng tên với VietSpeak."""
import numpy as np
import librosa

SONTINH = """Ngày xưa, vào đời Hùng Vương thứ mười tám, nhà vua có một người con gái tên là Mị Nương, người đẹp như hoa, tính nết hiền dịu.
Vua cha muốn kén cho con một người chồng thật xứng đáng.
Một hôm, có hai chàng trai đến cầu hôn.
Một người ở vùng núi Tản Viên, tên là Sơn Tinh, có tài lạ: vẫy tay về phía đông, phía đông nổi cồn bãi; vẫy tay về phía tây, phía tây mọc lên từng dãy núi đồi.
Người kia ở miền biển, tên là Thủy Tinh, tài năng cũng không kém: gọi gió, gió đến; hô mưa, mưa về.
Vua Hùng không biết chọn ai, bèn ra điều kiện: ai đem sính lễ đến trước thì được rước Mị Nương về làm vợ.
Sính lễ gồm một trăm ván cơm nếp, một trăm nệp bánh chưng, voi chín ngà, gà chín cựa, ngựa chín hồng mao.
Sáng hôm sau, Sơn Tinh đến trước, mang đủ lễ vật và rước Mị Nương về núi.
Thủy Tinh đến sau, không lấy được vợ, nổi giận đùng đùng, đem quân đuổi theo đòi cướp Mị Nương.
Thần hô mưa, gọi gió, làm thành giông bão rung chuyển cả đất trời, dâng nước sông cuồn cuộn đánh Sơn Tinh.
Nước ngập ruộng đồng, ngập nhà cửa, nước dâng lên lưng đồi, sườn núi.
Sơn Tinh không hề nao núng, dùng phép lạ bốc từng quả đồi, dời từng dãy núi, dựng thành lũy đất ngăn chặn dòng nước lũ.
Nước sông dâng lên bao nhiêu, đồi núi cao lên bấy nhiêu.
Cuối cùng, Thủy Tinh đuối sức, đành phải rút quân về.
Từ đó, oán nặng thù sâu, năm nào Thủy Tinh cũng làm mưa gió, bão lụt dâng nước đánh Sơn Tinh, nhưng lần nào cũng phải thua mà rút về."""


def hf_ratio(y, sr=48000):
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=480)) ** 2
    f = librosa.fft_frequencies(sr=sr, n_fft=2048)
    return S[(f >= 4000) & (f < 16000)].sum() / (S.sum() + 1e-9)
