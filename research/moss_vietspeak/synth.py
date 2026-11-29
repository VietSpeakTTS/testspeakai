"""Đọc văn bản bằng VietSpeak-MOSS + đo tốc độ / độ "đục".

  .venv-tts\\Scripts\\python research\\moss_vietspeak\\synth.py data\\nho_ngot_ngao\\ckpt\\last.pt "Xin chào." -o ra.wav
  .venv-tts\\Scripts\\python research\\moss_vietspeak\\synth.py <ckpt> --sontinh -o son_tinh.wav
  .venv-tts\\Scripts\\python research\\moss_vietspeak\\synth.py <ckpt> --eval data\\nho_ngot_ngao   (so với bản thu thật)
Tuỳ chọn: --steps (số bước flow, mặc định 8) --temp (0.8) --pace (>1 chậm hơn) --cpu
"""
import argparse, json, os, re, sys, time
import numpy as np, torch, soundfile as sf, librosa
from transformers import AutoModel

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, r"D:\phanmem\claude\LearningAI\shared")
from model import VietSpeakMOSS                                           # noqa: E402
from vietspeak.frontend.phonemizer.g2p import text_to_phonemes           # noqa: E402
from vietspeak.frontend.normalizer.normalizer import Normalizer          # noqa: E402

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


class Reader:
    def __init__(self, ckpt, device):
        self.dev = device
        ck = torch.load(ckpt, map_location=device, weights_only=False)
        self.model = VietSpeakMOSS().to(device).eval()
        self.model.load_state_dict(ck["model"])
        self.mean, self.std = ck["mean"].to(device), ck["std"].to(device)
        self.step = ck["step"]
        self.moss = AutoModel.from_pretrained(r"D:\models\moss-audio-tokenizer-nano",
                                              trust_remote_code=True).eval().to(device)
        self.norm = Normalizer()

    def syl_tensors(self, text):
        p = text_to_phonemes(" ".join(t.text for t in self.norm.normalize(text)))
        order, S = [], {}
        for ph, tn, ps, bd, si in zip(p.ph_ids, p.tones, p.pos, p.bnd, p.syl_idx):
            if si not in S:
                S[si] = {"slots": [0] * 5, "tone": tn, "bnd": min(bd, 4)}; order.append(si)
            S[si]["slots"][min(ps, 4)] = ph
        f = lambda k: torch.tensor([[S[i][k] for i in order]], device=self.dev)
        return f("slots"), f("tone"), f("bnd")

    @torch.no_grad()
    def decode(self, z):                                   # z (1,T,512) chuẩn hoá -> sóng âm 48 kHz
        s = (z[0] * self.std + self.mean).T[None]          # (1,512,T)
        a = self.moss.quantizer.output_proj(s).float()
        L = torch.tensor([a.shape[-1]], device=self.dev)
        for mod in self.moss.decoder:
            a, L = mod(a, L)
        a, L = self.moss._restore_channels_from_codec(a, L)
        return a[0].mean(0).float().cpu().numpy()

    @torch.no_grad()
    def say(self, text, steps=8, temp=0.8, pace=1.0, durs=None):
        sl, tn, bd = self.syl_tensors(text)
        z, d = self.model.generate(sl, tn, bd, steps=steps, temp=temp, pace=pace, durs=durs)
        return self.decode(z)


def hf_ratio(y, sr=48000):
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=480)) ** 2
    f = librosa.fft_frequencies(sr=sr, n_fft=2048)
    return S[(f >= 4000) & (f < 16000)].sum() / (S.sum() + 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt"); ap.add_argument("text", nargs="?")
    ap.add_argument("-o", "--out", default="ra.wav")
    ap.add_argument("--sontinh", action="store_true"); ap.add_argument("--eval")
    ap.add_argument("--steps", type=int, default=8); ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--pace", type=float, default=1.0); ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    dev = "cpu" if a.cpu or not torch.cuda.is_available() else "cuda"
    r = Reader(a.ckpt, dev)
    print(f"checkpoint bước {r.step} | {dev}")

    if a.eval:                                             # so độ sáng dải cao với bản thu thật
        man = [json.loads(l) for l in open(os.path.join(a.eval, "prep", "manifest.jsonl"), encoding="utf-8")]
        hs, hg = [], []
        for m in man[-20:]:
            y = r.say(m["text"], a.steps, a.temp)
            g, _ = librosa.load(os.path.join(a.eval, "raw", m["id"] + ".wav"), sr=48000)
            hs.append(hf_ratio(y)); hg.append(hf_ratio(g))
        print(f"HF 4-16k: tổng hợp {np.mean(hs)*100:.2f}% | thật {np.mean(hg)*100:.2f}% | tỉ lệ {np.mean(hs)/np.mean(hg):.2f}")
        return

    text = SONTINH if a.sontinh else a.text
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n", text) if s.strip()]
    r.say("Xin chào.", a.steps, a.temp)                    # khởi động
    if dev == "cuda": torch.cuda.synchronize()
    t0 = time.time(); parts = []
    for s in sents:
        parts += [r.say(s, a.steps, a.temp, a.pace), np.zeros(int(48000 * 0.35), np.float32)]
    if dev == "cuda": torch.cuda.synchronize()
    el = time.time() - t0
    y = np.concatenate(parts); dur = len(y) / 48000
    sf.write(a.out, y, 48000)
    print(f"{len(sents)} câu, {dur:.1f}s audio, mất {el:.2f}s -> {el/dur:.3f} giây/giây audio | HF {hf_ratio(y)*100:.2f}% -> {a.out}")


if __name__ == "__main__":
    main()
