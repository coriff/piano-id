"""piano-id: find the brand and model of a piano from a recording.

    piano-id recording.mp3
    piano-id folder/ --json

    from piano_id import PianoID
    PianoID().identify("recording.mp3")
"""
import argparse
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

__version__ = "1.0.0"
MODEL_FILE = "piano-id.safetensors"
MODEL_URL = f"https://github.com/coriff/piano-id/releases/download/v{__version__}/{MODEL_FILE}"
MODEL_SHA256 = "03212b916303b4185932a4ac0e10121344310a67ade30711557f32d0ab7093d2"

SR = 16000
WINDOW = 10 * SR          # the recording is analysed in 10 s windows
MAX_WINDOWS = 24
MAX_SECONDS = 900
MIN_CONFIDENCE = 0.5
EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".opus", ".aac", ".aif", ".aiff",
              ".mp4", ".mov", ".wma", ".webm", ".mkv", ".caf"}


# --- audio and model files ---------------------------------------------------

def load_audio(path):
    """Any audio or video file -> mono 16 kHz float32."""
    if not os.path.isfile(path):
        raise ValueError("file not found")
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    r = subprocess.run([ffmpeg, "-nostdin", "-v", "error", "-i", str(path), "-vn", "-t", str(MAX_SECONDS),
                        "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"], capture_output=True)
    if r.returncode or not r.stdout:
        raise ValueError("not a readable audio or video file")
    return np.frombuffer(r.stdout, "<i2").astype("float32") / 32768


def find_model():
    """Model next to this file, in the current folder or in the cache; downloaded otherwise."""
    cache = Path(os.environ.get("PIANO_ID_HOME", Path.home() / ".cache" / "piano-id")) / __version__
    for folder in (Path(__file__).resolve().parent, Path.cwd(), cache):
        if (folder / MODEL_FILE).is_file():
            return folder / MODEL_FILE
    cache.mkdir(parents=True, exist_ok=True)
    part = cache / (MODEL_FILE + ".part")
    digest, done = hashlib.sha256(), 0
    with urllib.request.urlopen(MODEL_URL) as r, open(part, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        while block := r.read(1 << 20):
            f.write(block)
            digest.update(block)
            done += len(block)
            if total:
                print(f"\rDownloading the model: {100 * done // total}%", end="", file=sys.stderr)
    print(file=sys.stderr)
    if digest.hexdigest() != MODEL_SHA256:
        part.unlink()
        raise RuntimeError("the downloaded model is incomplete, please try again")
    part.replace(cache / MODEL_FILE)
    return cache / MODEL_FILE


def read_safetensors(path):
    with open(path, "rb") as f:
        head = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
        body = bytearray(f.read())
    types = {"F32": torch.float32, "F16": torch.float16, "I64": torch.int64}
    meta = json.loads(head.pop("__metadata__")["info"])
    tensors = {}
    for name, t in head.items():
        a, b = t["data_offsets"]
        tensors[name] = torch.frombuffer(body, dtype=types[t["dtype"]], offset=a,
                                         count=int(np.prod(t["shape"]))).reshape(t["shape"])
    return tensors, meta


# --- 1. solo piano detector (Audio Spectrogram Transformer) -------------------

class Block(nn.Module):
    def __init__(self, d=768):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d, eps=1e-12), nn.LayerNorm(d, eps=1e-12)
        self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))
        self.f1, self.f2 = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(self, x):
        h = self.n1(x)
        q, k, v = (m(h).unflatten(-1, (12, 64)).transpose(1, 2) for m in (self.q, self.k, self.v))
        x = x + self.o(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2))
        return x + self.f2(F.gelu(self.f1(self.n2(x))))


class Tagger(nn.Module):
    def __init__(self, n_labels, d=768):
        super().__init__()
        self.cls = nn.Parameter(torch.zeros(1, 2, d))
        self.pos = nn.Parameter(torch.zeros(1, 1214, d))
        self.patch = nn.Conv2d(1, d, 16, 10)
        self.blocks = nn.ModuleList(Block(d) for _ in range(12))
        self.norm, self.head_norm = nn.LayerNorm(d, eps=1e-12), nn.LayerNorm(d, eps=1e-12)
        self.head = nn.Linear(d, n_labels)
        self.register_buffer("mel", torch.zeros(128, 257))

    def fbank(self, x):
        x = x - x.mean(1, keepdim=True)
        f = x.unfold(1, 400, 160)
        f = f - f.mean(2, keepdim=True)
        f = torch.cat([f[..., :1] * 0.03, f[..., 1:] - 0.97 * f[..., :-1]], 2)
        f = torch.fft.rfft(f * torch.hann_window(400, periodic=False, device=x.device), 512).abs() ** 2
        f = (f @ self.mel.float().T).clamp(min=torch.finfo(torch.float32).eps).log()
        return (F.pad(f, (0, 0, 0, 1024 - f.shape[1])) + 4.2677393) / (2 * 4.5689974)

    def forward(self, x):
        h = self.patch(self.fbank(x).to(self.pos.dtype)[:, None].transpose(2, 3)).flatten(2).transpose(1, 2)
        h = torch.cat([self.cls.expand(len(h), -1, -1), h], 1) + self.pos
        for b in self.blocks:
            h = b(h)
        return torch.sigmoid(self.head(self.head_norm(self.norm(h)[:, :2].mean(1))).float())


def solo_piano(p, labels):
    """Indices of the windows that contain solo piano."""
    p = {name: p[:, i] for i, name in enumerate(labels)}
    piano = p["Piano"]
    ok = (piano >= .25) & (p["Speech"] < .12) & (p["Singing"] < .1) & (p["Silence"] < .3)
    for name in ("Guitar", "Drum", "Orchestra", "Violin, fiddle", "Synthesizer", "Organ", "Applause",
                 "Bass guitar", "Flute", "Drum kit"):
        ok &= p[name] < .15
    for name in ("Electric piano", "Harpsichord"):
        ok &= p[name] < np.maximum(.2, .6 * piano)
    return np.where(ok)[0]


# --- 2. note transcription (CRNN) ---------------------------------------------

class Conv(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.conv1, self.conv2 = nn.Conv2d(a, b, 3, 1, 1, bias=False), nn.Conv2d(b, b, 3, 1, 1, bias=False)
        self.bn1, self.bn2 = nn.BatchNorm2d(b, eps=.01), nn.BatchNorm2d(b, eps=.01)

    def forward(self, x):
        return F.avg_pool2d(F.relu(self.bn2(self.conv2(F.relu(self.bn1(self.conv1(x)))))), (1, 2))


class Acoustic(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_block1, self.conv_block2 = Conv(1, 48), Conv(48, 64)
        self.conv_block3, self.conv_block4 = Conv(64, 96), Conv(96, 128)
        self.fc5, self.bn5 = nn.Linear(1792, 768, bias=False), nn.BatchNorm1d(768)
        self.gru = nn.GRU(768, 256, 2, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(512, 88)

    def forward(self, x):
        x = self.conv_block4(self.conv_block3(self.conv_block2(self.conv_block1(x))))
        x = F.relu(self.bn5(self.fc5(x.transpose(1, 2).flatten(2)).transpose(1, 2)).transpose(1, 2))
        return torch.sigmoid(self.fc(self.gru(x)[0]))


class Transcriber(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mel", torch.zeros(1025, 229))
        self.bn0 = nn.BatchNorm2d(229, eps=.01)
        self.frame_model, self.reg_onset_model = Acoustic(), Acoustic()
        self.reg_offset_model, self.velocity_model = Acoustic(), Acoustic()
        self.reg_onset_gru = nn.GRU(176, 256, 1, batch_first=True, bidirectional=True)
        self.frame_gru = nn.GRU(264, 256, 1, batch_first=True, bidirectional=True)
        self.reg_onset_fc, self.frame_fc = nn.Linear(512, 88), nn.Linear(512, 88)

    def forward(self, x):
        w = torch.hann_window(2048, device=x.device)
        x = torch.stft(x, 2048, 160, window=w, pad_mode="reflect", return_complex=True).abs() ** 2
        x = 10 * torch.log10((x.transpose(1, 2) @ self.mel).clamp(min=1e-10))
        x = self.bn0(x.transpose(1, 2)[..., None]).permute(0, 3, 2, 1)
        frame, onset = self.frame_model(x), self.reg_onset_model(x)
        offset, velocity = self.reg_offset_model(x), self.velocity_model(x)
        onset = torch.sigmoid(self.reg_onset_fc(self.reg_onset_gru(torch.cat([onset, onset ** .5 * velocity], 2))[0]))
        frame = torch.sigmoid(self.frame_fc(self.frame_gru(torch.cat([frame, onset, offset], 2))[0]))
        return frame, onset, velocity

    def notes(self, x):
        """-> list of (window, onset in s, duration in s, MIDI pitch, velocity)"""
        frame, onset, velocity = (o.cpu().numpy() for o in self(x))
        before, after = np.pad(onset, ((0, 0), (1, 0), (0, 0)))[:, :-1], np.pad(onset, ((0, 0), (0, 1), (0, 0)))[:, 1:]
        out = []
        for b, t, p in zip(*np.where((onset > .3) & (onset >= before) & (onset > after))):
            f = frame[b, t + 3:t + 110, p]
            end = np.argmax(f < .25) if (f < .25).any() else len(f)
            if end >= 15:
                out.append((int(b), t / 100, (end + 3) / 100, int(p) + 21, float(velocity[b, t, p])))
        return out


# --- 3. physical fingerprint: string inharmonicity of every key ----------------

def fingerprint(x, notes, bins=192, win=8192, nfft=65536):
    """For each of the 73 lowest keys, how well each inharmonicity B explains the partials
    f_n = n f0 sqrt(1 + B n^2). -> (73, bins) scores and the number of notes used per key."""
    dev = x.device
    score, count, keys = np.zeros((73, bins), "float32"), np.zeros(73, "float32"), {}
    for b, onset, dur, midi, vel in notes:
        a = int((onset + .04) * SR)
        if midi <= 93 and dur > .18 and a + 4000 <= x.shape[1]:
            keys.setdefault(midi, []).append((min(dur, 1.) * (vel + .1), b, a))
    x = F.pad(x, (0, win))
    hann = torch.hann_window(win, device=dev)
    B = torch.tensor(np.exp(np.linspace(np.log(2e-5), np.log(4e-2), bins)), dtype=torch.float32, device=dev)
    cents = torch.arange(-48, 48.1, 1., device=dev)
    for midi, occ in keys.items():
        occ = sorted(occ, reverse=True)[:32]
        s = torch.fft.rfft(torch.stack([x[b, a:a + win] for _, b, a in occ]) * hann, nfft).abs()
        s = torch.log(s + 1e-4 * s.amax(1, keepdim=True) + 1e-7)
        s = (s - F.avg_pool1d(s[:, None], 401, 1, 200)[:, 0]).clamp(-.5, 3.5).mean(0)
        f0 = 440 * 2 ** ((midi - 69) / 12)
        n = torch.arange(1, max(int(min(24, 7500 / f0)), 3) + 1, device=dev, dtype=torch.float32)
        f = f0 * 2 ** (cents / 1200)[:, None, None] * n * torch.sqrt((1 + B[:, None] * n ** 2) / (1 + B[:, None]))
        i = f * nfft / SR
        ok = i < nfft // 2 - 1
        i = i.clamp(max=nfft // 2 - 1)
        lo = i.floor().long()
        t = i - lo
        j = ((s[lo] * (1 - t) + s[lo + 1] * t) * ok).sum(-1) / ok.sum(-1)
        score[midi - 21], count[midi - 21] = j.amax(0).cpu().numpy(), len(occ)
    return score, count


def normalise(p, count, mean):
    def unit(a):
        return a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-6)
    x = np.pad(p - p.mean(1, keepdims=True), ((0, 0), (4, 4)), mode="symmetric")
    g = np.exp(-.5 * np.arange(-4, 5) ** 2)
    x = unit(np.stack([np.convolve(r, g / g.sum(), "valid") for r in x]))
    x = np.exp(x / x.max(1, keepdims=True).clip(1e-6) * 14)
    x = unit(unit(x - x.mean(1, keepdims=True)) - mean)
    return x * np.sqrt(np.minimum(count, 16))[:, None]


# --- 4. comparison with the reference fingerprints ------------------------------

class PianoID:
    def __init__(self, model=None, device=None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self.device = device
        t, self.info = read_safetensors(model or find_model())

        def part(name):
            return {k[len(name) + 1:]: v.float() for k, v in t.items() if k.startswith(name + ".")}
        self.tagger = Tagger(len(self.info["labels"]))
        self.tagger.load_state_dict(part("tagger"))
        self.tagger.eval().to(device)
        if device != "cpu":
            self.tagger.half()
        self.transcriber = Transcriber()
        self.transcriber.load_state_dict(part("transcriber"))
        self.transcriber.eval().to(device)
        self.m = part("match")
        self.brand_of, self.model_of = t["ref.brand"].numpy(), t["ref.model"].numpy()
        self.ref = self._embed(self.m["ref"])
        self.ref_norm = (self.ref.pow(2).sum(2) + 1e-8).sqrt()

    def _embed(self, x):
        n, k, b = x.shape
        h = F.conv1d(x.reshape(n * k, 1, b), self.m["conv"], padding=4).view(n, k, b)
        return h * torch.exp(self.m["key"])[None, :, None] * torch.exp(self.m["bin"])[None]

    def _similarity(self, x):
        q = self._embed(torch.from_numpy(x.astype("float32"))[None])
        n = (q.pow(2).sum(2) + 1e-8).sqrt() @ self.ref_norm.T
        s = (q.flatten(1) @ self.ref.flatten(1).T) / (n + 1e-6) * (n / 60).clamp(max=1).sqrt()
        return s[0].numpy()

    @staticmethod
    def _vote(s, label, n):
        """Weighted vote of the 10 closest references, corrected for how common each label is."""
        s = np.where(label >= 0, s, -9)
        j = s.argsort()[::-1][:10]
        v = np.full(n, 1e-4)
        np.add.at(v, label[j], np.exp(20 * (s[j] - s[j[0]])) / np.sqrt(np.bincount(label[label >= 0], minlength=n)[label[j]] + 1))
        return v / v.sum()

    @staticmethod
    def _confidence(weights, votes, s, count, agree):
        v, s = np.sort(votes)[::-1], np.sort(s)[::-1]
        f = [v[0], v[0] - v[1], s[0], s[:5].mean(), np.log(count.sum()), (count > 0).mean(), agree]
        return float(1 / (1 + np.exp(-(np.dot(weights[0], f) + weights[1]))))

    @torch.inference_mode()
    def identify(self, audio):
        """audio: path of a file, or mono 16 kHz float array."""
        x = load_audio(audio) if isinstance(audio, (str, os.PathLike)) else np.asarray(audio, "float32")
        n = max(1, (len(x) + WINDOW // 4) // WINDOW)
        x = np.pad(x[:n * WINDOW], (0, max(0, n * WINDOW - len(x)))).reshape(n, WINDOW)
        x = torch.from_numpy(x.astype("float32"))
        tags = torch.cat([self.tagger(b.to(self.device)).cpu() for b in x.split(8)]).numpy()
        keep = solo_piano(tags, self.info["labels"])
        result = dict(brand=None, brand_confidence=0., model=None, model_confidence=0.,
                      brand_candidates=[], model_candidates=[], piano_seconds=10 * len(keep), notes=0)
        if len(keep) > MAX_WINDOWS:
            keep = keep[np.linspace(0, len(keep) - 1, MAX_WINDOWS).round().astype(int)]
        if not len(keep):
            return result
        x = x[keep].to(self.device)
        notes = [(8 * i + b, *r) for i, c in enumerate(x.split(8)) for b, *r in self.transcriber.notes(c)]
        p, count = fingerprint(x, notes)
        result["notes"] = int(count.sum())
        if not result["notes"]:
            return result
        s = self._similarity(normalise(p, count, self.m["mean"].numpy()))
        brands, models = self.info["brands"], self.info["models"]
        vb, vm = self._vote(s, self.brand_of, len(brands)), self._vote(s, self.model_of, len(models))
        tb, tm = [brands[i] for i in vb.argsort()[::-1][:3]], [models[i] for i in vm.argsort()[::-1][:3]]
        agree = tm[0].startswith(tb[0] + " ")
        cb = self._confidence(self.info["brand_confidence"], vb, s, count, agree)
        cm = self._confidence(self.info["model_confidence"], vm, s, count, agree)
        result.update(brand_confidence=round(cb, 3), model_confidence=round(cm, 3), brand_candidates=tb, model_candidates=tm)
        if cb >= MIN_CONFIDENCE:
            result["brand"] = tb[0]
        if cm >= MIN_CONFIDENCE and (agree or cb < MIN_CONFIDENCE):
            result["model"] = tm[0]
        return result


# --- command line ----------------------------------------------------------------

def show(name, r):
    print(f"\n{name}")
    if "error" in r:
        return print(f"  {r['error']}")
    if not r["notes"]:
        return print("  no solo piano found")
    for key in ("brand", "model"):
        c, conf = r[key + "_candidates"], f"{100 * r[key + '_confidence']:.0f}%"
        if r[key]:
            print(f"  {key.capitalize()}: {r[key]} ({conf})   then: {', '.join(c[1:])}")
        else:
            print(f"  {key.capitalize()}: not sure   best guess: {c[0]} ({conf})")
    if r["notes"] < 150:
        print("  Short recording: two minutes or more of piano gives better results")


def main():
    a = argparse.ArgumentParser(prog="piano-id", description="Find the brand and model of a piano from a recording.")
    a.add_argument("files", nargs="+", help="audio or video files, or folders")
    a.add_argument("--json", action="store_true", help="print the results as JSON")
    a.add_argument("--device", help="cpu, cuda or mps (default: automatic)")
    a = a.parse_args()
    files = []
    for f in map(Path, a.files):
        files += sorted(p for p in f.rglob("*") if p.suffix.lower() in EXTENSIONS) if f.is_dir() else [f]
    if not files:
        sys.exit("no audio file found")
    piano, out, failed = PianoID(device=a.device), {}, False
    for f in files:
        try:
            r = piano.identify(f)
        except ValueError as e:
            r, failed = dict(error=str(e)), True
        out[str(f)] = r
        if not a.json:
            show(f.name, r)
    if a.json:
        print(json.dumps(out, indent=2, ensure_ascii=False))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
