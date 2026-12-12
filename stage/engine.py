from mesh import *
from PIL import Image, ImageFont, ImageDraw
import ctypes as ct
from pathlib import Path
import cv2 as cv

cv.setNumThreads(3)


def atlas():
    im = Image.new("L", (2048, 2048))
    d = ImageDraw.Draw(im)

    @lru_cache(None)
    def font(k):
        return ImageFont.truetype("/System/Library/Fonts/SFNSMono.ttf", k)

    def text(x, y, t, k=22, c=255):
        d.text((x, y), t, font=font(k), fill=c, anchor="lt")

    for r in [24, 32, 37]:
        d.ellipse([124 - r, 101 - r, 124 + r, 101 + r], outline=255, width=2)
    text(100, 83, "19", 35)
    text(68, 156, "MINISTRY", 14)
    for j, l in enumerate(
        ["REF 1.48", "SET 9 / F", "HOLD", "19 / 84", "UNIT 271", "KEY 039", "RELAY"]
    ):
        text(56, 221 + j * 24, l, 14)
    d.rectangle([43, 390, 266, 486], outline=220, width=3)
    text(55, 400, "DATE   1.26.84", 22)
    text(55, 427, "TIME   09.18", 22)
    text(55, 454, "POLICE MONITOR", 21)
    for j, t in enumerate(["INFORMATION", "MINISTRY OF TRUTH", "SECTOR A / 23", "ROOM 101"]):
        text(50, 494 + 21 * j, t, 17)
    d.rectangle([887, 463, 963, 497], outline=255, width=4)
    text(906, 466, "13", 27)
    for j, t in enumerate(
        [
            "SCREEN A",
            "THE ASSEMBLY",
            "RELAY 01",
            "PHASE LOCK",
            "SIGNAL RECEIVED",
            "CAMERA ONE",
            "BROADCAST ACTIVE",
            "ARCHIVE 1984",
            "CHANNEL FOUR",
            "CENTRAL HALL",
            "ON AIR",
            "END OF SIGNAL",
        ]
    ):
        text(1040, 11 + 64 * j, t, min(39, round(1530 / len(t))))
    for j, t in enumerate(
        [
            "VIDEO TRANSMISSION",
            "INTERIOR    04",
            "CARRIER / STABLE",
            "CENTRAL HALL",
            "CHANNEL / 19",
            "RECEIVER SYNC",
            "SIGNAL STRENGTH",
            "LUMINANCE",
            "PHASE CONTROL",
            "SYSTEM CLOCK",
            "INPUT 1",
            "OUTPUT 2",
            "STANDBY",
            "ON AIR",
        ]
    ):
        text(20, 809 + j * 45, t, 34, 174)
    d.rounded_rectangle([1212, 843, 1548, 1351], 33, outline=255, width=15)
    d.rounded_rectangle([1241, 887, 1518, 1108], 19, outline=180, width=10)
    d.line([1414, 1194, 1521, 1194], fill=255, width=12)
    d.rectangle([1245, 1208, 1281, 1244], fill=255)
    d.line([1230, 1273, 1530, 1273], fill=255, width=10)
    # Curves on the screen print are distinct from the six-ink end mark.
    d.line(
        [
            (1164, 1147),
            (1149, 1144),
            (1137, 1155),
            (1112, 1147),
            (1099, 1151),
            (1096, 1177),
            (1104, 1202),
            (1119, 1225),
            (1134, 1230),
            (1149, 1223),
            (1164, 1225),
            (1177, 1214),
            (1188, 1192),
            (1177, 1180),
            (1175, 1166),
            (1181, 1156),
            (1164, 1147),
        ],
        fill=231,
        width=8,
        joint="curve",
    )
    d.line([(1136, 1145), (1142, 1132), (1156, 1127)], fill=226, width=8)

    return np.array(im)


def ptr(x):
    return ct.c_void_p(x.ctypes.data) if x is not None else None


class Film:
    def __init__(self, width=960, ss=1):
        self.w = width
        self.h = width * 3 // 4
        self.ss = ss
        self.lib = ct.CDLL("./studio.dylib")
        self.cache = {}
        at = atlas()
        self.lib.start(width, ss, ptr(at))
        self.actors = {}

    def add(self, mesh, m=I, level=1, jaw=0, gaze=0, wind=0, cast=True):
        key = (mesh, cast)
        self.actors.setdefault(key, []).append((m, level, jaw, gaze, wind))

    def draw(
        self,
        frame,
        scene,
        eye,
        target,
        height,
        mode=0,
        focus=None,
        lens=9,
        key=(0.8, 0.65, 0.23),
        strength=1.28,
        fill=(0.102, 0.135, 0.196, 0.06),
        fog=(0.23, 0.32, 0.49, 0.05),
        exposure=1,
        bloom=0.44,
        blur=0,
        aux=(0, 0, 0.5),
        extent=2,
        anchor=None,
        screen=None,
        roll=0,
        cam=None,
        shift=(0.0, 0.0),
    ):
        cmd = []
        cnt = 0
        tris = 0
        bundle = []
        for (mesh, shadow), pack in self.actors.items():
            token = getattr(mesh, "slot", mesh)
            if token not in self.cache:
                b, t = mesh.done()
                idx = self.lib.upload(len(b), len(t), ptr(b), ptr(t))
                self.cache[token] = idx
            elif token is not mesh:
                b, t = mesh.done()
                self.lib.refresh(self.cache[token], len(b), ptr(b))
            cmd.append((self.cache[token], cnt, len(pack), int(shadow)))
            cnt += len(pack)
            tris += len(mesh.t[0]) * len(pack)
            bundle.extend(pack)
        if hasattr(self, "extra"):
            bundle.extend((m, 1, 0, 0, 0) for m in self.extra)
            cnt += len(self.extra)
            del self.extra
        self.actors = {}
        self.stats = cnt, tris
        inst = np.empty((cnt, 20), dtype="f")
        for i, (m, l, j, g, w) in enumerate(bundle):
            inst[i, :16] = m.T.ravel()
            inst[i, 16:] = l, j, g, w
        cmds = np.array(cmd, "i")
        key = unit(np.array(key))
        eye = a(eye)
        target = a(target)
        if anchor is None:
            anchor = target
        if cam is None:
            cam = look(eye, target, roll)
        dist = np.linalg.norm(eye - target)
        if not focus:
            focus = dist
        light = look(anchor + key * extent, anchor)
        shadow = np.diag([1 / extent, 1 / extent, -0.5 / extent, 1]) @ np.linalg.inv(light)
        config = np.ascontiguousarray(
            np.r_[
                np.linalg.inv(cam).T.ravel(),
                shadow.T.ravel(),
                eye,
                dist / height,
                self.w,
                self.h,
                self.ss,
                mode,
                frame,
                scene,
                focus,
                lens,
                key,
                strength,
                fill,
                fog,
                exposure,
                bloom,
                *shift,
                aux[0],
                extent * 0.00063,
                aux[1],
                aux[2],
            ],
            dtype="f",
        )
        assert len(config) == 64
        rgba = np.empty((self.h, self.w, 4), "uint8")
        self.lib.draw(ptr(config), len(cmd), ptr(cmds), cnt, ptr(inst), ptr(screen), ptr(rgba))
        return rgba
