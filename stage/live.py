"""Realtime silent 3D inspector. The source film and rendered movies are never opened."""

from film import *
from inspection import studied, isolate
from portrait_archive import solo
from closeup import featured, detail
from fonts import ft, inks

w = 960
h = 720
segments = [
    (415, 428, "Runner"),
    (521, 576, "The chase"),
    (765, 837, "Centre aisle"),
    (943, 959, "Windup"),
    (972, 1011, "The turn"),
    (1058, 1112, "Release"),
    (1112, 1142, "Flight"),
    (1142, 1205, "Impact"),
    (1205, 1265, "Front row"),
    (1265, 1423, "Aftermath"),
    (18, 91, "Block 14"),
    (91, 105, "Transition"),
    (105, 183, "The tunnel"),
    (183, 196, "First sight"),
    (196, 274, "The line"),
    (274, 295, "Guards"),
    (295, 377, "March"),
    (377, 415, "Footfalls"),
    (428, 521, "Assembly"),
    (576, 653, "Front row"),
    (653, 693, "The screen"),
    (693, 765, "Gallery"),
    (837, 862, "Pursuit"),
    (862, 943, "Address"),
    (959, 972, "The guards"),
    (1011, 1058, "Speaker"),
]
segments.sort()
modes = ["LIT", "CLAY", "WIRE", "NORMALS", "DEPTH"]


@lru_cache(120)
def footer(mode):
    im = Image.new("RGB", (w, 57), (16, 18, 22))
    d = ImageDraw.Draw(im)
    for i, c in enumerate(inks):
        d.rectangle([19, 10 + i * 6, 43, 15 + i * 6], fill=c)
    x = 61
    for i, t in enumerate(modes):
        d.text(
            (x, 29),
            str(i + 1) + " " + t,
            anchor="lm",
            font=ft("mono", 15),
            fill=(255, 126, 83) if mode == i else (190, 196, 203),
        )
        x += 106 if i == 3 else 87
    d.text(
        (937, 29),
        "Drag  Orbit    F  Solo    [ ]  Shot    Space  Play",
        anchor="rm",
        font=ft("mono", 14),
        fill=(226, 228, 232),
    )
    return cv.cvtColor(np.array(im), cv.COLOR_RGB2RGBA)


def preview(f, n, mode, yaw):
    if n < 91:
        return crane(f, n, mode or 1, yaw)
    if 1011 <= n < 1058:
        return broadcast(f, n, mode, yaw)
    return take(f, n, mode, yaw)


def main(bench=False, smoke=False):
    f = Film(w, 1)
    if bench:
        for _ in range(2):
            t0 = time.perf_counter()
            count = 0
            for n in [
                36,
                147,
                188,
                225,
                288,
                327,
                399,
                419,
                466,
                556,
                613,
                677,
                734,
                807,
                852,
                883,
                953,
                969,
                991,
                1020,
                1095,
                1127,
                1154,
                1199,
                1274,
            ]:
                for m in [0, 1, 2, 3, 4]:
                    im = preview(f, n, m, 0.118)
                    assert im.shape == (h, w, 4) and im[:, :, :3].max() > 16
                    count += 1
            print(
                "pass",
                _,
                "frames",
                count,
                "fps",
                round(count / (time.perf_counter() - t0), 1),
                flush=True,
            )
        for n in [185, 419, 545, 947, 987, 1081, 1098, 1111]:
            for m in range(5):
                frame = detail(f, n, m, 0.33)
                assert frame[:, :, :3].std() > 8
        for n in (105, 116, 148, 180, 590, 645, 1205, 1242):
            for m in range(5):
                frame = isolate(f, n, m, 0.07, True)
                assert frame[:, :, :3].std() > 5
        for n in (215, 222, 230, 238):
            for m in range(5):
                frame = solo(f, n, m, -0.41)
                assert frame[:, :, :3].std() > 3.0
        print("20 head and neck orbit views checked")
        print("40 runner and 40 walker / bench orbit views checked")
        return
    lib = ct.CDLL("./window.dylib")
    lib.open_stage(w, h + 109)
    delta = ct.c_float()
    mode = 1
    pos = 419.0
    portrait = True
    yaw = -0.21
    playing = False
    loop = True
    dirty = True
    t0 = time.perf_counter()
    begin = t0
    frame = np.empty((h + 109, w, 4), "uint8")
    while True:
        action = lib.events(ct.byref(delta))
        now = time.perf_counter()
        if action in (-1, 27, ord("q")) or (smoke and now - begin > 1.5):
            break
        num = max(j for j, (start, end, _) in enumerate(segments) if start <= pos)
        if 49 <= action <= 53:
            mode = action - 49
        if action == 32:
            playing = not playing
        if action == ord("f"):
            portrait = not portrait
        if action == ord("l"):
            loop = not loop
        if action == ord("r"):
            yaw = 0.0
        if action == ord("n"):
            pos = 222.0
            yaw = -0.41
            portrait = True
            playing = False
            loop = True
        if action in [ord("t"), ord("h"), ord("a"), ord("g"), ord("s")]:
            pos = {
                ord("t"): 116.0,
                ord("h"): 419.0,
                ord("a"): 1242.0,
                ord("g"): 535.0,
                ord("s"): 1088.0,
            }[action]
            yaw = 1.23 if action == ord("g") else 0.0
            portrait = True
            playing = False
            loop = True
        if action in (ord("["), ord("]")):
            pos = segments[(num + (1 if action == 93 else -1)) % len(segments)][0]
            yaw = 0.0
        if action in (63234, 63235):
            playing = False
            pos = int(pos) + (1 if action == 63235 else -1)
        yaw = np.clip(yaw + delta.value, -1.49, 1.49)
        if playing:
            old = int(pos)
            pos += min(0.125, now - t0) * 25
            if loop and portrait and 215 <= old < 239 and pos >= 239:
                pos = 215.0
            if loop and pos >= segments[num][1]:
                pos = segments[num][0]
            dirty |= int(pos) != old
        t0 = now
        if pos < 18:
            pos = 1422
        if pos >= 1423:
            pos = 18.0
        n = int(pos)
        if dirty or action or delta.value != 0:
            num = max(j for j, (start, end, _) in enumerate(segments) if start <= pos)
            name = segments[num][2]
            if portrait and 215 <= n < 239:
                name = "Jaw and neck  /  SOLO"
                frame[52 : h + 52] = solo(f, n, mode, yaw)
            elif portrait and studied(n):
                name += "  /  SOLO"
                frame[52 : h + 52] = isolate(f, n, mode, yaw)
            elif portrait and featured(n):
                name += "  /  DETAIL"
                frame[52 : h + 52] = detail(f, n, mode, yaw, 2.135 if 521 <= n < 576 else None)
            else:
                frame[52 : h + 52] = preview(f, n, mode, yaw)
            top = Image.new("RGB", (w, 52), (16, 18, 22))
            d = ImageDraw.Draw(top)
            d.text((20, 24), "1984", anchor="lm", font=ft("title", 38), fill="#f8f6f0")
            d.text((133, 26), name.upper(), anchor="lm", font=ft("label", 17), fill="#efeee9")
            name = "CLAY" if n < 91 and mode == 0 else modes[mode]
            if 1112 <= n < 1142 and mode in (2, 4):
                name = "CLAY"
            info = "%s    %s    %s    F %04d    %+.0f°" % (
                name,
                "LOOP" if loop else "ALL",
                "PLAY" if playing else "HOLD",
                n,
                yaw * 180 / pi,
            )
            d.text((937, 26), info, anchor="rm", font=ft("mono", 16), fill="#f1f3f6")
            d.line((0, 50, w * (n - 18) / 1404, 50), fill="#ff6845", width=2)
            frame[:52] = cv.cvtColor(np.array(top), cv.COLOR_RGB2RGBA)
            frame[-57:] = footer(mode)
            lib.show_stage(w, h + 109, ptr(frame))
            dirty = False
        else:
            time.sleep(0.006)


if __name__ == "__main__":
    main("--benchmark" in sys.argv, "--smoke" in sys.argv)
