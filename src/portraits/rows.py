from .studio import *
from .passview import H
from studio.look import factor

dll.surfels.argtypes = [ct.c_void_p, ct.c_int, ct.c_int, ct.c_void_p, ct.c_int]
dll.surfels.restype = None


@lru_cache(None)
def lattice():
    # One vertex for every 2x2 source area. Perimeter overscan permits a short truck.
    U, V = np.meshgrid(
        np.arange(-16, 736, dtype="f") * 2 + 0.5, np.arange(-4, 544, dtype="f") * 2 + 0.5
    )
    col = U.shape[1]
    a = np.arange(U.size, dtype="i").reshape(U.shape)[:-1, :-1].flatten()
    top = a // col % 9
    left = a % col % 9
    tri = np.vstack(
        (
            np.c_[a, a + 1, a + 1 + col, (top == 0) * 4 + (left == 8)],
            np.c_[a, a + 1 + col, a + col, (top == 8) * 1 + (left == 0) * 2],
        )
    ).astype("i")
    return U, V, tri


def shift(n):
    return factor("audience_parallax") * baseline(n)


def baseline(n):
    if n < 653:
        t = (n - 576) / 76
        # Reduce parallax when the foreground leaves the image.
        return 0.019 * np.sin(0.42 + 3.95 * t) * (1.0 - 0.87 * np.exp(-(((n - 637) / 4.3) ** 2)))
    t = (n - 693) / 71
    return -0.024 * np.sin(0.87 + 3.54 * t) * (1.0 - 0.92 * np.exp(-(((n - 714) / 4.1) ** 2)))


class Stage:
    def __init__(self, n, image, disparity=None):
        self.n = n
        self.rgb = image
        self.U, self.V, self.tri = lattice()
        self.lens = 2180.0 if n < 653 else 2020.0
        pad = lambda a: cv.copyMakeBorder(a, 4, 4, 16, 16, cv.BORDER_REPLICATE)
        z = read_depth(n) if disparity is None else disparity
        # Calibrate relative depth as the closest seated figure passes frame right.
        keys = [
            [576, 1],
            [617, 1],
            [625, 1.14],
            [632, 1.66],
            [636, 2.19],
            [638, 1.25],
            [641, 0.9],
            [652, 0.96],
            [693, 1],
            [700, 1.15],
            [709, 2.07],
            [713, 1.93],
            [715, 1.05],
            [717, 0.86],
            [724, 0.95],
            [764, 1.06],
        ]
        g = float(PchipInterpolator(*np.array(keys).T)(n))
        z = pad(blur(z, 0.63)) * g
        z = np.where(z < 0.90, z, 0.90 + 0.26 * np.tanh((z - 0.9) / 0.26))
        I = pad(
            cv.resize(
                cv.cvtColor(self.rgb, cv.COLOR_RGB2GRAY), (720, 540), interpolation=cv.INTER_AREA
            ).astype("f")
        )
        self.I = I
        # A narrow spatial frequency band only modulates the submillimetre detail.
        high = blur(I, 0.85) - blur(I, 3.2)
        self.Z = 1.0 / (0.146 + z * 0.496) - 0.00125 * np.tanh(high / 42.0) * ramp(0.08, 0.31, z)
        # Relax the sampling lattice tangentially along silhouettes. Re-sample both
        # geometry and texture coordinates so that the surface stays in register.
        self.relax(z)
        self.X = (self.U - 719.5) * self.Z / self.lens
        self.Y = (539.5 - self.V) * self.Z / self.lens
        self.z = z
        # Geometry gradients on the two axes of the estimated surface. Soften normal
        # changes between depth layers and keep subpixel grain out of the normals.
        dy, dx = np.gradient(blur(np.log(self.Z), 1.49))
        u = self.X / self.Z
        v = self.Y / self.Z
        tx = dx * self.lens * 0.5
        ty = -dy * self.lens * 0.5
        nx = 1.17 * np.tanh(0.47 * tx)
        ny = 1.17 * np.tanh(0.47 * ty)
        nz = np.clip(1.0 - nx * u - ny * v, 0.47, 1.4)
        inv = 1 / np.sqrt(nx * nx + ny * ny + nz * nz)
        self.normal = np.dstack((nx * inv, ny * inv, nz * inv))
        self.tag = np.ones(self.U.size, "f")
        self.uv = np.stack([self.U.ravel(), self.V.ravel()], 1)

    def relax(self, z):
        if self.n >= 653:
            return
        h, w = z.shape
        y, x = np.indices(z.shape, dtype="f")
        field = blur(z, 8.0)
        gy, gx = np.gradient(field)
        # Smooth adjacent control rows away from steep depth changes.
        dx = blur(np.tanh(gx * 51.0), 4.4) * 5.2
        dy = blur(np.tanh(gy * 51.0), 4.4) * 5.2
        q = np.dstack([x + dx, y + dy])
        self.U = self.U + 2 * dx
        self.V = self.V + 2 * dy
        self.Z = cv.remap(self.Z, q, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)

    def project(self, dx):
        f = self.lens
        z = self.Z
        return np.stack(
            [
                (self.X - dx) * f / z + 719.5 + f * dx * 0.445,
                539.5 - self.Y * f / z + dx * f * 0.062 * (1.0 / z - 0.445),
                1.0 / z,
            ],
            2,
        )

    def draw(self, dx):
        b = blank(1440, 1080)
        xyz = self.project(dx)
        draw(b, xyz.reshape(-1, 3), self.tri, self.normal.reshape(-1, 3), self.tag, self.uv)
        holes = b[:, :, 4] < 0.1
        if holes.any():
            h, w = holes.shape
            yy, xx = np.nonzero(holes)
            off = np.where(xx < w // 2, 1, -1)
            b[yy, xx] = b[yy, xx + off]
            b[yy, xx, 6] += -off
            assert np.all(b[:, :, 4] > 0.1)
        pic = cv.remap(
            self.rgb, b[:, :, 6:8].copy(), None, cv.INTER_CUBIC, borderMode=cv.BORDER_REFLECT_101
        )
        return b, pic

    def beauty(self):
        n = self.n
        t = shift(n)
        b, pic = self.draw(0.16 * t + 0.0016)
        a = pic.astype("f")
        x, y, z = b[:, :, 1:4].transpose(2, 0, 1)
        inv = b[:, :, 0]
        L = lum(a)
        d = ramp(0.146, 0.56, inv)
        key = sat(0.74 * x + 0.19 * y + 0.615 * z)
        rim = sat(0.88 * x + 0.21 * y - 0.4 * z + 0.19)
        glossy = sat(0.45 * x + 0.33 * y + 0.828 * z) ** 16
        contact = sat((wide(inv, 14) - inv) * 9.0)
        light = blur(
            0.077 * (key - 0.54) + 0.045 * (glossy - 0.28) + 0.041 * rim - 0.052 * contact, 1.74
        )
        soft = blur(ramp(3.0, 29.0, L), 2.65)
        film = a * tile(1.0 + d * light * soft) + tile(
            (1.8 * glossy + 2.9 * rim - 0.89 * contact) * soft * d
        ) * np.array([0.75, 0.95, 1.18], "f")
        detail = blur(L, 0.74) - blur(L, 2.2)
        film += tile(0.11 * detail + 0.043 * (L - blur(L, 0.58)))
        return rgb(film)

    def mesh(self):
        n = self.n
        b, pic = self.draw(shift(n))
        x, y, z = b[:, :, 1:4].transpose(2, 0, 1)
        l = lum(pic)
        log = 252 * np.sqrt((l + 4.0) / 255.0) - 22.0
        mapped = blur(log, 0.85) + 0.48 * (blur(log, 1.0) - blur(log, 4.9))
        dep = sat((b[:, :, 0] - 0.146) / 0.496)
        key = sat(0.71 * x + 0.28 * y + 0.631 * z)
        rim = sat(0.88 * x + 0.21 * y - 0.51 * z + 0.19)
        response = (0.42 + 0.58 * key) * (0.6 + 0.4 * z)
        fg = ramp(0.02, 0.27, dep)
        contour = ramp(0.010, 0.067, abs(blur(dep, 1.04) - wide(dep, 8.0)))
        # A travelling inspection light highlights the depth-tested wire pass.
        phase = (n - 576) / 76.0
        sweep = np.exp(
            -(
                (
                    (b[:, :, 6] / 1440.0 - 1.36 * phase + 0.19 - 0.07 * (b[:, :, 7] / 1080 - 0.5))
                    / 0.163
                )
                ** 2
            )
        )
        relief = (
            8.0 + (0.86 * mapped + 39.0 * response + 22.0 * rim) * (0.052 + 0.948 * fg) + 12.0 * dep
        )
        relief += mapped * 0.19 * (1.0 - fg)
        silver = tint(relief, lo=(0.66, 0.82, 0.94), hi=(1.0, 0.99, 0.975), pad=(1, 5, 10))
        edge = b[:, :, 5]
        grid = blur(edge, 0.45) * (0.012 + (0.17 + 0.78 * sweep) * fg)
        silver += tile(grid) * np.array([51, 91, 119], "f")
        silver += tile(contour * (0.37 + 0.51 * sweep)) * np.array([14, 34, 46], "f")
        # Equal intervals in inverse depth show the turn across shoulders and ears.
        lev = dep * 33.0
        yy, xx = np.gradient(blur(lev, 1.32))
        slope = np.minimum(0.35, np.hypot(xx, yy))
        ink = 1.0 - ramp(0.01, 0.067 + 0.87 * slope, abs(lev - np.round(lev)))
        line = blur(ink * ramp(0.008, 0.044, slope), 0.5) * fg
        silver += tile(line * (0.17 + 0.66 * sweep)) * np.array([32, 55, 79], "f")
        tech = np.array([5, 15, 28], "f") + tile(dep * (0.62 + 0.48 * response)) * np.array(
            [97, 152, 180], "f"
        )
        tech += (
            tile(contour) * np.array([21, 41, 51], "f")
            + tile(line) * np.array([48, 77, 94], "f")
            + tile(mapped * 0.22 * fg)
        )
        cut = float(ramp(581, 611, n))
        if cut < 0.001:
            return tech, [["INVERSE DEPTH"], [], True]
        if cut > 0.999:
            return silver, [["TEXTURED MESH"], [], False]
        out = mix(
            tech,
            silver,
            ramp(cut + 0.002, cut - 0.002, np.arange(1440, dtype="f")[None, :] / 1440.0),
        )
        return out, [["TEXTURED MESH", "INVERSE DEPTH"], [cut], False]

    def cloud(self):
        n = self.n
        t = (n - 693) / 71.0
        xyz = self.project(shift(n))
        xyz[:, :, :2] = (xyz[:, :, :2] + 0.5) * 0.75 - 0.5
        d = sat(self.z)
        fg = ramp(0.03, 0.29, d)
        x, y, z = self.normal.transpose(2, 0, 1)
        key = sat(0.71 * x + 0.28 * y + 0.631 * z)
        light = sat(0.36 + 0.26 * key + 0.3 * z)
        l = 244.0 * ((self.I + 3.0) / 255.0) ** 0.5 - 19.0
        l = blur(l, 0.59) + 0.41 * (l - blur(l, 2.43))
        c = (2.0 + 34.0 * light + 0.88 * l) * (0.135 + 0.865 * fg) + 13.0 * d
        sweep = 1.0 - ramp(-0.08, 0.1, self.U / 1440.0 + 0.07 * self.V / 1080.0 - 1.32 * t + 0.14)
        color = tint(c, lo=(0.58, 0.79, 0.94), hi=(0.96, 1.03, 1.13))
        cold = np.array([9, 20, 31], "f") + tile(
            (0.58 * l + 63.0 * d + 16 * key) * (0.15 + 0.85 * fg)
        ) * np.array([0.5, 0.86, 1.04], "f")
        color = mix(cold, color, sweep)
        glow = np.exp(-(((sweep - 0.5) / 0.38) ** 2))
        color += tile(glow * fg) * np.array([21.0, 49.0, 58.0], "f")
        # Retain 97,200 individual samples from the active 720x540 grid on alternating rows.
        iy, ix = np.indices(d.shape)
        indices = ((iy % 2) == 0) & ((ix + iy // 2) % 2 == 0)
        rad = 1.76 + 0.29 * d + 0.31 * sweep
        data = np.ascontiguousarray(np.dstack([xyz, rad, color])[indices], "f")
        out = np.zeros((810, 1080, 5), "f")
        dll.surfels(out.ctypes.data, 1080, 810, data.ctypes.data, len(data))
        m = out[:, :, 1]
        T = out[:, :, 2:]
        ambient = blur(T, 1.48) / (tile(blur(m, 1.48)) + 0.004)
        shade = T / (tile(m) + 0.14)
        image = shade * 0.96 + 0.39 * ambient + np.array([1, 4, 9], "f")
        image = 222.0 * np.tanh(image / 240.0) + 0.261 * image
        return image, [["DYNAMIC POINT CLOUD"], [], False]


def develop(n, s):
    film = s.beauty()
    if n < 653:
        out, meta = s.mesh()
        out = cv.resize(out, (1080, 810), interpolation=cv.INTER_AREA)
    else:
        out, meta = s.cloud()
    cut = (810 - H[n]) // 2
    plate = rgb(out[cut : cut + H[n]])
    return film, plate, meta
