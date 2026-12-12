"""Evaluate the Metal face vertex program on the CPU for the two geometry exports."""

import numpy as np


def ramp(a, b, v):
    t = np.clip((v - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def facial_pose(data, frame, jaw, wind):
    m = data[:, 3]
    wt = data[:, 7]
    v = data[:, :3].copy()
    x, y, z = v.T
    face = (m == 3) | (m == 4)
    girl = m == 4
    opening = jaw * wt * (face | (m == 19))
    lips = (
        face
        * ramp(0.002, 0.020, z)
        * np.exp(-(((y + np.where(girl, 0.064, 0.072)) / 0.014) ** 2) - (x / 0.033) ** 2)
    )
    amount = np.clip(jaw * 41.0, 0.0, 1.0)
    y -= opening
    z -= opening * (0.258 + 1.92 * jaw)
    x *= 1.0 - 0.187 * amount * lips
    z += 0.0025 * amount * lips
    y += 0.0024 * amount * lips * (1.0 - wt)
    if np.any(girl):
        pressure = np.exp(-(((abs(x) - 0.023) / 0.027) ** 2) - ((y - 0.013) / 0.013) ** 2) * ramp(
            0.007, 0.02, z
        )
        y += (
            girl
            * pressure
            * (0.00177 * np.sin(frame * 0.314 + 0.53 * np.sign(x)) - 0.00166 * amount)
        )
        x *= 1.0 - girl * 0.085 * np.exp(-(((y + 0.063) / 0.013) ** 2)) * ramp(
            0.002, 0.016, z
        ) * np.cos(frame * 0.407)
    blink = np.clip(np.clip(wind, 0.0, 1.0) * (1.0 + girl * 0.067 * np.sign(x)), 0.0, 1.0)
    h = y + np.where(girl, 0.0015, 0.0033)
    amount = (
        face
        * blink
        * (blink > 0.001)
        * np.exp(-(((np.abs(x) - 0.0295) / 0.015) ** 4))
        * ramp(0.005, 0.014, z)
    )
    y -= amount * (0.0082 * ramp(-0.001, 0.003, h) - 0.0015) * np.exp(-((h / 0.014) ** 2))
    z += 0.00082 * amount * np.exp(-((h / 0.01) ** 2))
    z[m == 5] -= 0.004 * wind
    return v


def corrective_shapes(data, frames, poses, jaw_delta, lid_delta):
    # Preserve the editable jaw and lid channels, then add only the non-linear residual.
    # A pivoted orthogonal expansion stops when every component is within 4 micrometres.
    shapes = []
    for p in poses:
        target = facial_pose(data, frames[int(p[0]) - 1], p[17], p[19])
        predicted = data[:, :3] + (p[17] / 0.03) * jaw_delta + p[19] * lid_delta
        shapes.append(target - predicted)
    residual = np.asarray(shapes, dtype="f").reshape(len(poses), -1)
    mask = np.max(np.abs(residual), axis=0) > 0.000001
    compact = residual[:, mask].copy(order="C")
    if not compact.size:
        return
    for _ in range(30):
        magnitude = np.max(np.abs(compact), axis=1)
        n = int(magnitude.argmax())
        if magnitude[n] < 0.000004:
            break
        vec = compact[n].copy()
        weights = (compact @ vec) / (vec @ vec)
        compact -= weights[:, None] * vec[None, :]
        scale = float(np.max(np.abs(weights))) * 1.001
        channel = np.zeros(data[:, :3].size, "f")
        channel[mask] = vec * scale
        yield channel.reshape(-1, 3), weights / scale
    assert np.max(np.abs(compact)) < 0.0000041
