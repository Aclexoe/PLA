"""Three orientations, five phases, linear first-order SIM on the sampled grid."""
import numpy as np
from scipy.optimize import minimize
from scipy.fft import fft2, ifft2, fftfreq

ANGLES = (15, 75, 135)
PHASES = np.arange(5) * (2 * np.pi / 5)


def otf(fx, fy, cutoff):
    """Assumed circular incoherent pupil. Frequencies in cycles per input pixel."""
    rho = np.minimum(np.hypot(fx, fy) / cutoff, 1)
    return (2 / np.pi) * (np.arccos(rho) - rho * np.sqrt(1 - rho**2))


def estimate(frames, angle, band):
    """Eq. 1 via Wiener-Khinchin, followed by the analytic maximum of Eq. 3."""
    h, w = frames.shape[-2:]
    y, x = np.arange(h), np.arange(w)
    fx, fy = fftfreq(w)[None, :], fftfreq(h)[:, None]
    r = np.hypot(fx, fy)
    # Infinite DC preference at the origin is avoided by a nonzero search band.
    direction = np.deg2rad(angle)
    valid = ((r >= band[0]) & (r <= band[1]) &
             (fx*np.cos(direction) + fy*np.sin(direction) >= r*np.cos(np.deg2rad(15))))
    if not valid.any():
        raise ValueError("Empty frequency search sector")
    # The autocorrelation of the frame spectrum equals FFT(image**2) up to
    # sign/scale. Remove the across-phase stationary term to suppress specimen texture.
    power = frames**2
    power -= power.mean(axis=0)
    if not np.any(power):
        raise ValueError("No phase variation")
    score = np.sum(abs(fft2(power))**2, axis=0)
    j, i = np.unravel_index(np.where(valid, score, -np.inf).argmax(), score.shape)
    start = np.array([fx[0, i]*w, fy[j, 0]*h])

    def project(stack, uv):
        u, v = uv
        return (np.exp(-2j*np.pi*v*y/h) @ stack) @ np.exp(-2j*np.pi*u*x/w)

    scale = score[j, i]
    if scale <= 0:
        raise ValueError("No carrier detected")
    fit = minimize(lambda uv: -np.sum(abs(project(power, uv))**2)/scale,
                   start, method="L-BFGS-B", bounds=list(zip(start-.9, start+.9)))
    peak = fit.x if fit.success else start
    phases = np.angle(project(frames, peak))
    return peak / [w, h], phases


def reconstruct(raw, *, cutoff, band, modulation=0.8, wiener=0.01, angles=ANGLES):
    raw = np.asarray(raw, dtype=float)
    if raw.ndim == 3 and len(raw) == 15:
        raw = raw.reshape(3, 5, *raw.shape[-2:])
    if raw.ndim != 4 or raw.shape[:2] != (3, 5) or len(angles) != 3:
        raise ValueError("Expected (15,H,W) or (3,5,H,W) grayscale SIM frames")
    if not (0 < band[0] < band[1] < cutoff <= .5 and
            0 < modulation <= 1 and wiener > 0):
        raise ValueError("Require 0 < low < high < cutoff <= .5, 0 < modulation <= 1, wiener > 0")
    means = raw.mean(axis=(-2, -1), keepdims=True)
    if not np.isfinite(raw).all() or np.any(means <= 0):
        raise ValueError("Frames must be finite with positive means")
    stack = raw / means * means.mean()
    h, w = stack.shape[-2:]
    y, x = np.ogrid[:h, :w]
    fx, fy = fftfreq(w)[None, :], fftfreq(h)[:, None]
    numerator = np.zeros((h, w), complex)
    denominator = np.zeros((h, w))
    estimates = []
    for angle, frames in zip(angles, stack):
        (px, py), phi = estimate(frames, angle, band)
        orders = np.array([0, 1, -1])
        mixing = np.exp(1j*phi[:, None]*orders) * [1, modulation/2, modulation/2]
        if np.linalg.cond(mixing) > 100:
            raise ValueError("Unstable phase separation. Check raw frame order and carrier band.")
        components = (np.linalg.pinv(mixing) @ frames.reshape(5, -1)).reshape(3, h, w)
        for order, component in zip(orders, components):
            # Demodulate spatially for a fractional-bin frequency translation.
            shifted = fft2(component * np.exp(-2j*np.pi*order*(px*x + py*y)))
            transfer = otf(fx + order*px, fy + order*py, cutoff)
            weight = 1 if order == 0 else (modulation/2)**2
            numerator += weight * transfer * shifted
            denominator += weight * transfer**2
        estimates.append(dict(angle_deg=angle, px=px, py=py, phase_rad=phi.tolist()))
    # Generalized Wiener fusion and regularized deconvolution in a single inverse.
    result = ifft2(numerator / (denominator + wiener)).real
    return np.maximum(result, 0), estimates


def simulate(n=256):
    """Known filament phantom and 15 noisy frames for a repeatable self-test."""
    rng = np.random.default_rng(42)
    y, x = np.ogrid[:n, :n]
    scene = np.zeros((n, n))
    for i in range(12):
        center = 22 + i*18 + 9*np.sin(x/32+i*.4) + 3*np.cos(x/16)
        for offset in (0, 4.5):
            fiber = np.exp(-.5*((y-center-offset)/.95)**2)
            scene += fiber * np.exp(-((x-rng.uniform(95, 165))/85)**6)
    scene /= scene.max()
    transfer = otf(fftfreq(n)[None, :], fftfreq(n)[:, None], .24)
    raw, carriers = [], []
    for angle in ANGLES:
        px, py = np.round(n*.145*np.array([np.cos(np.deg2rad(angle)),
                                          np.sin(np.deg2rad(angle))])) / n
        carriers.append([px, py])
        for phi in PHASES + .31:
            pattern = 1 + .8*np.cos(2*np.pi*(px*x + py*y)+phi)
            blurred = ifft2(fft2(scene*pattern)*transfer).real
            raw.append(rng.poisson(np.clip(blurred, 0, None)*2500)/2500)
    return scene, np.array(raw), np.array(carriers)
