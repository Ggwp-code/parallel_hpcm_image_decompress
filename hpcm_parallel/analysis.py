import numpy as np


def _prepare(points):
    if len(points) < 4:
        return None, "fewer than 4 points"
    if any(p[0] <= 0 for p in points):
        return None, "non-positive rate"
    pts = sorted(points)
    rate = np.array([p[0] for p in pts], dtype=float)
    psnr = np.array([p[1] for p in pts], dtype=float)
    if not (np.all(np.diff(rate) > 0) and np.all(np.diff(psnr) > 0)):
        return None, "curve not strictly increasing in rate and PSNR"
    return (np.log10(rate), psnr), None


def bd_rate(anchor, test):
    """Classic Bjontegaard delta rate (%) of test vs anchor over (bpp, psnr) points."""
    curves = []
    for name, pts in (("anchor", anchor), ("test", test)):
        c, why = _prepare(pts)
        if why:
            return {"undefined": f"{name}: {why}"}
        curves.append(c)
    (la, pa), (lt, pt) = curves
    lo, hi = max(pa[0], pt[0]), min(pa[-1], pt[-1])
    if not lo < hi:
        return {"undefined": "empty common PSNR interval"}
    area = []
    for lg, ps in ((la, pa), (lt, pt)):
        integral = np.polyint(np.polyfit(ps, lg, 3))
        area.append(np.polyval(integral, hi) - np.polyval(integral, lo))
    return {"bd_rate_percent": float((10 ** ((area[1] - area[0]) / (hi - lo)) - 1) * 100)}
