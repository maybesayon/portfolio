"""Small sculpting kit: describe a smooth shape as a distance function, get a clean mesh back. Only numpy.
Coordinates: x = rider's left, y = up, z = forward, metres."""
import numpy as np
F = np.float32

# ---------- shapes (p is N x 3, result is the distance, negative inside) ----------
def ln(a): return np.sqrt((a * a).sum(-1))
def v(*a): return np.array(a, F)
def ab(p): return np.concatenate([np.abs(p[:, :1]), p[:, 1:]], 1)  # mirror left and right
def sph(p, c, r): return ln(p - v(*c)) - r
def ell(p, c, r):
    r = v(*r); q = p - v(*c); a = ln(q / r); b = ln(q / (r * r)); return a * (a - 1) / np.maximum(b, 1e-6)
def cone(p, a, b, ra, rb):
    a, b = v(*a), v(*b); d = b - a; h = np.clip(((p - a) @ d) / (d @ d), 0, 1); return ln(p - a - h[:, None] * d) - (ra + (rb - ra) * h)
def smin(a, b, k):
    if k <= 0: return np.minimum(a, b)
    h = np.clip(.5 + .5 * (b - a) / k, 0, 1); return b + (a - b) * h - k * h * (1 - h)
def smax(a, b, k): return -smin(-a, -b, k)
def chain(p, pts, rs, k=0.):
    d = None
    for i in range(len(pts) - 1): e = cone(p, pts[i], pts[i + 1], rs[i], rs[i + 1]); d = e if d is None else smin(d, e, k)
    return d
def box(p, c, b, r=0.):
    q = np.abs(p - v(*c)) - v(*b) + r; return ln(np.maximum(q, 0)) + np.minimum(q.max(-1), 0) - r
def wheel(p, c, R, w, r):  # rounded cylinder whose axis is x
    q = np.stack([np.hypot(p[:, 1] - c[1], p[:, 2] - c[2]) - R, np.abs(p[:, 0] - c[0]) - w], 1) + r; return ln(np.maximum(q, 0)) + np.minimum(q.max(-1), 0) - r
def rod(p, a, b, r, e=.003):  # cylinder with slightly rounded ends
    a, b = v(*a), v(*b); d = b - a; L = float(np.sqrt(d @ d)); d = d / L; t = (p - a) @ d; q = np.stack([ln(p - a - t[:, None] * d) - r, np.abs(t - L / 2) - L / 2], 1) + e; return ln(np.maximum(q, 0)) + np.minimum(q.max(-1), 0) - e
def curve(x, X, Y):  # smooth curve through points
    X, Y = np.asarray(X, F), np.asarray(Y, F); n = len(X); m = np.zeros(n, F); d = np.diff(Y) / np.diff(X); m[1:-1] = np.where(d[1:] * d[:-1] > 0, 2 * d[1:] * d[:-1] / (d[1:] + d[:-1] + 1e-12), 0); m[0], m[-1] = d[0], d[-1]
    i = np.clip(np.searchsorted(X, x) - 1, 0, n - 2); h = X[i + 1] - X[i]; t = np.clip((x - X[i]) / h, 0, 1); a, b = t * t, t * t * t; return (2 * b - 3 * a + 1) * Y[i] + (b - 2 * a + t) * h * m[i] + (3 * a - 2 * b) * Y[i + 1] + (b - a) * h * m[i + 1]
def rot(p, c, ax, deg):
    a = np.radians(deg); c = v(*c); q = p - c; k = v(*ax); k = k / np.sqrt(k @ k); return (q * np.cos(a) + np.cross(k, q) * np.sin(a) + k * (q @ k)[:, None] * (1 - np.cos(a)) + c).astype(F)

# ---------- shape -> mesh ----------
def call(f, p, n=400000): return np.concatenate([np.asarray(f(p[i:i + n]), F) for i in range(0, len(p), n)]) if len(p) else np.zeros(0, F)
def grad(f, p, e):
    g = np.empty_like(p)
    for i in range(3): d = np.zeros(3, F); d[i] = e; g[:, i] = (call(f, p + d) - call(f, p - d)) / (2 * e)
    return g
CORN = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]]); EDG = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]
def mesh(f, lo, hi, h, smooth=3, ne=.5):
    lo = v(*lo) - h * 1.5; hi = v(*hi) + h * 1.5; n = np.ceil((hi - lo) / h).astype(int) + 1; g = np.stack(np.meshgrid(*[np.arange(k) for k in n], indexing='ij'), -1).reshape(-1, 3).astype(F); V = call(f, lo + g * h).reshape(n)
    S = V < 0; c = [S[a:n[0] - 1 + a, b:n[1] - 1 + b, d:n[2] - 1 + d] for a, b, d in CORN]; s = sum(x.astype(np.int8) for x in c); act = (s > 0) & (s < 8); idx = np.argwhere(act); m = len(idx); acc = np.zeros((m, 3), F); cnt = np.zeros(m, F); val = [V[idx[:, 0] + a, idx[:, 1] + b, idx[:, 2] + d] for a, b, d in CORN]
    for a, b in EDG: va, vb = val[a], val[b]; x = (va < 0) != (vb < 0); t = np.where(x, va / np.where(x, va - vb, 1), 0)[:, None]; acc += np.where(x[:, None], CORN[a] + t * (CORN[b] - CORN[a]), 0); cnt += x
    P = (lo + h * (idx + acc / cnt[:, None])).astype(F); ids = np.full(act.shape, -1, np.int64); ids[act] = np.arange(m); Q = []
    for ax in range(3):  # one quad for every grid edge that crosses the surface
        o = [k for k in range(3) if k != ax]; A = np.swapaxes(S, 0, ax) if ax else S; d = np.argwhere(np.take(S, range(n[ax] - 1), ax) != np.take(S, range(1, n[ax]), ax)); d = d[(d[:, o[0]] > 0) & (d[:, o[1]] > 0) & (d[:, o[0]] < n[o[0]] - 1) & (d[:, o[1]] < n[o[1]] - 1)]; q = []
        for u, w in ((1, 1), (0, 1), (0, 0), (1, 0)): e = d.copy(); e[:, o[0]] -= u; e[:, o[1]] -= w; q.append(ids[e[:, 0], e[:, 1], e[:, 2]])
        q = np.stack(q, 1); inn = S[d[:, 0], d[:, 1], d[:, 2]]; fl = inn if ax != 1 else ~inn; q[~fl] = q[~fl][:, ::-1]; Q.append(q)
    Q = np.concatenate(Q); Q = Q[(Q >= 0).all(1)]
    def proj(P, it):
        for _ in range(it): d = call(f, P); G = grad(f, P, h * .25); k = d / np.maximum((G * G).sum(1), .05); P = P - np.clip(G * k[:, None], -h * .5, h * .5)
        return P.astype(F)
    P = proj(P, 3)
    for _ in range(smooth):  # even out the net, then pull it back on to the surface
        A = np.zeros_like(P); C = np.zeros(m, F)
        for a in range(4): np.add.at(A, Q[:, a], P[Q[:, (a + 1) % 4]] + P[Q[:, (a + 3) % 4]]); np.add.at(C, Q[:, a], 2)
        P = proj(P * .4 + A / np.maximum(C, 1)[:, None] * .6, 1)
    P = proj(P, 2); N = grad(f, P, h * ne); N /= np.maximum(ln(N), 1e-6)[:, None]; a = ln(P[Q[:, 0]] - P[Q[:, 2]]) <= ln(P[Q[:, 1]] - P[Q[:, 3]]); T = np.where(a[:, None], Q[:, [0, 1, 2, 0, 2, 3]], Q[:, [0, 1, 3, 1, 2, 3]]).reshape(-1, 3)
    k = ((np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]) * (N[T[:, 0]] + N[T[:, 1]] + N[T[:, 2]])).sum(1) < 0); T[k] = T[k][:, ::-1]; return P, N.astype(F), T
def tube(pts, r, seg=8, sub=4, cap=True):  # round wire through points
    pts = np.asarray(pts, F); r = np.broadcast_to(np.asarray(r, F), (len(pts),)); n = (len(pts) - 1) * sub + 1; s = np.linspace(0, len(pts) - 1, n); C = np.stack([curve(s.astype(F), np.arange(len(pts)), pts[:, i]) for i in range(3)], 1); R = np.interp(s, np.arange(len(pts)), r); T = np.gradient(C, axis=0); T /= ln(T)[:, None]; X = np.cross(T[0], v(0, 1, 0) if abs(T[0][1]) < .9 else v(1, 0, 0)); P, N = [], []
    for i in range(n):
        X = X - T[i] * (X @ T[i]); X = X / np.sqrt(X @ X); Y = np.cross(T[i], X); a = np.arange(seg) / seg * 2 * np.pi; e = np.cos(a)[:, None] * X + np.sin(a)[:, None] * Y; P.append(C[i] + e * R[i]); N.append(e)
    Q = [(i * seg + j, i * seg + (j + 1) % seg, (i + 1) * seg + (j + 1) % seg, (i + 1) * seg + j) for i in range(n - 1) for j in range(seg)]; T3 = [t for a, b, c, d in Q for t in ((a, b, c), (a, c, d))]; P, N = np.concatenate(P), np.concatenate(N)
    if cap:
        for i, s2 in ((0, -1), (n - 1, 1)): b = len(P); P = np.concatenate([P, C[i:i + 1], P[i * seg:(i + 1) * seg]]); N = np.concatenate([N, np.repeat(T[i:i + 1] * s2, seg + 1, 0)]); T3 += [((b, b + 1 + j, b + 1 + (j + 1) % seg) if s2 > 0 else (b, b + 1 + (j + 1) % seg, b + 1 + j)) for j in range(seg)]
    return P.astype(F), N.astype(F), np.array(T3)
def lathe(pr, seg, c=(0, 0, 0)):  # turned around the x axis: pr = [(radius, x), ...] from left side to right side
    pr = np.asarray(pr, F); a = np.arange(seg + 1) / seg * 2 * np.pi; P, N, T = [], [], []; b = 0
    for i in range(len(pr) - 1):
        (r0, x0), (r1, x1) = pr[i], pr[i + 1]; dx, dr = x1 - x0, r1 - r0; m = np.hypot(dx, dr) or 1; nr, nx = dx / m, -dr / m
        for r, x in ((r0, x0), (r1, x1)): P.append(np.stack([np.full_like(a, x), np.cos(a) * r, np.sin(a) * r], 1)); N.append(np.stack([np.full_like(a, nx), np.cos(a) * nr, np.sin(a) * nr], 1))
        T += [t for j in range(seg) for t in ((b + j, b + seg + 1 + j, b + j + 1), (b + j + 1, b + seg + 1 + j, b + seg + 2 + j))]; b += 2 * (seg + 1)
    P, N, T = np.concatenate(P) + v(*c), np.concatenate(N), np.array(T); k = ((np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]) * N[T[:, 0]]).sum(1) < 0); T[k] = T[k][:, ::-1]; return P.astype(F), N.astype(F), T
