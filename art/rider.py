"""The rider and the scooter, sculpted from smooth shapes: navy puffer jacket, beige joggers,
black trainers, dark swept hair, sunglasses, red patterned scarf. Run: python3 art/rider.py [world/assets/rider/rider.bin]"""
import sys, os, json, zlib, time
import numpy as np
sys.path.insert(0, os.path.dirname(__file__)); from sculpt import *
hx = lambda c: np.array([(c >> 16 & 255) / 255, (c >> 8 & 255) / 255, (c & 255) / 255], F); st = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1)); mix = lambda a, b, k: a + (b - a) * k
NAVY, CREAM, TEAL, TAN, CHROME, DARK = 0x2c3a66, 0xf6ecd8, 0x3f9c96, 0xa8623a, 0xcfd6e2, 0x25222e
SKIN, HAIR, BEIGE, RUBBER, WHITE, STEEL = 0xd99a6c, 0x2b2430, 0xd9c19a, 0x2b2833, 0xf4f1ea, 0x8d93a6
AX, R = .225, .225; FA, RA = (0, AX, .63), (0, AX, -.60)
parts, tex = [], []
def add(name, f, lo, hi, h, c, **o): parts.append(dict(name=name, f=f, lo=lo, hi=hi, h=h, c=c, **o))
one = lambda P: np.ones(len(P), F)

# ---------------------------------------------------------------- scooter
def rearbody(p):
    q = ab(p); d = ell(q, (0, .565, -.44), (.168, .178, .50)); d = smin(d, box(q, (0, .50, -.06), (.112, .215, .075), .06), .09); d = smin(d, ell(q, (0, .60, -.74), (.125, .125, .235)), .06); d = smax(d, -wheel(q, RA, .262, .074, .03), .02); return smax(d, q[:, 1] - .745, .02)
add('rear body', rearbody, (-.2, .28, -1.0), (.2, .76, .05), .0135, CREAM, gloss=.6)
def cowl(p): q = rot(p, (.15, .48, -.5), (1, 0, 0), -6); d = ell(q, (.135, .485, -.50), (.092, .158, .335)); return smax(d, -wheel(p, RA, .245, .075, .02), .015)
add('side cowl', cowl, (.02, .28, -.9), (.25, .68, -.1), .0125, TEAL, gloss=.6, mir=1)
add('cowl trim', None, 0, 0, 0, CHROME, raw=[tube([(.222, .50, -.24), (.231, .495, -.42), (.229, .492, -.60), (.198, .495, -.76)], [.005, .0065, .0065, .004], 8)], gloss=1, mir=1)
def shieldz(x, y): return curve(y, [.24, .30, .46, .62, .78, .92, 1.0], [.24, .315, .365, .412, .412, .365, .33]) - .95 * x * x
def shield(p):
    q = ab(p); x, y, z = q.T; w = curve(y, [.24, .32, .48, .62, .78, .88, .95], [.165, .178, .212, .214, .172, .115, .07]); th = np.abs(z - shieldz(x, y)) - .014; d = smax(th, x - w, .022); d = smax(d, .262 - y, .012); d = smax(d, y - .965, .03)
    a, b = np.array([0, .40, .385], F), np.array([0, .95, .372], F); tie = cone(q, (0, .42, .392), (0, .60, .444), .030, .046); tie = smin(tie, cone(q, (0, .60, .444), (0, .93, .375), .046, .052), .02); return smin(d, tie, .045)
def floor(p): q = ab(p); return smin(box(q, (0, .272, .135), (.172, .024, .24), .022), box(q, (0, .272, -.10), (.135, .03, .10), .025), .05)
add('leg shield', lambda p: smin(shield(p), floor(p), .05), (-.23, .23, -.2), (.23, .98, .5), .012, CREAM, gloss=.6)
add('shield rim', None, 0, 0, 0, CHROME, raw=[tube([(.176, .30, .292), (.196, .40, .315), (.215, .55, .352), (.206, .68, .376), (.168, .80, .382), (.112, .895, .364), (.06, .945, .352)], .0078, 8)], gloss=1, mir=1)
add('floor mat', lambda p: box(ab(p), (0, .299, .145), (.145, .007, .20), .006), (-.15, .285, -.06), (.15, .312, .35), .009, DARK)
add('mat ribs', None, 0, 0, 0, 0x3a3644, raw=[tube([(x, .308, -.03), (x, .308, .32)], .0055, 6, 1) for x in (-.11, -.074, -.037, 0, .037, .074, .11)])
def seat(p):
    q = ab(p); x, y, z = q.T; w = curve(z, [-.80, -.70, -.50, -.28, -.10, .02], [.085, .122, .140, .128, .098, .062]); t = curve(z, [-.80, -.62, -.44, -.26, -.10, .02], [.800, .826, .815, .786, .782, .774]); b = np.full_like(z, .722)
    a = (x / w); e = (y - (t + b) / 2) / ((t - b) / 2); m = (np.abs(a) ** 2.8 + np.abs(e) ** 2.8) ** (1 / 2.8); d = (m - 1) * np.minimum(w, (t - b) / 2 * 1.4); return smax(smax(d, z - .012, .03), -.775 - z, .05)
add('seat', seat, (-.16, .70, -.80), (.16, .85, .04), .0105, TAN, gloss=.30)
add('seat piping', None, 0, 0, 0, CREAM, raw=[tube([(.066, .732, .004), (.108, .732, -.10), (.137, .733, -.28), (.148, .735, -.48), (.132, .737, -.68), (.092, .739, -.772), (0, .741, -.795)], .0065, 8)], mir=1)
def headset(p):
    q = ab(p); d = ell(q, (0, .995, .365), (.088, .068, .108)); d = smin(d, cone(q, (.02, .995, .335), (.235, 1.003, .284), .034, .0235), .04); d = smin(d, cone(q, (0, .90, .37), (0, .98, .35), .050, .055), .04); return d
add('headset', headset, (-.26, .84, .22), (.26, 1.08, .49), .0095, CREAM, gloss=.6, steer=one)
add('headlight ring', None, 0, 0, 0, CHROME, raw=[], gloss=1, steer=one)
import math
ring = lambda c, r, n=20, tilt=0: [(c[0] + math.cos(i / n * 2 * math.pi) * r, c[1] + math.sin(i / n * 2 * math.pi) * r * math.cos(tilt), c[2] + math.sin(i / n * 2 * math.pi) * r * math.sin(tilt)) for i in range(n + 1)]
parts[-1]['raw'] = [tube(ring((0, .995, .459), .061, 24, .12), .0085, 8, 2, False)]
add('headlight', lambda p: ell(p, (0, .995, .456), (.058, .058, .022)), (-.06, .93, .43), (.06, 1.06, .49), .0075, 0xfff3cc, glow=1, steer=one)
add('dial', lambda p: ell(p, (0, 1.052, .322), (.042, .016, .034)), (-.05, 1.03, .28), (.05, 1.075, .36), .006, 0xf0f4e8, glow=.5, steer=one)
add('grips', lambda p: rod(p, (.232, 1.003, .285), (.352, 1.003, .258), .0205, .006), (.22, .97, .23), (.37, 1.04, .31), .007, 0x4a3028, mir=1, steer=one)
add('levers', None, 0, 0, 0, CHROME, raw=[tube([(.205, .995, .312), (.255, .990, .338), (.345, .985, .318)], [.007, .006, .0075], 8)], gloss=1, mir=1, steer=one)
add('mirror stems', None, 0, 0, 0, CHROME, raw=[tube([(.165, 1.018, .302), (.205, 1.10, .298), (.262, 1.195, .283)], .0055, 8)], gloss=1, mir=1, steer=one)
add('mirrors', lambda p: ell(rot(p, (.275, 1.212, .276), (0, 1, 0), 10), (.275, 1.212, .276), (.056, .050, .0165)), (.2, 1.15, .24), (.35, 1.27, .31), .0065, CHROME, gloss=1, mir=1, steer=one)
add('mirror glass', lambda p: ell(rot(p, (.275, 1.212, .276), (0, 1, 0), 10), (.275, 1.212, .268), (.048, .042, .011)), (.2, 1.15, .24), (.35, 1.27, .3), .0065, 0x9fc4e8, gloss=1, glow=.25, mir=1, steer=one)
def fender(p):
    q = ab(p); r = np.hypot(q[:, 1] - AX, q[:, 2] - .63); d = wheel(q, FA, .292, .082, .062); d = smax(d, -wheel(q, FA, .268, .064, .05), .008); a = q[:, 2] - .63; return smax(d, .262 + .42 * a * a * (a > 0) + .16 * np.abs(a) * (a < 0) - q[:, 1], .012)
add('front fender', fender, (-.09, .22, .32), (.09, .53, .94), .0105, TEAL, gloss=.6, steer=one)
add('fender crest', None, 0, 0, 0, CHROME, raw=[tube([(0, .512, .545), (0, .525, .63), (0, .508, .745), (0, .468, .815)], [.004, .009, .009, .004], 8)], gloss=1, steer=one)
add('fork', None, 0, 0, 0, STEEL, raw=[tube([(.060, .50, .525), (.064, .36, .575), (.064, AX, .63)], .0135, 8), tube([(0, .90, .375), (0, .52, .515)], .026, 10)], gloss=.6, mir=1, steer=one)
for nm, c, sp in (('front', FA, 1), ('rear', RA, 2)):  # tyre with white wall, rim, hub
    o = dict(spin=sp, steer=one if sp == 1 else None); T = []
    for i in range(13): a = math.pi * (i / 12 - .5); T.append((.178 + .047 * math.cos(a) ** .8, .047 * math.sin(a)))
    add(nm + ' tyre', None, 0, 0, 0, RUBBER, raw=[lathe([(.150, -.040)] + T + [(.150, .040)], 36, c)], **o); add(nm + ' white wall', None, 0, 0, 0, WHITE, raw=[lathe([(.152, s * .0405), (.160, s * .0475), (.182, s * .0482), (.190, s * .0468)], 36, c) for s in (-1, 1)], **o)
    add(nm + ' rim', None, 0, 0, 0, CREAM, raw=[lathe([(.152, s * .040), (.148, s * .030), (.110, s * .022), (.075, s * .034), (.040, s * .040), (.034, s * .052), (.0, s * .055)], 30, c) for s in (-1, 1)], gloss=.8, **o); add(nm + ' bolts', None, 0, 0, 0, DARK, raw=[lathe([(.0115, s * .0335), (.0115, s * .037), (0, s * .038)], 8, (c[0], c[1] + math.cos(k * 1.2566) * .092, c[2] + math.sin(k * 1.2566) * .092)) for k in range(5) for s in (-1, 1)], **o)
add('engine', lambda p: smin(box(p, (-.035, .262, -.50), (.06, .062, .17), .035), rod(p, (-.11, AX, -.6), (.07, AX, -.6), .055, .012), .03), (-.12, .16, -.7), (.1, .34, -.3), .0125, 0x5c6074, gloss=.4)
add('muffler', lambda p: cone(p, (-.152, .205, -.44), (-.166, .240, -.82), .040, .050), (-.23, .14, -.9), (-.09, .30, -.38), .0115, 0xb9c0cf, gloss=.9); add('muffler tip', lambda p: rod(p, (-.1665, .243, -.85), (-.168, .249, -.905), .021, .004), (-.2, .21, -.92), (-.13, .29, -.84), .0075, DARK)
add('tail light', lambda p: ell(p, (0, .618, -.958), (.056, .036, .030)), (-.06, .57, -1.0), (.06, .66, -.91), .0075, 0xff3a30, glow=1, gloss=.8); add('tail ring', None, 0, 0, 0, CHROME, raw=[tube([(math.cos(a) * .058, .618 + math.sin(a) * .038, -.948) for a in np.linspace(0, 2 * math.pi, 21)], .0055, 8, 2, False)], gloss=1)
add('signals', lambda p: ell(p, (.118, .600, -.905), (.026, .021, .030)), (.08, .57, -.95), (.15, .63, -.86), .0065, 0xffa23a, glow=.55, gloss=.8, mir=1)
add('plate mount', lambda p: box(rot(p, (0, .50, -.955), (1, 0, 0), -12), (0, .50, -.952), (.098, .056, .006), .004), (-.11, .43, -1.0), (.11, .57, -.92), .008, 0xf2f0ea)
add('rack', None, 0, 0, 0, CHROME, raw=[tube([(.108, .752, -.62), (.118, .772, -.78), (.112, .785, -.94), (.06, .790, -1.005), (0, .791, -1.015)], .0085, 8), tube([(.114, .779, -.86), (0, .783, -.86)], .0065, 8, 2), tube([(.112, .7845, -.94), (0, .788, -.94)], .0065, 8, 2)], gloss=1, mir=1)

# ---------------------------------------------------------------- rider
def wb(P): return st(.88, 1.16, P[:, 1])  # how much a point follows the upper body
LIM = lambda a, b, P: np.clip(((P - v(*a)) @ (v(*b) - v(*a))) / ((v(*b) - v(*a)) @ (v(*b) - v(*a))), 0, 1)
def puff(t, per): return np.abs(np.sin(np.pi * t / per)) ** .5
TY = [.80, .86, .96, 1.08, 1.19, 1.275, 1.335, 1.375, 1.42]; TZ = [-.262, -.268, -.284, -.288, -.270, -.240, -.212, -.194, -.178]
def torso(p, quilt=True, grow=0.):
    q = ab(p); x, y, z = q.T; a = curve(y, TY, [.160, .172, .181, .188, .196, .192, .150, .104, .078]); b = curve(y, TY, [.132, .140, .146, .150, .148, .134, .112, .090, .074]); c = curve(y, TY, TZ); s = puff(y - .842, .0715) if quilt else .72; k = st(1.36, 1.30, y) * st(.83, .86, y); a = a + .0165 * (s - .72) * k + grow; b = b + .0165 * (s - .72) * k + grow
    m = ((x / a) ** 2.4 + (np.abs(z - c) / b) ** 2.4 + 1e-9) ** (1 / 2.4); return smax(smax((m - 1) * np.minimum(a, b), y - 1.395, .02), .812 - y, .02)
SH, EL, WR = (.172, 1.270, -.222), (.290, 1.092, -.010), (.297, 1.030, .222)
def sleeve(p, quilt=True):
    t1 = LIM(SH, EL, p); t2 = LIM(EL, WR, p); s = t1 * .316 + t2 * .241; u = 1 - np.clip((s - .50) / .05, 0, 1); pf = .0125 * (puff(s + .018, .066) - .70) * u if quilt else 0; d = smin(cone(p, SH, EL, .0835, .0725), cone(p, EL, WR, .0725, .0500), .035); return d - pf
def jacket(p, quilt=True): q = ab(p); return smin(torso(q, quilt), sleeve(q, quilt), .022)
def jcol(P, N):  # seams between the padded tubes are drawn a little darker
    c = np.repeat(hx(NAVY)[None], len(P), 0); q = ab(P); t = torso(q) < sleeve(q); t1, t2 = LIM(SH, EL, q), LIM(EL, WR, q); s = t1 * .316 + t2 * .241; g = np.where(t, np.abs(np.sin(np.pi * (P[:, 1] - .842) / .0715)), np.where(s < .50, np.abs(np.sin(np.pi * (s + .018) / .066)), 1)); return c * (.60 + .40 * st(.05, .34, g))[:, None]
def arm(P): q = ab(P); t1, t2 = LIM(SH, EL, q), LIM(EL, WR, q); return (t1 * .316 + t2 * .241) / .557 * (sleeve(q, False) < torso(q, False) + .004)
add('jacket', jacket, (-.39, .79, -.48), (.39, 1.42, .30), .0098, jcol, gloss=.22, torso=lambda P: wb(P) * (1 - st(.15, .95, arm(P))), steer=lambda P: st(.35, 1.0, arm(P)))
add('hem', lambda p: smax(np.abs(torso(p, False, -.004)) - .007, np.abs(p[:, 1] - .828) - .022, .006), (-.19, .79, -.43), (.19, .86, -.1), .0095, 0x1f2a4c)
def collar(p): x, y, z = ab(p).T; c = curve(y, [1.34, 1.40, 1.46], [-.196, -.186, -.176]); a = .092 + .02 * (1.42 - y); m = np.hypot(x / a, (z - c) / (a * .98)); return smax(np.abs((m - 1) * a) - .011, np.abs(y - 1.405) - .045, .012)
add('collar', collar, (-.13, 1.34, -.33), (.13, 1.47, -.04), .0085, NAVY, gloss=.2, torso=one)
add('cuffs', lambda p: rod(p, (.2968, 1.034, .205), (.2972, 1.026, .238), .0445, .010), (.23, .96, .18), (.36, 1.1, .27), .0085, 0x1f2a4c, mir=1, steer=lambda P: one(P) * .97)
GX = (.262, .283, .304, .325)
def hand(p):
    d = ell(p, (.294, 1.018, .252), (.044, .028, .034)); d = smin(d, cone(p, (.297, 1.026, .225), (.296, 1.022, .25), .030, .032), .02)
    for x in GX: z = -.235 * (x - .232); d = smin(d, chain(p, [(x, 1.032, .276 + z), (x, 1.026, .308 + z), (x, .999, .317 + z), (x, .977, .302 + z), (x, .974, .285 + z)], [.0125, .0122, .0115, .0108, .0100]), .006)
    return smin(d, chain(p, [(.256, 1.008, .240), (.240, .993, .262), (.243, .980, .286)], [.0145, .0125, .0105]), .010)
add('hands', hand, (.22, .95, .19), (.35, 1.06, .34), .0055, SKIN, mir=1, steer=one, hairf=.5)
HP_, KN, AN = (.088, .862, -.225), (.168, .800, .168), (.138, .385, .148)
def legs(p):
    q = ab(p); t1, t2 = LIM(HP_, KN, q), LIM(KN, AN, q); d = ell(q, (0, .862, -.262), (.146, .096, .122)); w = .0035 * np.sin(q[:, 2] * 46 + q[:, 0] * 30 + np.sin(q[:, 1] * 40)) * st(.55, 1., t1) + .0030 * np.sin(q[:, 1] * 62 + q[:, 0] * 46 + q[:, 2] * 20) * t2 + .003 * np.sin(q[:, 2] * 60 - q[:, 1] * 50) * st(.35, 0, t1)
    r2 = np.interp(t2, [0, .35, .80, .93, 1], [.073, .070, .064, .058, .046]).astype(F); b = v(*AN) - v(*KN); s = ln(q - v(*KN) - t2[:, None] * b) - r2; d = smin(d, smin(cone(q, HP_, KN, .101, .076), s, .04), .045); return d + w
def legs2(p):  # flat where the rider sits
    q = ab(p); return smax(legs(p), np.where(q[:, 2] < -.02, seat(p) * -1 - .004, -1).astype(F), .006)
add('joggers', legs2, (-.27, .34, -.45), (.27, 1.0, .27), .0115, BEIGE)
add('ankle cuffs', lambda p: rod(p, (.1385, .402, .1492), (.1375, .362, .1473), .0445, .010), (.07, .34, .08), (.2, .43, .22), .0088, 0xb89e78, mir=1); add('socks', lambda p: cone(p, (.1375, .37, .147), (.138, .345, .143), .030, .032), (.09, .33, .1), (.19, .4, .19), .0088, WHITE, mir=1)
toe = lambda p: rot(p, (.138, .33, .14), (0, 1, 0), -7)
def shoe(p): q = toe(p); d = ell(q, (.138, .356, .118), (.0405, .046, .056)); d = smin(d, ell(q, (.138, .350, .205), (.043, .036, .085)), .03); d = smin(d, ell(q, (.138, .340, .282), (.047, .030, .060)), .03); return smax(d, .3235 - p[:, 1], .004)
add('trainers', shoe, (.07, .31, .05), (.23, .42, .36), .0078, 0x2a2834, gloss=.25, mir=1)
def sole(p): q = toe(p); x, y, z = q.T; w = curve(z, [.05, .09, .15, .22, .28, .33, .36], [.030, .046, .044, .046, .051, .042, .018]); return smax(smax(np.abs(x - .138) - w, np.abs(z - .203) - .151, .03), np.abs(y - .3165) - .0105, .005)
add('soles', sole, (.07, .30, .04), (.23, .335, .37), .0075, WHITE, mir=1); add('laces', None, 0, 0, 0, WHITE, raw=[tube([tuple(rot(v(*q)[None], (.138, .33, .14), (0, 1, 0), 7)[0]) for q in ((.112, .382 - i * .0065, .170 + i * .022), (.138, .3895 - i * .0075, .172 + i * .022), (.164, .382 - i * .0065, .170 + i * .022))], .0036, 6) for i in range(4)], mir=1)

# ---------------------------------------------------------------- head
K = 1.10; NK = (0, 1.42, -.165)  # the head is a touch larger than life, as drawn people are
up = lambda p: (p - v(*NK)) / K + v(*NK)
hd = dict(torso=one, head=lambda P: st(1.39, 1.47, P[:, 1]))
def sc(f): return lambda p: f(up(p)) * K
def bb(lo, hi): return tuple(NK[i] + (lo[i] - NK[i]) * K for i in range(3)), tuple(NK[i] + (hi[i] - NK[i]) * K for i in range(3))
def face(p):
    q = ab(p); d = ell(q, (0, 1.562, -.122), (.0815, .094, .099)); d = smin(d, ell(q, (0, 1.508, -.080), (.0635, .062, .066)), .035); d = smin(d, sph(q, (0, 1.456, -.040), .0215), .042); d = smin(d, ell(q, (.034, 1.505, -.048), (.026, .024, .024)), .025); d = smin(d, chain(q, [(0, 1.545, -.022), (0, 1.520, -.0085), (0, 1.5125, -.014)], [.0055, .0082, .0075]), .012)
    d = smin(d, cone(q, (0, 1.36, -.175), (0, 1.475, -.135), .052, .050), .03); e = ell(rot(q, (.083, 1.530, -.122), (0, 1, 0), 18), (.0835, 1.530, -.122), (.0115, .0285, .0190)); return smin(d, e, .008)
add('face', sc(face), *bb((-.1, 1.36, -.24), (.1, 1.67, .0)), .0074, SKIN, hairf=.5, **hd)
rng = np.random.default_rng(11)
HC, HR = v(0, 1.572, -.130), v(.0895, .0945, .1035)  # the scalp: centre and half sizes
def hair(p):  # smooth cap under the tufts
    q = ab(p); d = ell(q, HC, HR); d = smin(d, ell(q, (0, 1.612, -.128), (.070, .066, .080)), .03); d = smax(d, -ell(q, (0, 1.520, .006), (.074, .100, .092)), .012); d = smax(d, -ell(q, (.085, 1.512, -.108), (.032, .040, .030)), .010); return smax(d, 1.492 - p[:, 1], .012)
def way(az, el): a, e = math.radians(az), math.radians(el); return np.array([math.sin(a) * math.cos(e), math.sin(e), math.cos(a) * math.cos(e)])  # 0 looks forward, 90 to the rider's left, 180 back
def tuft(a0, e0, a1, e1, w, lift, tip, bend=0., n=11):
    """One pointed lock lying on the head: from (a0, e0) to (a1, e1), w wide, lifted in the middle, flicked out at the tip."""
    u0, u1 = way(a0, e0), way(a1, e1); s = np.linspace(0, 1, n); om = math.acos(float(np.clip(u0 @ u1, -1, 1))); U = (np.sin((1 - s) * om)[:, None] * u0 + np.sin(s * om)[:, None] * u1) / math.sin(om); side = np.cross(u0, u1); side /= np.linalg.norm(side); U = U + side * (bend * np.sin(np.pi * s))[:, None]; U /= ln(U)[:, None]
    h = .015 + lift * np.sin(np.pi * s ** .8) + tip * s ** 2.2; C = HC + HR * U * (1 + h)[:, None]; T = np.gradient(C, axis=0); T /= ln(T)[:, None]; E = U / HR; E /= ln(E)[:, None]; B = np.cross(T, E); B /= ln(B)[:, None]; Z = np.cross(B, T); W = w * np.sin(np.pi * (.16 + .84 * s) ** .72)
    e = np.array([-1, -.6, -.2, .2, .6, 1.]); m = len(e); rd = 1 - np.abs(e) ** 1.7; P = (C[:, None] + B[:, None] * (e * W[:, None])[..., None] + Z[:, None] * ((rd - .45) * .40 * W[:, None])[..., None]).reshape(-1, 3); L = np.repeat(Z, m, 0) + np.repeat(B, m, 0) * np.tile(np.sign(e) * np.abs(e) ** .7 * .62, n)[:, None]; L /= ln(L)[:, None]; R_ = (P - HC) / (HR * HR); R_ /= ln(R_)[:, None]; N = .50 * L + .72 * R_; N /= ln(N)[:, None]
    TR = np.array([t for i in range(n - 1) for j in range(m - 1) for k in (i * m + j,) for t in ((k, k + 1, k + m + 1), (k, k + m + 1, k + m))]); bad = (np.cross(P[TR[:, 1]] - P[TR[:, 0]], P[TR[:, 2]] - P[TR[:, 0]]) * N[TR[:, 0]]).sum(1) < 0; TR[bad] = TR[bad][:, ::-1]; tone = np.tile(.66 + .42 * rd, n) * np.repeat(.80 + .26 * s, m); return P.astype(F), N.astype(F), TR, tone, np.repeat(s, m)
def tufts():
    o = []; j = lambda a: rng.normal(0, a); row = lambda n, a, b: [(a + (b - a) * (i + .5) / n + j(1.6)) for i in range(n)]
    for a in row(9, 122, 238): o.append(tuft(a, -8 + j(3), a + j(5), -50 + j(5), .0145, .02, .10 + abs(j(.06)), j(.07)))  # nape
    for a in row(11, 104, 256): o.append(tuft(a, 22 + j(3), a + (a - 180) * -.05 + j(5), -30 + j(6), .0195, .06, .20 + abs(j(.09)), j(.09)))
    for sg in (-1, 1):  # sides run down and back over the top of the ears
        for a, e, l in ((62, 24, 34), (72, 30, 42), (84, 34, 46), (97, 34, 46), (110, 30, 44)): o.append(tuft(sg * (a + j(2)), e + j(3), sg * (a + 17 + j(4)), e - l + j(5), .0180, .055, .13 + abs(j(.06)), sg * .05 + j(.04)))
        o.append(tuft(sg * 66, 12, sg * 72, -22, .0085, .01, .01))  # in front of the ear
    for a in row(10, 98, 262): o.append(tuft(a, 48 + j(3), a + j(7), -4 + j(8), .0235, .10, .30 + abs(j(.12)), j(.12)))
    for a in row(9, 84, 276): o.append(tuft(a, 74 + j(3), a + j(9), 20 + j(8), .0250, .15, .40 + abs(j(.14)), j(.14)))  # crown
    for a, t in zip(row(7, -62, 58), (.30, .34, .38, .40, .40, .36, .30)): o.append(tuft(a, 33 - abs(a) * .12, 180 - a * .9 + 14 + j(8), 64 + j(6), .0245, t + .05, .20 + abs(j(.12)), -.08 + j(.08)))  # swept up off the forehead and back
    for a, b, e, t in ((-34, -52, 22, .20), (-14, -36, 25, .24), (6, 30, 27, .26), (26, 46, 24, .22), (44, 58, 14, .16)): o.append(tuft(a, 72, b + j(4), e + j(3), .0165, t, .10, j(.06)))  # strands that fall back over the forehead
    for a, b, e, w, t in ((170, 146, 36, .0120, .62), (196, 226, 42, .0130, .70), (182, 188, 52, .0110, .58), (140, 112, 40, .0120, .55), (230, 256, 36, .0115, .60), (20, 60, 58, .0120, .52)): o.append(tuft(a, 78, b, e, w, .22, t))  # a few that will not lie down
    return o
TF = tufts(); tone = np.concatenate([t[3] for t in TF]); run = np.concatenate([t[4] for t in TF]).astype(F)
def big(t): P, N, T = t[:3]; return ((P - v(*NK)) * K + v(*NK)).astype(F), N, T
add('hair', sc(hair), *bb((-.11, 1.48, -.25), (.11, 1.70, -.01)), .0078, 0x221c28, hairf=1, gloss=.1, **hd)
add('tufts', None, 0, 0, 0, lambda P, N: (hx(HAIR)[None] * tone[:, None]).astype(F), raw=[big(t) for t in TF], hairf=1, gloss=.1, flut=lambda P: run ** 2 * .55, **hd)
gl = lambda p: rot(p, (.0345, 1.5455, -.0165), (0, 1, 0), -12)
add('lenses', sc(lambda p: ell(gl(p), (.0345, 1.5445, -.0135), (.0275, .0215, .0060))), *bb((.004, 1.515, -.035), (.068, 1.575, .002)), .0046, 0x1d1a2a, gloss=1, mir=1, **hd)
rs = lambda Q: [tuple((np.array(q, F) - v(*NK)) * K + v(*NK)) for q in Q]
add('glasses', None, 0, 0, 0, 0x15121c, raw=[tube(rs([tuple(rot(v(.0345 + math.cos(a) * .0282, 1.5445 + math.sin(a) * .0222, -.0130)[None], (.0345, 1.5455, -.0165), (0, 1, 0), 12)[0]) for a in np.linspace(0, 2 * math.pi, 21)]), .0026 * K, 6, 2, False), tube(rs([(.062, 1.549, -.020), (.076, 1.550, -.050), (.0875, 1.547, -.115), (.0875, 1.532, -.142)]), .0028 * K, 6), tube(rs([(.0075, 1.549, -.0085), (0, 1.5515, -.0065)]), .0026 * K, 6)], mir=1, gloss=.6, **hd)
add('brows', None, 0, 0, 0, 0x2a2028, raw=[tube(rs([(.014, 1.5745, -.0165), (.034, 1.5800, -.0195), (.056, 1.5755, -.0330)]), [.0030, .0046, .0016], 6)], mir=1, **hd)
add('moustache', None, 0, 0, 0, 0x6a4434, raw=[tube(rs([(.002, 1.5005, -.0135), (.012, 1.4990, -.0150), (.025, 1.4935, -.0215)]), [.0030, .0034, .0012], 6)], mir=1, **hd)
add('mouth', None, 0, 0, 0, 0x8c4a3c, raw=[tube(rs([(-.016, 1.4860, -.0195), (0, 1.4838, -.0150), (.018, 1.4868, -.0200)]), [.0010, .0020, .0010], 6)], **hd)

# ---------------------------------------------------------------- things with a picture on them
def grid(P, N, U, nu, nv): T = np.array([t for j in range(nv) for i in range(nu) for a in (j * (nu + 1) + i,) for t in ((a, a + 1, a + nu + 2), (a, a + nu + 2, a + nu + 1))]); k = (np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]) * N[T[:, 0]]).sum(1) < 0; T[k] = T[k][:, ::-1]; return P.astype(F), N.astype(F), T, U.astype(F)
def emblem():  # embroidered patch that lies on the back of the jacket
    n = 22; u, w = np.meshgrid(np.linspace(0, 1, n + 1), np.linspace(0, 1, n + 1)); u, w = u.ravel(), w.ravel(); S = .272; P = np.stack([(.5 - u) * S, 1.032 + w * S, np.full_like(u, -.62)], 1).astype(F); f = lambda p: torso(p, False) - .0115
    for _ in range(40): P[:, 2] += call(f, P) * .9
    N = grad(f, P, .006); N /= ln(N)[:, None]; return grid(P, N, np.stack([u, w], 1), n, n)
def scarf():  # two thick turns around the neck
    out = []
    for c, a, b, r, yy, tl, ph, v0 in (((0, -.186), .108, .112, .043, 1.395, .030, .4, 0.), ((0, -.180), .095, .098, .037, 1.447, .024, 2.2, .5)):
        n, m = 56, 14; th, fi = np.meshgrid(np.linspace(0, 2 * np.pi, n + 1), np.linspace(0, 2 * np.pi, m + 1)); th, fi = th.ravel(), fi.ravel()
        def S(t, q): rr = r * (1 + .10 * np.sin(3 * t + ph) + .07 * np.sin(5 * t + 1.3 * ph)) + .0032 * np.sin(q * 4 + t * 2 + ph) ; e = np.cos(q); h = np.sin(q) * 1.02; return np.stack([c[0] + np.sin(t) * (a + e * rr), yy - tl * np.cos(t) + .006 * np.sin(2 * t + ph) + h * rr, c[1] + np.cos(t) * (b + e * rr)], 1)
        P = S(th, fi); e = 1e-2; N = np.cross(S(th, fi + e) - S(th, fi - e), S(th + e, fi) - S(th - e, fi)); N /= ln(N)[:, None]; k = (N * (P - np.stack([c[0] + np.sin(th) * a, P[:, 1] * 0 + yy - tl * np.cos(th), c[1] + np.cos(th) * b], 1))).sum(1) < 0; N[k] *= -1; out.append(grid(P, N, np.stack([th / (2 * np.pi) * 5, fi / (2 * np.pi) * 1.5 + v0], 1), n, m))
    return out
def plate(): P = np.array([(.085, .452, -.968), (-.085, .452, -.968), (.085, .546, -.948), (-.085, .546, -.948)], F); P = rot(v(*(0, 0, 0))[None] + np.array([(.088, .450, -.9610), (-.088, .450, -.9610), (.088, .550, -.9610), (-.088, .550, -.9610)], F), (0, .50, -.955), (1, 0, 0), 12); n = rot(np.array([[0, 0, -1]], F), (0, 0, 0), (1, 0, 0), 12); return grid(P + n * .004, np.repeat(n, 4, 0), np.array([(0, 0), (1, 0), (0, 1), (1, 1)], F), 1, 1)
TEX = [('emblem', [emblem()], (.0, .0, .5, 1.), dict(torso=one)), ('scarf', scarf(), (.5, .5, 1., 1.), dict(torso=one, head=lambda P: one(P) * .25)), ('plate', [plate()], (.5, .0, 1., .5), {})]

# ---------------------------------------------------------------- build and write
def build():
    solid = [p for p in parts if p.get('f')]; t0 = time.time(); M = []
    for p in parts:
        if p.get('raw') is not None: g = p['raw']; P = np.concatenate([a[0] for a in g]); N = np.concatenate([a[1] for a in g]); b = np.cumsum([0] + [len(a[0]) for a in g[:-1]]); T = np.concatenate([a[2] + k for a, k in zip(g, b)])
        else: P, N, T = mesh(p['f'], p['lo'], p['hi'], p['h'])
        if p.get('mir'): q = P * v(-1, 1, 1); T = np.concatenate([T, T[:, ::-1] + len(P)]); P = np.concatenate([P, q]); N = np.concatenate([N, N * v(-1, 1, 1)])
        M.append((p, P, N, T)); print(f"{p['name']:16s} {len(P):6d} v {len(T):6d} t", flush=True)
    for nm, g, uv, o in TEX: P = np.concatenate([a[0] for a in g]); N = np.concatenate([a[1] for a in g]); b = np.cumsum([0] + [len(a[0]) for a in g[:-1]]); T = np.concatenate([a[2] + k for a, k in zip(g, b)]); M.append((dict(name=nm, c=0xffffff, uv=(uv, np.concatenate([a[3] for a in g])), **o), P, N, T))
    def scene(p, skip=None):  # everything together, for soft shade in the corners
        d = np.full(len(p), 1., F)
        for q in solid:
            lo, hi = v(*q['lo']) - .06, v(*q['hi']) + .06
            for s in ((1, -1) if q.get('mir') else (1,)): e = p * v(s, 1, 1); k = ((e > lo) & (e < hi)).all(1); d[k] = np.minimum(d[k], call(q['f'], e[k])) if k.any() else d[k]
        for c in (FA, RA): d = np.minimum(d, wheel(p, c, .225, .047, .04))
        return np.minimum(d, p[:, 1])
    out = []
    for p, P, N, T in M:
        ao = np.zeros(len(P), F); w = 1.
        for s in (.012, .028, .055, .10): ao += w * np.clip(s - scene(P + N * (s + .002)), 0, s) / s; w *= .75
        ao = np.clip(1 - ao / 2.73 * 1.55, 0, 1); c = p['c']; C = c(P, N) if callable(c) else np.repeat(hx(c)[None], len(P), 0); g = lambda k: p[k](P).astype(F) if callable(p.get(k)) else np.full(len(P), float(p.get(k) or 0), F)
        A = np.stack([*C.T, g('glow'), ao, g('gloss'), g('hairf'), np.full(len(P), p.get('spin', 0) / 2., F), g('steer'), g('torso'), g('head'), g('flut')], 1); out.append((p, P, N, T, A))
    print(f'{time.time() - t0:.1f} s'); return out
def pack(out, path):
    H, blob = {}, []
    def put(a): a = a.astype(np.int32); d = np.diff(a, axis=0, prepend=np.zeros((1,) + a.shape[1:], np.int32)) if a.ndim > 1 else np.diff(a, prepend=0); z = ((d << 1) ^ (d >> 31)).astype(np.uint32); z = z.T.reshape(-1); blob.extend([(z & 255).astype(np.uint8).tobytes(), (z >> 8 & 255).astype(np.uint8).tobytes(), (z >> 16 & 255).astype(np.uint8).tobytes()])
    for nm, sel in (('solid', [o for o in out if 'uv' not in o[0]]), ('pic', [o for o in out if 'uv' in o[0]])):
        P = np.concatenate([o[1] for o in sel]); N = np.concatenate([o[2] for o in sel]); A = np.concatenate([o[4] for o in sel]); b = np.cumsum([0] + [len(o[1]) for o in sel[:-1]]); T = np.concatenate([o[3] + k for o, k in zip(sel, b)]); H[nm] = dict(v=len(P), t=len(T), parts={o[0]['name']: [int(k), len(o[1])] for o, k in zip(sel, b)}); put(np.round(P * 20000)); put(np.round(np.clip(N, -1, 1) * 127)); put(np.round(np.clip(A, 0, 1) * 255)); put(T.reshape(-1))
        if nm == 'pic': put(np.round(np.concatenate([np.stack([uv[0] + (uv[2] - uv[0]) * (U[:, 0] if o[0]['name'] != 'scarf' else U[:, 0]), uv[1] + (uv[3] - uv[1]) * U[:, 1]], 1) if o[0]['name'] != 'scarf' else U + 2 for o in sel for uv, U in (o[0]['uv'],)]) * 8000))
    h = json.dumps(H).encode(); h += b' ' * (-len(h) % 4); os.makedirs(os.path.dirname(path), exist_ok=True); z = zlib.compress(np.uint32(len(h)).tobytes() + h + b''.join(blob), 9); open(path, 'wb').write(z); print({k: (a['v'], a['t']) for k, a in H.items()}, len(z) // 1024, 'KB')
if __name__ == '__main__': pack(build(), sys.argv[1] if len(sys.argv) > 1 else 'world/assets/rider/rider.bin')
