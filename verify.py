#!/usr/bin/env python3
"""Finite checks for Quantitative Littlewood counting and linear Hausdorff bounds.

Run with python3 -I -B verify.py (Python 3.9 or later, standard library).
The only numerical input to a proof is the rational inequality (25), checked
in two ways by order_statistic_tests. Other tests illustrate finite steps.
They do not verify rigidity, the limiting arguments, or the main theorem.

For nontrivial searches psi and log2_modulus are reference pseudocode.
A required word table has at least 2^16384 entries, beyond the CPython
sequence-length limit. The tests never attempt to allocate that table.
"""

from collections import Counter
from fractions import Fraction as F
from itertools import product
from math import ceil, floor, fsum, gcd, log, log2, prod
from random import Random
from sys import maxsize

if not __debug__:
    raise RuntimeError("Use Python with assertions enabled")

rng = Random(341397)
I = (1, 0, 0, 0, 1, 0, 0, 0, 1)
D = (1, 2, F(1, 2))
TX = (F(1, 2), 4, F(1, 2))
TB = (F(1, 4), 2, 2)
MODES = ((D, 4), (TX, 3), (TB, 6))


def det(g):
    a, b, c, d, e, f, h, i, j = g
    return a*(e*j-f*i) - b*(d*j-f*h) + c*(d*i-e*h)


def mul(g, h):
    return tuple(sum(g[i+k]*h[3*k+j] for k in range(3))
                 for i in (0, 3, 6) for j in range(3))


def adj(g):
    a, b, c, d, e, f, h, i, j = g
    return (e*j-i*f, c*i-b*j, b*f-e*c,
            f*h-d*j, a*j-c*h, c*d-a*f,
            d*i-e*h, b*h-a*i, a*e-b*d)


def tau(x, y):
    return (1, 0, 0, x, 1, 0, y, 0, 1)


def conj(g, d):
    return tuple(v*F(d[i//3], d[i % 3]) for i, v in enumerate(g))


def dist(g, h=I):
    return max(abs(x-y) for x, y in zip(g, h))


def nn(x, q):
    z = (2*x+q)//(2*q)
    return z, abs(x-z*q)


def test_angular_endpoints():
    # Integral completions with nonzero (1,2) or (1,3), including wrap.
    # Without (1), a single small group can carry many joint prefixes.
    r = F(1, 128)
    changed = wrapped = count = 0
    for p in (5, 23, 53, 131):
        Q = 128*p*p
        depth = (Q*Q).bit_length()-1
        for axis in (0, 1):
            ref = (F(1,p), 0) if not axis else (0, F(1,p))
            prefixes = set()
            for t in range(2, p+1):
                j = t*p
                a = pow(1-t, -1, j)
                c = (a*(1-t)-1)//j
                x = F(a, p) + c
                w = floor(x)
                a, c = a-j*w, c-(1-t)*w
                x -= w
                gamma = ((a, j, 0, c, 1-t, 0, 0, 0, 1) if not axis else
                         (a, 0, j, 0, 1, 0, c, 0, 1-t))
                assert det(gamma) == 1 and mul(gamma, adj(gamma)) == I
                z = (x, 0) if not axis else (0, x)
                h = mul(mul(tau(*ref), gamma), adj(tau(*z)))
                assert dist(h) == j and h[1+axis] == j
                assert nn(p*ref[axis], 1)[1] == 0
                prefixes.add(tuple(floor(v*(1 << depth)) for v in z))
                changed += 1
                for A in ((F(1,Q), 1, Q), (F(1,Q), Q, 1)):
                    assert dist(conj(h, A)) <= r
                # First column can be altered by last two if the parameters
                # move by the corresponding integers. This keeps h fixed.
                for dx, dy in ((0,0), (-2,5), (1,-1)):
                    alt = mul(gamma, tau(dx,dy))
                    assert mul(mul(tau(*ref), alt), adj(tau(z[0]+dx,z[1]+dy))) == h
                    assert det(alt) == 1
                    wrapped += 1
            assert len(prefixes) == p-1
    # Separation bound for phases and circular arcs, including endpoints.
    for Q in range(2, 73):
        for p in (83, 97, 151):
            for m in range(1, 7):
                a = rng.randrange(1,p)
                delta = min(nn(j*a,p)[1] for j in range(1,Q+1))
                js = [j for j in range(-Q//2+1, Q//2+1)
                      if nn(j*a,p)[1] <= m]
                assert delta > 0 and (len(js)-1)*delta <= 2*m
                count += 1
    assert (changed,wrapped) == (416,1248)
    print("endpoints: nonidentity changes, column shifts, spacing tests",
          changed,wrapped,count)


def test_matrix_packing():
    # Distinct expansion weights. Solve the last entry at all 2^8 corners.
    assert [D[i]/F(D[j]) for i, j in ((1,0),(0,2),(1,2))] == [2,2,4]
    assert 4*(pow(2048, 8))*pow(2, 4) == pow(2, 94) < pow(2, 100)
    count = 0
    for r in (F(1,100), F(1,4096)):
        assert pow(1-3*r/16, -4) - 1 < r
        for k in (1, 4, 13):
            gset = []
            amt = r/1024
            for signs in product((-1,1), repeat=8):
                free = [I[h]+signs[h]*amt*min(1,pow(F(D[h%3],D[h//3]), k))
                        for h in range(8)]
                minor = free[0]*free[4]-free[1]*free[3]
                assert F(1,2) < minor < 2
                g = tuple(free + [(1-det(free+[0]))/minor])
                assert det(g) == 1 and abs(g[8]-1) <= 10*amt
                assert dist(g) <= r/16
                assert dist(conj(g, tuple(pow(F(x), k) for x in D))) <= r/16
                gset.append(g)
                count += 1
            for _ in range(12):
                v,w,x,y = rng.sample(gset,4)
                h = mul(mul(adj(v),w),mul(adj(x),y))
                for j in (0,k//2,k):
                    assert dist(conj(h,tuple(pow(F(x), j) for x in D))) < r
    for _ in range(360):
        s,t = rng.randrange(14),rng.randrange(14)
        x,y = F(rng.randint(-3,3),1<<37),F(rng.randint(-3,3),1<<37)
        u,v = 2*s+t,s+2*t
        h = conj(tau(x,y),(F(1,1<<(s+t)),1<<s,1<<t))
        assert h == tau(x*(1<<u),y*(1<<v))
        assert conj(h,TX)==tau(8*h[3],h[6])
        assert conj(h,TB)==tau(8*h[3],8*h[6])
        assert u+v==3*(s+t) and u-v==s-t
    print("packing: determinant-one corners, exact shear trials", count,360)


def test_rays():
    # Integer-time analogue. Recover the primitive labels on a trimmed
    # triangle, compare all short-vector visits to the primitive union.
    totals = [0]*4
    for n,trim,B in ((11,2,1),(15,3,2)):
        A = 4*B
        for p in (7,8,23,128,257):
            for a,b in [(0,0),(1,0),(p-1,1),(1,-2)] + [
                    (rng.randrange(p),rng.randrange(p)) for _ in range(20)]:
                raw,primitive,used = set(),set(),set()
                for q in range(1, (1 << (n-trim))//A+1):
                    i,x = nn(q*a,p)
                    j,y = nn(q*b,p)
                    if (A*max(x,y) << trim)>p:
                        continue
                    aa = n if x==0 else min(n,(p//(A*x)).bit_length()-1)
                    bb = n if y==0 else min(n,(p//(A*y)).bit_length()-1)
                    base = (A*q-1).bit_length()
                    patch = {(s,t) for s in range(trim,aa+1) for t in range(trim,bb+1)
                             if base <= s+t <= n-trim}
                    if not patch:
                        continue
                    raw |= patch
                    if gcd(q,i,j)!=1:
                        continue
                    primitive |= patch
                    totals[1] += 1
                    h = aa+bb-base
                    assert len(patch) <= (h+1)*(h+2)//2
                    for k in range(1,(1 << trim)+1):
                        if pow(k, 3)>pow(B, 3)*(1<<h):
                            break
                        m = k*q
                        assert m not in used and m <= 1<<n
                        assert nn(m*a,p)==(k*i,k*x)
                        assert nn(m*b,p)==(k*j,k*y)
                        assert gcd(m,k*i,k*j)==k and 64*m*k*k*x*y<=p*p
                        used.add(m)
                assert raw==primitive
                totals[0]+=1
                totals[2]+=len(used)
                totals[3]+=len(raw)
    assert totals[2]>totals[1]>0 and totals[3]>0
    # Rational bound on (h^2/2)2^(-h/3) after changing from bits to nats.
    assert 1+F(7,10)+pow(F(7,10), 2)/2+pow(F(7,10), 3)/6 > 2
    for h in range(1001):
        assert pow(F(49*h*h,200), 3) <= 27*(1<<h)
    # Two different rays would claim the same denominator without trimming.
    assert nn(1,8)==(0,1) and nn(8,8)==(1,0) and 8*0!=1
    print("rays: samples, primitive rays, distinct hits within cases, sites",*totals)


def test_windows():
    lo, hi = .25,.5
    area = fsum((hi-lo)/16384/(lo+(hi-lo)*(i+.5)/16384) for i in range(16384))
    assert abs(pow(area, 2)-pow(log(2), 2)) < 2.e-9
    hits = 0
    for _ in range(8500):
        p = rng.randrange(5,1299)
        q = rng.randrange(1,518)
        x = nn(rng.randrange(p)*q,p)[1]/p
        y = nn(rng.randrange(p)*q,p)[1]/p
        if x*y == 0:
            continue
        e = pow(2.0, rng.randrange(-6,9))
        s = max(0,log2(lo/x))+rng.random()
        t = max(0,log2(lo/y))+rng.random()
        if lo<x*pow(2, s)<hi and lo<y*pow(2, t)<hi and q*x*y<e:
            assert s < log2(lo/x)+1 and t < log2(lo/y)+1
            assert q < 16*e*pow(2, s+t)
            hits += 1
    assert hits > 600
    # Angular block starts integrated over the offset. In integer time
    # the analog is a partition of all possible complete-block starts.
    for m in range(61):
        for k in range(1,18):
            starts = []
            for r in range(k):
                v = list(range(r,m-k+1,k))
                assert m-k*len(v) <= 2*k
                starts.extend(v)
            assert sorted(starts) == list(range(m-k+1))
    print("windows: interior hits, offset partitions",hits,61*17)


def test_spectrum():
    # Independent exact line integration, including different left-end weights.
    def integral(nodes):
        return sum((r-l)*(x+y)/2 for (l,x),(r,y) in zip(nodes,nodes[1:]))
    plus = integral([(F(0),0),(F(1),1),(F(3,2),0)])
    minus = integral([(F(0),F(3,2)),(F(3,5),0)])/2
    assert (plus,minus) == (F(3,4),F(9,40))
    ap, bp = F(1,2), F(1,4)
    aq, bq = (plus+minus)*F(2,3), -F(5,4)*F(2,3)
    weight = -bq/(bp-bq)
    c = weight*ap+(1-weight)*aq
    assert (weight,c)==(F(10,13),F(139,260))
    for t in range(201):
        d=F(t,100)
        assert d/2-2*d*d/(6+d) == 3*d*(2-d)/(2*(6+d))
        tstar=(aq-ap)*d/(bp-bq)
        assert tstar==9*d/65 and ap*d+bp*tstar==aq*d+bq*tstar==c*d
    assert F(2,7)<F(1,2)<c<1
    # Exact integrals of the endpoint terms from (14) for entropies
    # given by ranks of shared and independent binary digits.
    # G(x,y) uses floor-indexed step profiles. The integration mesh contains
    # every step breakpoint of both sections, so midpoint sums are exact.
    # At a fixed y the left endpoint contributes the joint entropy h(y).
    def entropy_table(xs,ys):
        return [[F(len(set(xs[:i]+ys[:j])),n)
                 for j in range(2*n+1)] for i in range(2*n+1)]
    n = 6
    checked = 0
    # With n = 6 the mesh 1/(10n) also includes the endpoints 3/2 and 3/5.
    # h-dx may have a root within a step, so integrate the positive part exactly.
    for _ in range(120):
        xs=list(range(2*n))
        ys=[rng.randint(0,3*n) for _ in range(2*n)]
        d=F(rng.randint(1,n),n)
        G=entropy_table(xs,ys)
        h=[G[j][j] for j in range(2*n+1)]
        T=F(0)
        for i in range(2*n):
            l,r = F(i,n),F(i+1,n)
            m=min(r,max(l,h[i]/d))
            T+=(m-l)*h[i]-d*(m*m-l*l)/2
        P = B = F(0)
        M=10*n
        for j in range(3*M//2):
            y=F(2*j+1,2*M)
            x=min(2*y,3-y)
            P+=(G[int(n*x)][int(n*y)]-h[int(n*y)])/M
        for j in range(3*M//5):
            w=F(2*j+1,2*M)
            x=(3-w)/2
            B+=(G[int(n*x)][int(n*(x+w))]-G[int(n*w)][int(n*2*w)])/(2*M)
        assert sum(h[:-1])/(4*n) >= d/2+T/4-F(1,2*n)
        assert (P+B)*F(2,3) >= d*aq+T*bq-F(2,n)
        assert pow(h[-1], 2)/16 <= sum(h[:-1])/(4*n)+F(1,n)
        checked+=1
    print("spectrum: exact weights, moving fraction, step profiles", weight,c,checked)


def test_decoding():
    # Local decoder with wrap modulus 4r, 16 good bins per r.
    # Test each erasure mask, at multiple initial widths.
    classes = 0
    for k in range(1,5):
        N=pow(8, k)
        for numer in (4,6,7):
            for mask in range(1<<k):
                groups=Counter()
                for i in range(N):
                    name=tuple(-1 if mask & (1<<j)
                               else (i*numer*4*pow(8, j)//N)%64 for j in range(k))
                    groups[name]+=1
                # Two independent copies, including simultaneous erasures.
                assert max(groups.values()) <= 6*pow(8, bin(mask).count('1'))
                assert pow(max(groups.values()), 2) <= 64*pow(2, 6*bin(mask).count('1'))
                classes+=len(groups)
    def entropy(dist):
        return -fsum(v*log2(v) for v in dist if v)
    # Kraft lengths and a raw tag that merges several words. Each raw
    # word may span all fine outcomes. Each named word spans few.
    for a in (3,4,6):
        for k in (2,4,8,40):
            for _ in range(10):
                n=64
                counts = Counter(rng.randrange(10) for _ in range(n))
                prob=[F(counts[i],n) for i in range(10)]
                costs=[ceil(-log2(p))+1 if p else 12 for p in prob]
                assert sum(F(1,1<<l) for l in costs)<=1
                erased=[rng.randint(0,2) for p in prob]
                raw=[l+100*u>a*k+100 for l,u in zip(costs,erased)]
                tags=[p for p,r in zip(prob,raw) if not r]+[sum(p for p,r in zip(prob,raw) if r)]
                bill=sum(p*(1+min(a*k+100,l+100*u))
                         for p,l,u in zip(prob,costs,erased))
                residual=sum(p*(a*k+100 if r else 100*u)
                             for p,r,u in zip(prob,raw,erased))
                assert entropy(tags)+float(residual)<=float(bill)+1.e-11
    print("local word classes, tagged Kraft tests",classes,120)


def test_trees():
    checked=0
    for branch in (2,4):
        for depth in (2,3,4):
            L=pow(branch, depth)
            for _ in range(120):
                occupied=rng.getrandbits(L) or 1
                d=rng.randrange(1+int(log2(branch)))
                # Unit is a leaf price. Compare the tree optimum to every
                # child sum and push the full mass down with integral flows.
                table=[[0]*pow(branch, i) for i in range(depth+1)]
                table[-1]=[(occupied>>i)&1 for i in range(L)]
                for j in reversed(range(depth)):
                    for i in range(pow(branch, j)):
                        table[j][i]=min(1<<(d*(depth-j)),
                                        sum(table[j+1][i*branch:(i+1)*branch]))
                levels=[table[0][0]]
                for j in range(1,depth+1):
                    row=[]
                    for i,cap in enumerate(levels):
                        for child in table[j][i*branch:(i+1)*branch]:
                            row.append(min(cap,child))
                            cap-=row[-1]
                        assert cap==0
                    levels=row
                    assert sum(row)==table[0][0]>0
                    assert max(row)<=1<<(d*(depth-j))
                    H=log2(sum(row))-fsum(p*log2(p) for p in row if p)/sum(row)
                    assert H+1.e-12 >= d*j + log2(sum(row))-d*depth
                assert all(not v or (occupied>>i)&1 for i,v in enumerate(levels))
                checked+=1
    print("trees: projected and joint mass assignments",checked)


def thresholds(K):
    """Critical points of the order statistics, using only integers."""
    points={(0,1),(1,2)}
    for k in range(1,K+1):
        for i in range(k+1):
            g=gcd(i,2*k)
            points.add((i//g,2*k//g))
        for j in range(1,k):
            # Each step advances one or both of the piece counters.
            u=v=0
            while u<k and v<j:
                A,B= (u,2*k) if u*j>=v*k else (v,2*j)
                C,E= (u+1,2*k) if (u+1)*j <= (v+1)*k else (v+1,2*j)
                a,b=(1-2*(u%2))*k*k, (1-2*(v%2))*j*j
                p=a*((u+1)//2)-b*((v+1)//2)
                q=a*k-b*j
                if q<0:
                    p,q=-p,-q
                if p*B>A*q and p*E<C*q:
                    g=gcd(p,q)
                    points.add((p//g,q//g))
                uu=(u+1)*j
                vv=(v+1)*k
                u+=uu<=vv
                v+=vv<=uu
            assert u==k and v==j
    maxima=[(0,1)]*K
    for p,q in points:
        vals=sorted(k*k*min((k*p)%q,(-k*p)%q) for k in range(1,K+1))
        for i,v in enumerate(vals):
            a,b=maxima[i]
            if a*q<b*v:
                maxima[i]=(v,q)
    return [F(*v) for v in maxima],len(points)


def direct_thresholds(K):
    # Independent all-knots implementation. Obtain each affine function
    # from values at the two ends, without using the piece formula.
    knots=sorted({F(i,2*k) for k in range(1,K+1) for i in range(k+1)})
    def values(x):
        return [k*k*abs(k*x-round(k*x)) for k in range(1,K+1)]
    best=[0]*K
    for l,r in zip(knots,knots[1:]):
        L,R=values(l),values(r)
        pts={l,r}
        for i in range(K):
            for j in range(i):
                a=L[i]-L[j]
                b=R[i]-R[j]
                if a*b<0:
                    pts.add(l+(r-l)*a/(a-b))
        for p in pts:
            best=[max(x,y) for x,y in zip(best,sorted(values(p)))]
    return best


def cell_upper_bounds(K=96, mesh=16384):
    """Bound all ranks by sorting separate maxima on each closed cell."""
    assert mesh % 2 == 0 and mesh > 2*K
    half = mesh // 2
    best = [0] * K
    for p in range(half):
        upper = []
        for k in range(1, K+1):
            # Residues at the two endpoints, unwrapped from the left.
            left = (k*p) % mesh
            right = left + k
            if left <= half <= right:
                peak = half
            else:
                # A zero inside a cell cannot produce a larger maximum.
                x = right % mesh
                peak = max(min(left, mesh-left), min(x, mesh-x))
            upper.append(k*k*peak)
        best = list(map(max, best, sorted(upper)))
    return [F(u, mesh) for u in best]


def lower_constant(bounds):
    """Rational lower bound from (25), using pi < 22/7."""
    assert all(0 < c <= F(j*j, 2) for j, c in enumerate(bounds, 1))
    gain = sum(1/c - F(2, j*j) for j, c in enumerate(bounds, 1))
    return 4 + 12*F(7, 22)*F(7, 22)*gain


def decimal_floor(x):
    scale = 1_000_000_000_000
    whole, fraction = divmod(floor(scale*x), scale)
    return f"{whole}.{fraction:012d}"


def order_statistic_tests():
    upper = cell_upper_bounds()
    partials = [
        sum(1/c - F(2, j*j) for j, c in enumerate(upper[i:i+16], i+1))
        for i in range(0, 96, 16)
    ]
    floors = [floor(1_000_000*b) for b in partials]
    assert floors == [681767, 55123, 6397, 392, 0, 0]
    assert sum(floors) == 743679
    rounded = 4 + 12*F(7, 22)*F(7, 22)*F(sum(floors), 1_000_000)
    simple = lower_constant(upper)
    assert simple >= rounded > F(49, 10)
    print("continued fractions: partial sums in millionths, rounded down", *floors)
    print("continued fractions: 8192 closed cells, lower bound rounded down",
          decimal_floor(simple))
    for K in range(1,13):
        assert thresholds(K)[0]==direct_thresholds(K)
    a,count=thresholds(96)
    assert count==265660
    assert a[:5]==[F(162,365),F(1296,737),F(25,7),F(76176,13895),F(136125,18031)]
    assert a == sorted(a) and all(c <= u for c, u in zip(a, upper))
    lower = lower_constant(a)
    assert lower >= simple > F(49, 10)
    print("continued fractions: 96 multipliers, candidates, lower bound rounded down",
          count, decimal_floor(lower))


def test_cf():
    total=0
    for _ in range(100):
        digits=[rng.randint(1,8) for _ in range(50)]
        q0,q=0,1
        p0,p=1,0
        rows=[]
        for a in digits:
            rows.append((q0,q,p0,p,a))
            q0,q=q,a*q+q0
            p0,p=p,a*p+p0
        alpha=F(p,q)
        seen=set()
        for r,s,u,v,a in rows[5:-2]:
            # Cylinder conditional probability by its two endpoint ratios.
            assert abs(u*s-v*r)==1
            y=F(r,s)
            z=F(v,s)
            prob=abs(F(v*a+u,s*a+r)-z)/abs(F(v+u,s+r)-z)
            assert prob==(1+y)/(a+y)
            assert s*abs(s*alpha-v)<F(1,a)
            for k in range(1,13):
                if abs(k*(s*alpha-v))>=F(1,2):
                    continue
                assert round(k*s*alpha)==k*v
                assert gcd(k*s,k*v)==k and k*s not in seen
                seen.add(k*s)
                total+=1
    # Uniform disjoint doubling used for the analytic 9/2.
    for j in range(1,26):
        for p in range(108):
            chosen=set()
            for i in range(1,j+1):
                k=i if 2*i<=j or 9*nn(i*p,216)[1]<=4*216 else 2*i
                assert 9*k*k*nn(k*p,216)[1]<=4*j*j*216
                chosen.add(k)
            assert len(chosen)==j and max(chosen)<=2*j
    print("continued fractions: distinct convergent multiples, doubling cases",total,25*108)


# Reference pseudocode for (20) and (21) under an unbounded-storage model.
# item_tuples stores a whole word-length table as one tuple in rules().
# Already at b = 4 one good letter and the exceptional letter force a
# sequence length beyond sys.maxsize. Only the small components are tested.
class Box:
    """Closed interval. Division is only by a positive exact rational."""
    __slots__ = ("l","h")
    def __init__(self,x,y=None):
        self.l=F(x)
        self.h=F(y if y is not None else x)
        assert self.l<=self.h

    def __add__(self,y):
        y=interval(y)
        return Box(self.l+y.l,self.h+y.h)

    __radd__=__add__

    def __neg__(self):
        return Box(-self.h,-self.l)

    def __sub__(self,y):
        return self+(-y)

    def __rsub__(self,y):
        return y+(-self)

    def __mul__(self,y):
        y=interval(y)
        pts=[a*b for a in (self.l,self.h) for b in (y.l,y.h)]
        return Box(min(pts),max(pts))

    __rmul__=__mul__

    def __truediv__(self,y):
        assert y>0
        return self*F(1,y)

    def __abs__(self):
        return Box(max(0,self.l,-self.h),max(self.h,-self.l))

    def contains(self,y):
        return self.l<=y<=self.h


def interval(x):
    return x if isinstance(x,Box) else Box(x)


def interval_max(x,y):
    x,y=interval(x),interval(y)
    return Box(max(x.l,y.l),max(x.h,y.h))


def clip(x):
    return Box(min(1,max(0,x.l)),min(1,max(0,x.h)))


def item_tuples(factory,L):
    """Lexicographic product without recursion or cached copies of the alphabet."""
    if L==0:
        yield ()
        return
    stack=[iter(factory())]
    prefix=[]
    while stack:
        try:
            v=next(stack[-1])
        except StopIteration:
            stack.pop()
            if prefix:
                prefix.pop()
            continue
        if len(stack)==L:
            yield tuple(prefix)+(v,)
        else:
            prefix.append(v)
            stack.append(iter(factory()))


def sequences(factory,H,start=0):
    for length in range(start,H+1):
        yield from item_tuples(factory,length)


def rat(H):
    for b in range(1,H+1):
        for a in range(-H,H+1):
            if gcd(a,b)==1:
                yield F(a,b)


def matrices(H):
    for g in item_tuples(lambda:range(-H,H+1),9):
        if det(g)==1:
            yield g


def norm(g):
    return max(map(abs,g))


def bumps(H):
    for P in item_tuples(lambda:rat(H),9):
        if det(P)!=1:
            continue
        for inner,outer in item_tuples(lambda:rat(H),2):
            if 0<inner<outer:
                yield P,inner,outer


def admissible_chart(bump,r,D0):
    P,a0,a1=bump
    return (2*pow(1+norm(P)+a1, 2)<=D0 and 100*pow(D0, 2)*r<=1
            and 100*D0*a1<=r and 0<a0<a1 and det(P)==1)


def rules(b,H):
    for r in rat(H):
        if not F(1,H)<=r<=F(1,100):
            continue
        for D0 in range(1,H+1):
            if 100*D0*D0*r>1:
                break
            def alphabet():
                return (x for x in bumps(H) if admissible_chart(x,r,D0))
            for syms in sequences(alphabet,H):
                for k in range(1024<<b,H+1):
                    for lengths in item_tuples(lambda:range(H+1),pow(1+len(syms), k)):
                        if sum(1<<(H-l) for l in lengths)<=1<<H:
                            yield (syms,k,lengths)


def coboundaries(H):
    for A in item_tuples(lambda:rat(H),3):
        if min(A)<=0 or prod(A)!=1:
            continue
        # All shifts are <=log_2 H in magnitude for this rational list.
        for c in rat(H):
            for terms in sequences(lambda:bumps(H),H):
                yield (c,A,terms)


def packages(b,H):
    def weighted_rules():
        for w in rat(H):
            if 0<w<=1:
                for rule in rules(b,H):
                    yield w,rule
    for mix in sequences(weighted_rules,H,1):
        if sum(q for q,_ in mix)!=1:
            continue
        for V in sequences(lambda:coboundaries(H),H):
            if sum(abs(c) for c,_,_ in V)<=H:
                for resolution in range(1,H+1):
                    yield mix,V,resolution


UNIT=(F(1),F(1),F(1))


def bump_value(G,A,bump,lifts):
    P,x,y=bump
    AG=tuple(z*A[i//3] for i,z in enumerate(G))
    out=Box(0)
    for gamma in lifts:
        L=mul(AG,gamma)
        d=Box(0)
        for u,v in zip(L,P):
            d=interval_max(d,abs(u-v))
        out=interval_max(out,clip((y-d)/(y-x)))
    return out


def observation_cost(mode,rule,evalb):
    T,a=mode
    syms,k,lengths=rule
    probs=[]
    for i in range(k):
        A=tuple(pow(t, i) for t in T)
        row=[]
        unused=Box(1)
        for bump in syms:
            p=evalb(A,bump)
            row.append(unused*p)
            unused=unused*(1-p)
        probs.append(row+[unused])
    exc=len(syms)
    words=item_tuples(lambda:range(exc+1),k)
    out=Box(0)
    for word,L in zip(words,lengths):
        val=1+min(a*k+100,L+100*word.count(exc))
        out+=val*prod(probs[i][letter] for i,letter in enumerate(word))
    return out/(a*k)


def left_side(mode,mix,V,evalb):
    left=sum(w*observation_cost(mode,rule,evalb) for w,rule in mix)
    for c,A,terms in V:
        left-=c*(prod(evalb(A,t) for t in terms)-prod(evalb(UNIT,t) for t in terms))
    return left


def vector_flags(G,v,e,delta):
    y,x1,x2=[sum(G[i+j]*v[j] for j in range(3)) for i in (0,3,6)]
    x1,x2=abs(x1),abs(x2)
    short=max(abs(y).h,x1.h,x2.h)<delta
    hit=(y.l>0 and min(x1.l,x2.l)>F(1,4) and max(x1.h,x2.h)<F(1,2)
         and (y*x1*x2).h<e)
    return hit,short


def box_test(b,e,mode,package):
    mix,V,J0=package
    eta=F(1,1<<b)
    delta=F(1,1<<(3*b+13))
    L0=100*(1<<(6*b+26))
    for c,A,terms in V:
        for P,x,y in terms:
            L0=max(L0,ceil(3*(norm(P)+y)/min(A)),ceil(3*(norm(P)+y)))
    M=ceil(6*pow(L0, 2)*(16*e+2))
    ell=sum(F(1,j*(1<<j)) for j in range(1,J0+1))+F(1,1<<J0)
    for indices in item_tuples(lambda:range(-L0*J0,L0*J0),9):
        G=tuple(Box(F(i,J0),F(i+1,J0)) for i in indices)
        if not det(G).contains(1):
            continue
        def evalb(A,t):
            P,x,y=t
            U=ceil(F(18*pow(L0, 2),1)*(norm(P)+y)/min(A))
            return bump_value(G,A,t,matrices(U))
        upper=left_side(mode,mix,V,evalb).h
        short=False
        hits=0
        for v in item_tuples(lambda:range(-M,M+1),3):
            if v==(0,0,0):
                continue
            f,g=vector_flags(G,v,e,delta)
            hits+=int(f)
            short|=g
        if upper>=F(hits,1)/(4*e*pow(ell, 2))+int(short)+eta:
            return False
    return True


def passes(b,H):
    if H<1<<(b+30):
        return False
    for i in range(1<<b,(1<<(3*b))+1):
        e=F(i,1<<(2*b))
        for mode in MODES:
            if not any(box_test(b,e,mode,p) for p in packages(b,H)):
                return False
    return True


def root8(n):
    lo,hi=0,1
    while pow(hi, 8)<=n:
        hi*=2
    while hi-lo>1:
        m=(lo+hi)//2
        if pow(m, 8)<=n:
            lo=m
        else:
            hi=m
    return lo


def schedule_index(n,predicate=passes):
    H=root8(n)
    for b in range(H.bit_length()-1-30,3,-1):
        if predicate(b,H):
            return b
    return 0


def psi(N):
    """Equation (20). Reference pseudocode outside the constant range."""
    assert isinstance(N,int) and N>=1
    return F(1,1<<schedule_index(N.bit_length()-1))


def log2_modulus(b):
    """Reference pseudocode for the exponent in (21). Never run by tests."""
    assert b>=4
    h=1<<(b+30)
    while not passes(b,h):
        h+=1
    return pow(h, 8)


def test_certificates():
    for k in range(6):
        assert list(item_tuples(lambda:range(3),k))==list(product(range(3),repeat=k))
    assert len(list(rat(3)))==15 and len(list(matrices(1)))==3480
    # Interval arithmetic must contain exact point evaluations. Exercise
    # both inner/outer chart radii, one overlapping bump and coboundaries.
    r=F(1,10000)
    a=F(1,pow(10, 8))
    bump=(I,a,2*a)
    shift=(tau(a,0),a,2*a)
    assert admissible_chart(bump,r,10) and admissible_chart(shift,r,10)
    assert not admissible_chart(bump,F(1,10),10)
    assert not admissible_chart((I,a,20*a),r,10)
    toy=((bump,shift),3,(5,)*27)
    raw=((),2,(10,))
    mix=[(F(1,3),raw),(F(2,3),toy)]
    cob=[(F(-1,2),D,[shift,bump]),(F(1,4),TX,[bump])]
    comparisons=0
    for _ in range(30):
        x,y = (rng.randint(-12,12)*a/5 for k in range(2))
        G=tuple(Box(z-a/16,z+a/16) for z in tau(x,y))
        g=tuple(Box(z) for z in tau(x,y))
        assert det(G).contains(1)
        # For these triangular bases and diagonal A with dyadic powers,
        # the identity is the only candidate lift near the centers at j=0.
        # At j>0 a diagonal entry >1 takes a whole integral row away.
        def at(M):
            return lambda A,t:bump_value(M,A,t,[I])
        for mode in MODES:
            outer=left_side(mode,mix,cob,at(G))
            inner=left_side(mode,mix,cob,at(g))
            assert inner.l==inner.h and outer.contains(inner.l)
            assert 0<=at(g)(UNIT,bump).l<=1
            comparisons+=1
    # Explicit strict lower-window test with equality, interior, uncertain
    # boundaries, and a separate short-vector witness.
    v=(1,0,0)
    for x,ok in ((F(1,4),False),(F(3,8),True),(F(1,2),False)):
        g=tuple(Box(t) for t in tau(x,x))
        assert vector_flags(g,v,1,F(1,2))==(ok,False)
        assert not vector_flags(g,v,x*x,F(1,2))[0]
    g=tuple(Box(t-F(1,8),t+F(1,8)) for t in tau(F(3,8),F(3,8)))
    assert not vector_flags(g,v,1,F(1,2))[0]
    g=tuple(Box(t) for t in (F(1,256),0,0,0,16,0,0,0,16))
    assert vector_flags(g,v,1,F(1,200))==(False,True)
    # Cofactor ranges for integer vectors and changes of basis.
    for _ in range(240):
        G=tau(F(rng.randrange(-20,20),7), F(rng.randrange(-20,20),11))
        gamma=mul(tau(rng.randrange(-5,5),rng.randrange(-5,5)),
                  (1,rng.randrange(-4,4),rng.randrange(-4,4),0,1,0,0,0,1))
        A=rng.choice([UNIT,D,TX,TB])
        S=mul(tuple(t*A[j//3] for j,t in enumerate(G)),gamma)
        assert norm(gamma)*min(A)<=18*pow(norm(G), 2)*norm(S)
        assert mul(adj(G),tuple(F(t,A[j//3]) for j,t in enumerate(S)))==gamma
    print("certificates: interval cost enclosures, cofactor bounds",comparisons,240)


def test_table_size():
    # Power sums for X^3 + X^2 - 2X - 1 and the trace determinant.
    assert [x*x*x + x*x - 2*x - 1 for x in (-2, -1, 0, 1, 2)] == [-1, 1, -1, -1, 7]
    s = [3, -1, 5]
    for i in (3, 4):
        s.append(-s[i-1] + 2*s[i-2] + s[i-3])
    assert det(tuple(s[i+j] for i in range(3) for j in range(3))) == 49
    b = 4
    k = 1024 << b
    assert F(1, 1 << b) < F(1, 7)
    assert all(100*k > a*k + 100 for _, a in MODES)
    assert (1 << k) > maxsize
    assert pow(1 << (b+30), 8) == 1 << 272
    print("schedule: discriminant 49, required table length at least 2^16384")


def test_schedule():
    for i in range(1,200):
        assert root8(pow(i, 8)-1)==i-1 and root8(pow(i, 8))==i
    # Exercise the actual finite loop on its initial segment.
    assert all(psi(N)==1 for N in (1,2,3,4,257,1<<8192))
    assert not passes(4,pow(2, 34)-1)
    # With artificial passing heights, check nested activation at the
    # first passing scale and every later test, even with skipped levels.
    heights={4:1<<40,5:1<<36,6:(1<<36)+357,7:1<<43,8:1<<42}
    def fixture(b,H):
        return b in heights and H>=heights[b]
    prev=0
    for n in sorted({pow(h, 8)+t for h in heights.values() for t in (-1,0,1)}):
        j=schedule_index(n,fixture)
        assert j==max([0]+[b for b,v in heights.items() if pow(v, 8)<=n])
        assert j>=prev
        prev=j
    for b in range(4,33):
        eta=F(1,1<<b)
        H=1<<(b+30)
        n=pow(H, 8)
        logn=8*(b+30)
        assert F(1000*(H+logn)+8*logn,n)<eta
        assert F(2000*pow(H, 2)+4*(b+5),n)<2*eta
        assert F(20*(3*H+b+33),n)+eta/512<eta
        assert F(36*logn,n)+24*F(1<<b,1<<(2*b+10))<eta
        assert (1<<(3*b))-(1<<b)+1 <= pow(1<<b, 3)<=pow(H, 3)
        for e in (eta,1/eta,F(rng.randrange(1<<b,1<<(3*b)),1<<(2*b))):
            assert e/(e+eta*eta)>=1-eta
            assert F(1,1<<(3*b+13))==F(1,1<<(b+3))/F(1<<(2*b+10))
    print("schedule: 29 cutoff margins, actual initial range and synthetic activation tests")


if __name__=="__main__":
    test_angular_endpoints()
    test_matrix_packing()
    test_rays()
    test_windows()
    test_spectrum()
    test_decoding()
    test_trees()
    test_certificates()
    test_table_size()
    test_schedule()
    test_cf()
    order_statistic_tests()
    print("PASS. Finite checks only. No nontrivial threshold search was run.")

