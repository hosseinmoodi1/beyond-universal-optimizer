"""Thirteen metaheuristics in the unit hypercube [0,1]^D.

Common interface:  fn(u) -> float,  rng: numpy Generator, D, max_fes, pop.
Every run records the best-so-far fitness after each evaluation batch on a
fixed evaluation grid of 200 checkpoints (exact curve length for every run).

Algorithms and published defaults used (no per-problem tuning):
  GWO   Mirjalili et al. 2014          a: 2 -> 0
  WOA   Mirjalili & Lewis 2016        a: 2 -> 0, b = 1
  HHO   Heidari et al. 2019            E0 ~ U(-1,1)
  MPA   Faramarzi et al. 2020          FADs = 0.2, P = 0.5
  SMA   Li et al. 2020                 z = 0.03
  DE    Storn & Price 1997            DE/rand/1/bin, F = 0.5, CR = 0.9
  L-SHADE Tanabe & Fukunaga 2014      H = 6, p = 0.11, archive 2.6N, N: 30 -> 4
  GBO   Ahmadianfar et al. 2020        pr = 0.5, rho = 1e-3
  AOA   Abualigah et al. 2021          alpha = 5, mu = 0.5, MOA 0.2 -> 0.9
  CMA-ES Hansen & Ostermeier 2001     sigma0 = 0.3 (in unit space), pop = 4+floor(3 ln D) capped by budget rules below
  PSO   Kennedy & Eberhart 1995       w = 0.7298, c1 = c2 = 1.49618
  GA    Holland 1975 / Goldberg 1989  tournament 3, SBX eta = 20 (pc = 0.9), poly-mutation eta = 20 (pm = 1/D)
  SA    Kirkpatrick et al. 1983       T0 = 1.0 -> 1e-4 geometric, single-solution sampler
Population is 30 for all population methods (L-SHADE reduces 30 -> 4; CMA-ES
uses lambda = 4 + floor(3 ln D); SA uses one solution).  The budget is fixed
in function evaluations, so population differences are part of the method.
"""
import numpy as np

GRID = 200


def _levy(rng, shape, beta=1.5):
    from math import gamma
    s = (gamma(1+beta)*np.sin(np.pi*beta/2)/(gamma((1+beta)/2)*beta*2**((beta-1)/2)))**(1/beta)
    return s*rng.standard_normal(shape)/np.abs(rng.standard_normal(shape))**(1/beta)


class Counter:
    def __init__(self, fn, max_fes):
        self.fn, self.max_fes, self.n = fn, max_fes, 0
        self.best, self.best_x, self.curve = np.inf, None, []
        self._next = int(round(max_fes/GRID))

    def __call__(self, x):
        x = np.asarray(x, float)
        x = np.nan_to_num(x, nan=0.5, posinf=1.0, neginf=0.0)  # NaN -> mid-range, +/-inf -> bounds
        x = np.clip(x, 0.0, 1.0)
        f = float(self.fn(x)); self.n += 1
        if f < self.best:
            self.best, self.best_x = f, x.copy()
        if self.n >= self._next:
            self.curve.append(self.best)
            self._next = int(round((len(self.curve)+1)*self.max_fes/GRID))
        return f

    def finish(self):
        while len(self.curve) < GRID:
            self.curve.append(self.best)
        return self.best, self.best_x, np.array(self.curve[:GRID])


def _init_pop(rng, n, d):
    return rng.random((n, d))


# ---------------------------------------------------------------- GWO
def gwo(fn, rng, D, max_fes, pop=30):
    ev = Counter(fn, max_fes); X = _init_pop(rng, pop, D)
    F = np.array([ev(x) for x in X]); it_max = max(1, (max_fes-pop)//pop)
    for t in range(1, it_max+1):
        if ev.n >= max_fes: break
        a = 2*(1-t/it_max); o = np.argsort(F); al, be, de = X[o[0]], X[o[1]], X[o[2]]
        for i in range(pop):
            if ev.n >= max_fes: break
            cand = np.zeros(D)
            for lead in (al, be, de):
                A = 2*a*rng.random()-a; C = 2*rng.random()
                cand += (lead - A*np.abs(C*lead-X[i]))/3
            f = ev(cand)
            if f <= F[i]: X[i], F[i] = cand, f
    return ev.finish()


def woa(fn, rng, D, max_fes, pop=30):
    ev = Counter(fn, max_fes); X = _init_pop(rng, pop, D)
    F = np.array([ev(x) for x in X]); it_max = max(1, (max_fes-pop)//pop)
    for t in range(1, it_max+1):
        if ev.n >= max_fes: break
        a = 2*(1-t/it_max); best = X[int(np.argmin(F))]
        for i in range(pop):
            if ev.n >= max_fes: break
            A = 2*a*rng.random()-a; C = 2*rng.random()
            if rng.random() < 0.5:
                xn = (X[rng.integers(pop)]-A*np.abs(C*X[rng.integers(pop)]-X[i])) if abs(A) >= 1 else best-A*np.abs(C*best-X[i])
            else:
                l = rng.uniform(-1, 1); xn = np.abs(best-X[i])*np.exp(l)*np.cos(2*np.pi*l)+best
            f = ev(xn)
            if f < F[i]: X[i], F[i] = xn, f
    return ev.finish()


def hho(fn, rng, D, max_fes, pop=30):
    ev = Counter(fn, max_fes); X = _init_pop(rng, pop, D)
    F = np.array([ev(x) for x in X]); it_max = max(1, (max_fes-pop)//pop)
    for t in range(1, it_max+1):
        if ev.n >= max_fes: break
        E = 2*(2*rng.random()-1)*(1-t/it_max); J = 2*(1-rng.random())
        bi = int(np.argmin(F)); rabbit = X[bi].copy()
        for i in range(pop):
            if ev.n >= max_fes: break
            old, fo = X[i].copy(), F[i]
            if abs(E) >= 1:
                idx = rng.integers(pop)
                r = rng.random(4)
                if rng.random() >= 0.5:
                    xn = X[idx]-r[0]*np.abs(X[idx]-2*r[1]*X[i])
                else:
                    xn = (rabbit-X.mean(0))-r[2]*rng.random(D)
            else:
                r = rng.random()
                if abs(E) >= 0.5 and r >= 0.5:
                    xn = rabbit-E*np.abs(J*rabbit-X[i])
                elif abs(E) < 0.5 and r >= 0.5:
                    xn = rabbit-E*np.abs(rabbit-X[i])
                elif abs(E) >= 0.5:
                    Y = rabbit-E*np.abs(J*rabbit-X[i]); fY = ev(Y)
                    if fY < fo: xn = Y
                    else:
                        Z = Y+0.01*_levy(rng, D)*rng.random(D); xn = Z if ev(Z) < fo else old
                else:
                    Y = rabbit-E*np.abs(J*rabbit-X.mean(0)); fY = ev(Y)
                    if fY < fo: xn = Y
                    else:
                        Z = Y+0.01*_levy(rng, D)*rng.random(D); xn = Z if ev(Z) < fo else old
            if np.array_equal(xn, old):
                continue
            f = ev(xn)
            if f < fo: X[i], F[i] = xn, f
            else: X[i] = old
    return ev.finish()


def mpa(fn, rng, D, max_fes, pop=30):
    ev = Counter(fn, max_fes); X = _init_pop(rng, pop, D)
    F = np.array([ev(x) for x in X]); it_max = max(1, (max_fes-pop)//pop)
    FADS, P = 0.2, 0.5
    for t in range(1, it_max+1):
        if ev.n >= max_fes: break
        CF = (1-t/it_max)**(2*t/it_max)
        bi = int(np.argmin(F)); top = X[bi].copy()
        Xold, Fold = X.copy(), F.copy(); Xn = X.copy()
        if t <= it_max/3:
            RB = rng.standard_normal((pop, D))
            Xn = X + P*rng.random((pop, D))*RB*(top-RB*X)
        elif t <= 2*it_max/3:
            h = pop//2
            RB = rng.standard_normal((h, D)); Xn[:h] = X[:h]+P*rng.random((h, D))*RB*(top-RB*X[:h])
            RL = _levy(rng, (pop-h, D)); Xn[h:] = top+P*CF*RL*(RL*top-X[h:])
        else:
            RL = _levy(rng, (pop, D)); Xn = top+P*CF*RL*(RL*top-X)
        if rng.random() < FADS:
            Xn = Xn + (rng.random((pop, D)) < FADS)*rng.random((pop, D))
        else:
            r = rng.random()
            for i in range(pop):
                k = rng.integers(pop)
                Xn[i] = Xn[i]+(FADS*(1-r)+r)*(X[k]-X[i])+(rng.random(D)*(rng.random(D) < 0.5))
        Xn = np.clip(Xn, 0, 1)
        for i in range(pop):
            if ev.n >= max_fes: break
            f = ev(Xn[i])
            if f < Fold[i]: F[i] = f
            else: X[i] = Xold[i]
    return ev.finish()


def sma(fn, rng, D, max_fes, pop=30):
    ev = Counter(fn, max_fes); X = _init_pop(rng, pop, D)
    F = np.array([ev(x) for x in X]); it_max = max(1, (max_fes-pop)//pop); z = 0.03
    for t in range(1, it_max+1):
        if ev.n >= max_fes: break
        o = np.argsort(F); bF, wF, xb = F[o[0]], F[o[-1]], X[o[0]].copy()
        rank = np.empty(pop, int); rank[o] = np.arange(1, pop+1)
        den = (bF-wF) or 1e-300
        with np.errstate(all="ignore"):
            lg = np.log((bF-F)/den+1)
        W = np.where(rank <= pop/2, 1+rng.random(pop)*lg, 1-rng.random(pop)*lg)
        a = np.arctanh(max(1-t/it_max, 1e-12)); b = 1-t/it_max
        vb = -a+2*a*rng.random((pop, D)); p = np.tanh(np.abs(F-bF))
        Xn = X.copy()
        for i in range(pop):
            if rng.random() < z:
                Xn[i] = rng.random(D)
            elif rng.random() < p[i]:
                ia, ib = rng.choice(pop, 2, replace=False)
                Xn[i] = xb+vb[i]*(W[i]*X[ia]-X[ib])
            else:
                Xn[i] = b*X[i]
        for i in range(pop):
            if ev.n >= max_fes: break
            f = ev(Xn[i])
            if f < F[i]: X[i], F[i] = Xn[i], f
    return ev.finish()


def de(fn, rng, D, max_fes, pop=30, Fm=0.5, CR=0.9):
    ev = Counter(fn, max_fes); X = _init_pop(rng, pop, D)
    F = np.array([ev(x) for x in X])
    while ev.n < max_fes:
        for i in range(pop):
            if ev.n >= max_fes: break
            idx = [j for j in rng.choice(pop, 3, replace=False) if j != i]
            while len(idx) < 3: idx.append(int(rng.integers(pop)))
            donor = X[idx[0]]+Fm*(X[idx[1]]-X[idx[2]])
            trial = X[i].copy(); mask = rng.random(D) < CR; mask[rng.integers(D)] = True
            trial[mask] = donor[mask]
            f = ev(trial)
            if f <= F[i]: X[i], F[i] = trial, f
    return ev.finish()


def lshade(fn, rng, D, max_fes, pop=30):
    ev = Counter(fn, max_fes); X = _init_pop(rng, pop, D)
    F = np.array([ev(x) for x in X]); cur = pop; H = 6; minN = 4; pp = 0.11; arc_max = int(round(2.6*pop))
    archive = np.empty((0, D)); mCR = 0.5*np.ones(H); mF = 0.5*np.ones(H); k = 0
    while ev.n < max_fes:
        progress = ev.n/max_fes
        newN = max(minN, int(round(pop-(pop-minN)*progress)))
        o = np.argsort(F); psize = max(1, int(round(pp*cur)))
        scr, sf, sdf = [], [], []
        for i in range(cur):
            if ev.n >= max_fes: break
            r = int(rng.integers(H))
            cr = float(np.clip(mCR[r]+0.1*rng.standard_normal(), 0, 1))
            fi = mF[r]+0.1*np.tan(np.pi*(rng.random()-0.5))
            while fi <= 0: fi = mF[r]+0.1*np.tan(np.pi*(rng.random()-0.5))
            fi = min(fi, 1.0)
            pbest = X[o[rng.integers(psize)]]
            r1 = int(rng.integers(cur))
            pool = np.vstack([X, archive]) if len(archive) else X
            r2 = pool[int(rng.integers(len(pool)))]
            mut = X[i]+fi*(pbest-X[i])+fi*(X[r1]-r2)
            trial = X[i].copy(); mask = rng.random(D) < cr; mask[rng.integers(D)] = True
            trial[mask] = mut[mask]
            f = ev(trial)
            if f < F[i]:
                scr.append(cr); sf.append(fi); sdf.append(F[i]-f)
                if len(archive) < arc_max:
                    archive = np.vstack([archive, X[i]])
                elif arc_max:
                    archive[int(rng.integers(len(archive)))] = X[i]
                X[i], F[i] = trial, f
        if scr:
            w = np.array(sdf); w = w/w.sum()
            mCR[k] = float(np.sum(w*np.array(scr)))
            mF[k] = float(np.sum(w*np.array(sf)**2)/max(np.sum(w*np.array(sf)), 1e-300))
            k = (k+1) % H
        if newN < cur:
            o = np.argsort(F)[:newN]; X, F, cur = X[o], F[o], newN
    return ev.finish()


def gbo(fn, rng, D, max_fes, pop=30):
    ev = Counter(fn, max_fes); X = _init_pop(rng, pop, D)
    F = np.array([ev(x) for x in X]); it_max = max(1, (max_fes-pop)//pop)
    rho, pr = 1e-3, 0.5
    for t in range(1, it_max+1):
        if ev.n >= max_fes: break
        beta = 0.2+1.0*(1-(t/it_max)**3)**2
        o = np.argsort(F); xb, xw, xm = X[o[0]], X[o[-1]], X.mean(0)
        alpha = beta*np.sin(3*np.pi/2+np.sin(3*np.pi/2*beta))
        for i in range(pop):
            if ev.n >= max_fes: break
            idx = rng.choice(pop, 4, replace=False)
            delta = 2*rng.random()*((X[idx].mean(0))-X[i])
            step = (xb-X[idx[0]]+delta)/2
            dX = beta*rng.random(D)*step
            rho1 = rng.uniform(-abs(alpha), abs(alpha)); rho2 = rng.uniform(-abs(alpha), abs(alpha))
            gsr = rng.standard_normal()*rho1*(2*dX*X[i])/((xw-xb)+(xw-xb)*1e-12+1e-300)  # avoid 0/0 -> NaN
            xn = X[i]-gsr+rng.random()*rho2*(xb-X[i])
            if rng.random() < 0.5:
                a2, b2 = rng.integers(pop, size=2); xn = xn+rho*(X[a2]-X[b2])
            if rng.random() < pr:
                u1 = rng.random(D); u2 = rng.random(D)
                us = u1*np.abs(np.tan(rng.random(D)*np.pi/2)) if rng.random() < 0.5 else u1*(2*rng.random(D)-1)
                kk, rr = rng.integers(pop, size=2)
                L1 = np.exp(-u2*np.abs(np.tan(rng.random(D)*np.pi/2))); L2 = 1-L1
                leo = X[kk]+us*(X[rr]-L1*xb-L2*xm)+us*(L1*xw-L2*X[rr])
                xn = xn+leo
            f = ev(xn)
            if f < F[i]: X[i], F[i] = xn, f
    return ev.finish()


def aoa(fn, rng, D, max_fes, pop=30):
    ev = Counter(fn, max_fes); X = _init_pop(rng, pop, D)
    F = np.array([ev(x) for x in X]); it_max = max(1, (max_fes-pop)//pop)
    for t in range(1, it_max+1):
        if ev.n >= max_fes: break
        MOA = 0.2+(0.9-0.2)*t/it_max; MOP = max(1-(t/it_max)**(1/5), 1e-10)
        bi = int(np.argmin(F)); xb = X[bi]
        span = np.ones(D)
        for i in range(pop):
            if ev.n >= max_fes: break
            r = rng.random(D)
            if rng.random() < MOA:
                xn = xb/MOP*(r*span) if rng.random() > 0.5 else xb-MOP*(r*span)
            else:
                xn = xb*MOP*(r*span) if rng.random() > 0.5 else xb+MOP*(r*span)
            f = ev(xn)
            if f < F[i]: X[i], F[i] = xn, f
    return ev.finish()


def cmaes(fn, rng, D, max_fes, pop=30):
    ev = Counter(fn, max_fes)
    lam = 4+int(np.floor(3*np.log(D))); mu = lam//2
    w = np.log(mu+0.5)-np.log(np.arange(1, mu+1)); w = w/w.sum()
    mueff = 1/np.sum(w**2)
    cc = (4+mueff/D)/(D+4+2*mueff/D); cs = (mueff+2)/(D+mueff+5)
    c1 = 2/((D+1.3)**2+mueff); cmu = min(1-c1, 2*(mueff-2+1/mueff)/((D+2)**2+mueff))
    damps = 1+2*max(0, np.sqrt((mueff-1)/(D+1))-1)+cs
    mean = rng.random(D); sigma = 0.3; C = np.eye(D); pc = np.zeros(D); ps = np.zeros(D)
    chiN = np.sqrt(D)*(1-1/(4*D)+1/(21*D*D))
    while ev.n < max_fes:
        C = (C+C.T)/2
        try:
            B, eigv = np.linalg.eigh(C); B = B*np.sqrt(np.maximum(eigv, 1e-20))
        except np.linalg.LinAlgError:
            C = np.eye(D); B = np.eye(D)
        arx, arf = [], []
        for _ in range(lam):
            if ev.n >= max_fes: break
            z = rng.standard_normal(D); x = mean+sigma*(B@z)
            arx.append(np.clip(x, 0, 1)); arf.append(ev(np.clip(x, 0, 1)))
        if len(arx) < 2: break
        arx, arf = np.array(arx), np.array(arf); o = np.argsort(arf)
        m = min(mu, len(arx)); ww = w[:m]/w[:m].sum()
        old = mean.copy(); mean = ww@arx[o[:m]]
        ps = (1-cs)*ps+np.sqrt(cs*(2-cs)*mueff)*((mean-old)/sigma @ np.linalg.pinv(B).T if False else (np.linalg.solve(B+1e-12*np.eye(D), (mean-old)/sigma)))
        hs = np.linalg.norm(ps)/np.sqrt(max(1-(1-cs)**(2*(ev.n/max(lam, 1))), 1e-12))/chiN < 1.4+2/(D+1)
        pc = (1-cc)*pc+(np.sqrt(cc*(2-cc)*mueff)*(mean-old)/sigma if hs else 0)
        rankmu = sum(ww[k]*np.outer((arx[o[k]]-old)/sigma, (arx[o[k]]-old)/sigma) for k in range(m))
        C = (1-c1-cmu)*C+c1*np.outer(pc, pc)+cmu*rankmu+(1-hs)*cc*(2-cc)*C
        sigma = float(np.clip(sigma*np.exp((cs/damps)*(np.linalg.norm(ps)/chiN-1)), 1e-12, 2.0))
    return ev.finish()


def pso(fn, rng, D, max_fes, pop=30):
    ev = Counter(fn, max_fes); X = _init_pop(rng, pop, D)
    V = rng.uniform(-0.1, 0.1, (pop, D)); F = np.array([ev(x) for x in X])
    P, PF = X.copy(), F.copy(); w_, c1, c2 = 0.7298, 1.49618, 1.49618
    while ev.n < max_fes:
        g = P[int(np.argmin(PF))]
        for i in range(pop):
            if ev.n >= max_fes: break
            V[i] = np.clip(w_*V[i]+c1*rng.random(D)*(P[i]-X[i])+c2*rng.random(D)*(g-X[i]), -1, 1)
            xn = X[i]+V[i]; f = ev(xn)
            X[i] = xn
            if f < PF[i]: P[i], PF[i] = xn.copy(), f
            if f < F[i]: F[i] = f
    return ev.finish()


def _sbx(rng, a, b, eta=20.0):
    u = rng.random(a.shape); beta = np.where(u <= 0.5, (2*u)**(1/(eta+1)), (1/(2*(1-u)))**(1/(eta+1)))
    return np.clip(0.5*((1+beta)*a+(1-beta)*b), 0, 1), np.clip(0.5*((1-beta)*a+(1+beta)*b), 0, 1)


def _poly_mut(rng, x, eta=20.0):
    y = x.copy(); pm = 1/len(x)
    for j in range(len(x)):
        if rng.random() < pm:
            d = rng.random()
            y[j] = y[j]+(2*d)**(1/(eta+1))-1 if d < 0.5 else 1-(2*(1-d))**(1/(eta+1))
            y[j] = np.clip(y[j], 0, 1)
    return y


def ga(fn, rng, D, max_fes, pop=30):
    ev = Counter(fn, max_fes); X = _init_pop(rng, pop, D)
    F = np.array([ev(x) for x in X])
    while ev.n < max_fes:
        Xn = X.copy(); o = np.argsort(F); Xn[:2] = X[o[:2]]  # elitism: keep best 2
        for i in range(2, pop):
            if ev.n >= max_fes: break
            def tourney():
                cand = rng.choice(pop, 3, replace=False); return X[cand[int(np.argmin(F[cand]))]]
            pa, pb = tourney(), tourney()
            if rng.random() < 0.9:
                c1, c2 = _sbx(rng, pa, pb)
            else:
                c1, c2 = pa, pb
            child = _poly_mut(rng, c1 if rng.random() < 0.5 else c2)
            Xn[i] = child
        Fn = F.copy()
        for i in range(2, pop):
            if ev.n >= max_fes: break
            Fn[i] = ev(Xn[i])
        X, F = Xn, Fn
    return ev.finish()


def sa(fn, rng, D, max_fes, pop=None):
    ev = Counter(fn, max_fes); x = rng.random(D); f = ev(x)
    T0, T1 = 1.0, 1e-4
    while ev.n < max_fes:
        T = T0*(T1/T0)**(ev.n/max_fes)
        xn = np.clip(x+rng.standard_normal(D)*0.1*np.sqrt(max(T, 1e-12)), 0, 1)
        fn_ = ev(xn)
        if fn_ <= f or rng.random() < np.exp(-(fn_-f)/max(T, 1e-300)):
            x, f = xn, fn_
    return ev.finish()


ALGORITHMS = [
    ("GWO", "Metaphor-based", gwo, "a: 2$\\rightarrow$0; pop = 30"),
    ("WOA", "Metaphor-based", woa, "$a$: 2$\\rightarrow$0, $b=1$; pop = 30"),
    ("HHO", "Metaphor-based", hho, "$E_0\\in[-1,1]$; pop = 30"),
    ("MPA", "Metaphor-based", mpa, "FADs $=0.2$, $P=0.5$; pop = 30"),
    ("SMA", "Metaphor-based", sma, "$z=0.03$; pop = 30"),
    ("DE", "Math-based", de, "DE/rand/1/bin, $F=0.5$, $CR=0.9$; pop = 30"),
    ("L-SHADE", "Math-based", lshade, "$H=6$, $p=0.11$, archive $=2.6N$, $N:30\\rightarrow4$"),
    ("GBO", "Math-based", gbo, "$pr=0.5$, $\\rho=10^{-3}$; pop = 30"),
    ("AOA", "Math-based", aoa, "$\\alpha=5$, $\\mu=0.5$, MOA $0.2\\rightarrow0.9$; pop = 30"),
    ("CMA-ES", "Math-based", cmaes, "$\\sigma_0=0.3$ (unit space); $\\lambda=4+\\lfloor3\\ln D\\rfloor$"),
    ("PSO", "Classic", pso, "$w=0.7298$, $c_1=c_2=1.49618$; pop = 30"),
    ("GA", "Classic", ga, "tournament 3, SBX $\\eta=20$ ($p_c=0.9$), poly. mut. $\\eta=20$ ($p_m=1/D$); pop = 30"),
    ("SA", "Classic", sa, "$T_0=1\\rightarrow10^{-4}$ geometric; single solution"),
]
