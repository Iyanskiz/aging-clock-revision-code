"""Numpy-only stand-ins for the scikit-learn pieces used by run_revision_analysis.py.
Same algorithms and defaults as scikit-learn 1.x: ElasticNetCV (n_alphas=100, eps=1e-3,
cyclic coordinate descent, tol=1e-4, KFold without shuffle for the inner CV), LinearRegression,
KFold(shuffle=True, random_state), cross_val_predict and train_test_split."""
import numpy as np


def _cd(X, y, alpha, l1, w, max_iter=50000, tol=1e-4):
    # X, y centred. Minimises 1/(2n)||y-Xw||^2 + alpha*l1*|w|_1 + 0.5*alpha*(1-l1)*||w||^2
    n, p = X.shape
    l1r, l2r = alpha * l1 * n, alpha * (1 - l1) * n
    nrm = (X ** 2).sum(0)
    R = y - X @ w
    tol_s = tol * (y @ y)
    for _ in range(max_iter):
        wmax = dmax = 0.0
        for j in range(p):
            if nrm[j] == 0:
                continue
            wj = w[j]
            if wj != 0:
                R += X[:, j] * wj
            t = X[:, j] @ R
            w[j] = np.sign(t) * max(abs(t) - l1r, 0) / (nrm[j] + l2r)
            if w[j] != 0:
                R -= X[:, j] * w[j]
            dmax = max(dmax, abs(w[j] - wj)); wmax = max(wmax, abs(w[j]))
        if wmax == 0 or dmax / wmax < tol or _ == max_iter - 1:
            # duality gap check as in sklearn
            XtA = X.T @ R - l2r * w
            Rn = R @ R; wn = w @ w
            dn = np.max(np.abs(XtA)) if p else 0.0
            if dn > l1r:
                c = l1r / dn; gap = 0.5 * (Rn * (1 + c * c))
            else:
                c = 1.0; gap = Rn
            gap += l1r * np.abs(w).sum() - c * (R @ y) + 0.5 * l2r * (1 + c * c) * wn
            if gap < tol_s:
                break
    return w


class LinearRegression:
    def fit(self, X, y):
        X = np.asarray(X, float); y = np.asarray(y, float)
        xm, ym = X.mean(0), y.mean()
        self.coef_ = np.linalg.lstsq(X - xm, y - ym, rcond=None)[0]
        self.intercept_ = ym - xm @ self.coef_
        return self

    def predict(self, X):
        return np.asarray(X, float) @ self.coef_ + self.intercept_


class ElasticNetCV:
    def __init__(self, l1_ratio=0.5, cv=5, random_state=None, max_iter=50000, n_alphas=100, eps=1e-3, tol=1e-4):
        self.l1_ratio, self.cv, self.max_iter = l1_ratio, cv, max_iter
        self.n_alphas, self.eps, self.tol = n_alphas, eps, tol

    def _grid(self, X, y, l1):
        Xc = X - X.mean(0); yc = y - y.mean()
        amax = np.max(np.abs(Xc.T @ yc)) / (len(y) * l1)
        return np.geomspace(amax, amax * self.eps, self.n_alphas)

    def _path(self, X, y, l1, alphas):
        xm, ym = X.mean(0), y.mean()
        Xc, yc = X - xm, y - ym
        w = np.zeros(X.shape[1]); out = []
        for a in alphas:
            w = _cd(Xc, yc, a, l1, w.copy(), self.max_iter, self.tol)
            out.append((w.copy(), ym - xm @ w))
        return out

    def fit(self, X, y):
        X = np.asarray(X, float); y = np.asarray(y, float)
        l1s = np.atleast_1d(self.l1_ratio)
        folds = list(KFold(self.cv).split(X))   # sklearn: integer cv -> KFold without shuffle
        best = (np.inf, None, None)
        for l1 in l1s:
            alphas = self._grid(X, y, l1)
            mse = np.zeros(len(alphas))
            for tr, te in folds:
                for i, (w, b) in enumerate(self._path(X[tr], y[tr], l1, alphas)):
                    mse[i] += np.mean((y[te] - X[te] @ w - b) ** 2)
            mse /= len(folds)
            i = int(np.argmin(mse))
            if mse[i] < best[0]:
                best = (mse[i], float(l1), float(alphas[i]))
        _, self.l1_ratio_, self.alpha_ = best
        xm, ym = X.mean(0), y.mean()
        self.coef_ = _cd(X - xm, y - ym, self.alpha_, self.l1_ratio_, np.zeros(X.shape[1]), self.max_iter, self.tol)
        self.intercept_ = ym - xm @ self.coef_
        return self

    def predict(self, X):
        return np.asarray(X, float) @ self.coef_ + self.intercept_


class KFold:
    def __init__(self, n_splits=5, shuffle=False, random_state=None):
        self.n_splits, self.shuffle, self.random_state = n_splits, shuffle, random_state

    def split(self, X):
        n = len(X); idx = np.arange(n)
        if self.shuffle:
            np.random.RandomState(self.random_state).shuffle(idx)
        sizes = np.full(self.n_splits, n // self.n_splits); sizes[: n % self.n_splits] += 1
        cur = 0
        for s in sizes:
            te = idx[cur:cur + s]; mask = np.ones(n, bool); mask[te] = False
            yield np.arange(n)[mask], te
            cur += s


def cross_val_predict(est, X, y, cv):
    X = np.asarray(X, float); y = np.asarray(y, float)
    p = np.empty(len(y))
    for tr, te in cv.split(X):
        import copy
        p[te] = copy.deepcopy(est).fit(X[tr], y[tr]).predict(X[te])
    return p


def train_test_split(idx, test_size=0.3, random_state=None):
    n = len(idx); n_test = int(np.ceil(test_size * n))
    perm = np.random.RandomState(random_state).permutation(n)
    return idx[perm[n_test:]], idx[perm[:n_test]]
