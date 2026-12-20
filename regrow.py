import numpy as np

rng = np.random.default_rng(3)
n, d, keep = 2000, 200, 20
shared = rng.normal(size=(n, 10))                     # Merkmale hängen zusammen
x = rng.normal(size=(n, d)) + 1.5 * shared[:, np.arange(d) % 10]
truth = np.zeros(d)
truth[rng.choice(d, keep, replace=False)] = rng.choice([-1, 1], keep) * rng.uniform(0.5, 2, keep)
y = x @ truth + rng.normal(0, 0.1, n)
x_train, y_train, x_test, y_test = x[:1500], y[:1500], x[1500:], y[1500:]

def train(regrow, steps=4000, lr=0.01):
    w, mask = np.zeros(d), np.ones(d, bool)
    for step in range(steps):
        grad = x_train.T @ (x_train @ w - y_train) / len(x_train)
        if step == 20:                                # früh beschneiden: 10 % bleiben
            mask[:] = False
            mask[np.argsort(-abs(w))[:keep]] = True
        elif regrow and 20 < step < 3000 and step % 100 == 0:
            active = np.flatnonzero(mask)
            drop = active[np.argsort(abs(w[active]))[:3]]
            cut = np.flatnonzero(~mask)
            grow = cut[np.argsort(-abs(grad[cut]))[:3]]
            mask[drop], mask[grow] = False, True      # drei raus, drei zurück
        w = (w - lr * grad) * mask
    found = np.sum(mask & (truth != 0))
    return np.mean((x_test @ w - y_test) ** 2), found

for name, regrow in (("endgültig abgeschnitten", False), ("mit Rückkehrrecht", True)):
    error, found = train(regrow)
    print(f"{name:<24} Testfehler {error:7.3f} | richtige Gewichte {found:2d} von {keep}")
