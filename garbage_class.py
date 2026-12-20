import numpy as np

rng = np.random.default_rng(1)

def clean(n):
    """Zwei echte Klassen: Punktwolken links und rechts."""
    y = rng.integers(0, 2, n)
    x = rng.normal(0, 0.6, (n, 2)) + np.where(y[:, None] == 0, [-2, 0], [2, 0])
    return x, y

def junk(n):
    """Aussortiertes: irgendwo im Raum, aber nicht bei den Klassen."""
    x = rng.uniform(-8, 8, (n * 3, 2))
    far = np.minimum(np.hypot(x[:, 0] + 2, x[:, 1]), np.hypot(x[:, 0] - 2, x[:, 1])) > 2.5
    return x[far][:n]

def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)

def train(x, y, classes, steps=3000, lr=0.3, hidden=32):
    w1 = rng.normal(0, 1, (2, hidden)); b1 = rng.normal(0, 1, hidden)
    w2 = np.zeros((hidden, classes));   b2 = np.zeros(classes)
    target = np.eye(classes)[y]
    for _ in range(steps):
        h = np.tanh(x @ w1 + b1)
        d = (softmax(h @ w2 + b2) - target) / len(x)
        dh = (d @ w2.T) * (1 - h ** 2)
        w2 -= lr * h.T @ d;  b2 -= lr * d.sum(axis=0)
        w1 -= lr * x.T @ dh; b1 -= lr * dh.sum(axis=0)
    return lambda q: softmax(np.tanh(q @ w1 + b1) @ w2 + b2)

x, y = clean(1000)
x_junk = junk(500)
x_test, y_test = clean(2000)
junk_test = junk(2000)          # neuer Müll, nicht im Training gesehen

only_clean = train(x, y, classes=2)
with_junk = train(np.vstack([x, x_junk]), np.append(y, np.full(500, 2)), classes=3)

for name, model in (("nur saubere Daten", only_clean), ("mit Müllklasse", with_junk)):
    accuracy = np.mean(model(x_test).argmax(axis=1) == y_test)
    fooled = np.mean(model(junk_test)[:, :2].max(axis=1) > 0.9)
    print(f"{name:<18} Genauigkeit {accuracy:6.1%} | Müll sicher als echt erkannt {fooled:6.1%}")
