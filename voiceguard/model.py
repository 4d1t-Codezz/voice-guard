"""The classifier: logistic regression.

Logistic regression gives every input number a weight, adds them up, and squashes the sum
into a probability between 0 and 1. It is the simplest learned classifier there is.
We use it on purpose: with good input features it generalises better than a big network
that can memorise quirks of the training data, and it is easy to explain.

The "confidence" shown to users is that probability after calibration on the tuning set
(Platt scaling: one more tiny logistic regression that maps raw scores to probabilities
that were right about as often as they claimed, on the tuning set).
"""
import numpy as np
import torch


class LogReg:
    def __init__(self, l2=1e-3, device=None):
        self.l2 = l2
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    def fit(self, X, y, sample_weight=None):
        X = np.asarray(X, np.float32)
        self.mu = X.mean(0)
        self.sd = X.std(0) + 1e-6
        Xt = torch.tensor((X - self.mu) / self.sd, device=self.device)
        yt = torch.tensor(np.asarray(y, np.float32), device=self.device)
        # balance classes so real and fake count equally even if one is more common
        pos = yt.mean()
        w = torch.where(yt > 0.5, 0.5 / pos, 0.5 / (1 - pos))
        if sample_weight is not None:
            w = w * torch.tensor(sample_weight, device=self.device, dtype=torch.float32)
        w = w / w.mean()
        self.w = torch.zeros(X.shape[1], device=self.device, requires_grad=True)
        self.b = torch.zeros(1, device=self.device, requires_grad=True)
        opt = torch.optim.LBFGS([self.w, self.b], lr=1, max_iter=200, history_size=20,
                                line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            z = Xt @ self.w + self.b
            loss = (w * torch.nn.functional.binary_cross_entropy_with_logits(z, yt, reduction="none")).mean()
            loss = loss + self.l2 * (self.w ** 2).sum()
            loss.backward()
            return loss

        opt.step(closure)
        self.coef = self.w.detach().cpu().numpy()
        self.intercept = float(self.b.detach().cpu().numpy()[0])
        del self.w, self.b
        return self

    def score(self, X):
        X = (np.asarray(X, np.float32) - self.mu) / self.sd
        return X @ self.coef + self.intercept

    def state(self):
        return dict(mu=self.mu, sd=self.sd, coef=self.coef, intercept=self.intercept, l2=self.l2)

    @classmethod
    def from_state(cls, s):
        m = cls(float(s["l2"]), device="cpu")
        m.mu, m.sd, m.coef, m.intercept = s["mu"], s["sd"], s["coef"], float(s["intercept"])
        return m


class Platt:
    """score -> calibrated probability of "AI-made", fitted with real and fake weighted equally."""

    def fit(self, scores, y):
        lr = LogReg(l2=0.0, device="cpu").fit(np.asarray(scores)[:, None], y)
        # undo the standardisation so p = sigmoid(a * score + b)
        self.a = float(lr.coef[0] / lr.sd[0])
        self.b = float(lr.intercept - lr.coef[0] * lr.mu[0] / lr.sd[0])
        return self

    def prob(self, scores):
        z = np.clip(self.a * np.asarray(scores) + self.b, -50, 50)
        return 1 / (1 + np.exp(-z))
