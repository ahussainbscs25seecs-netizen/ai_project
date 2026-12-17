import numpy as np

EPS = 1e-12


# A Hidden Markov Model with a fixed number of hidden states and discrete observation symbols.
class DiscreteHMM:
    def __init__(self, n_states=3, n_symbols=9, seed=0):
        self.N = n_states
        self.M = n_symbols
        rng = np.random.default_rng(seed)
        self.pi = rng.dirichlet(np.ones(self.N))
        self.A = rng.dirichlet(np.ones(self.N), size=self.N)
        self.B = rng.dirichlet(np.ones(self.M), size=self.N)

    # Runs the scaled forward pass over the observations.
    def _forward(self, obs):
        T = len(obs)
        alpha = np.zeros((T, self.N))
        c = np.zeros(T)
        a = self.pi * self.B[:, obs[0]]
        c[0] = a.sum() + EPS
        alpha[0] = a / c[0]
        for t in range(1, T):
            # Predicts the next state, then weights it by how likely the observation is.
            a = (alpha[t - 1] @ self.A) * self.B[:, obs[t]]
            c[t] = a.sum() + EPS
            alpha[t] = a / c[t]
        loglik = np.log(c).sum()
        return alpha, c, loglik

    # Returns P(state | observations up to today), which is safe for live decisions.
    def filter(self, obs):
        alpha, _, _ = self._forward(np.asarray(obs))
        return alpha

    def loglik(self, obs):
        return self._forward(np.asarray(obs))[2]

    # Runs the scaled backward pass using the forward pass's scale factors.
    def _backward(self, obs, c):
        T = len(obs)
        beta = np.zeros((T, self.N))
        beta[-1] = 1.0
        for t in range(T - 2, -1, -1):
            beta[t] = (self.A @ (self.B[:, obs[t + 1]] * beta[t + 1])) / c[t + 1]
        return beta

    # Returns P(state | all observations); it uses the future, so it is for analysis only.
    def smooth(self, obs):
        obs = np.asarray(obs)
        alpha, c, _ = self._forward(obs)
        beta = self._backward(obs, c)
        gamma = alpha * beta
        return gamma / (gamma.sum(axis=1, keepdims=True) + EPS)

    # Runs one Baum-Welch update and returns the log-likelihood from before it.
    def _em_step(self, seqs):
        # Collects the expected counts needed for the Baum-Welch update.
        pi_new = np.zeros(self.N)
        A_num = np.zeros((self.N, self.N))
        A_den = np.zeros(self.N)
        B_num = np.zeros((self.N, self.M))
        B_den = np.zeros(self.N)
        total_ll = 0.0
        for obs in seqs:
            alpha, c, ll = self._forward(obs)
            beta = self._backward(obs, c)
            total_ll += ll
            gamma = alpha * beta
            gamma /= gamma.sum(axis=1, keepdims=True) + EPS
            pi_new += gamma[0]
            for t in range(len(obs) - 1):
                xi = alpha[t][:, None] * self.A * (self.B[:, obs[t + 1]] * beta[t + 1])[None, :]
                xi /= xi.sum() + EPS
                A_num += xi
            A_den += gamma[:-1].sum(axis=0)
            for k in range(self.M):
                B_num[:, k] += gamma[obs == k].sum(axis=0)
            B_den += gamma.sum(axis=0)
        self.pi = (pi_new + 1e-6) / (pi_new + 1e-6).sum()
        self.A = (A_num + 1e-6) / ((A_num + 1e-6).sum(axis=1, keepdims=True))
        self.B = (B_num + 1e-6) / ((B_num + 1e-6).sum(axis=1, keepdims=True))
        return total_ll

    # Trains the model with Baum-Welch and returns the best log-likelihood.
    def fit(self, sequences, n_iter=100, tol=1e-4, n_restarts=5, seed=0):
        if isinstance(sequences, np.ndarray) and sequences.ndim == 1:
            sequences = [sequences]
        seqs = [np.asarray(s) for s in sequences]
        best = None
        # Trains from several random starts and keeps the best one.
        for r in range(n_restarts):
            trial = DiscreteHMM(self.N, self.M, seed=seed + r)
            prev = -np.inf
            history = []
            for _ in range(n_iter):
                ll = trial._em_step(seqs)
                history.append(ll)
                if abs(ll - prev) < tol:
                    break
                prev = ll
            final = sum(trial.loglik(s) for s in seqs)
            if best is None or final > best[0]:
                best = (final, trial, history)
        self.pi, self.A, self.B = best[1].pi, best[1].A, best[1].B
        self.history = best[2]
        return best[0]

    # Finds the most likely state path (it looks ahead, so not for live use).
    def viterbi(self, obs):
        obs = np.asarray(obs)
        T = len(obs)
        # Works in log probabilities to avoid numerical underflow.
        logA, logB = np.log(self.A + EPS), np.log(self.B + EPS)
        delta = np.zeros((T, self.N))
        psi = np.zeros((T, self.N), dtype=int)
        delta[0] = np.log(self.pi + EPS) + logB[:, obs[0]]
        for t in range(1, T):
            scores = delta[t - 1][:, None] + logA
            psi[t] = scores.argmax(axis=0)
            delta[t] = scores.max(axis=0) + logB[:, obs[t]]
        path = np.zeros(T, dtype=int)
        path[-1] = delta[-1].argmax()
        for t in range(T - 2, -1, -1):
            path[t] = psi[t + 1][path[t + 1]]
        return path

    # Reorders the states so that new state k is old state order[k].
    def reorder(self, order):
        order = np.asarray(order)
        self.pi = self.pi[order]
        self.A = self.A[np.ix_(order, order)]
        self.B = self.B[order]

    def label_by_values(self, obs, values, names=("bear", "sideways", "bull")):
        gamma = self.smooth(obs)
        means = (gamma * np.asarray(values)[:, None]).sum(axis=0) / (gamma.sum(axis=0) + EPS)
        # Orders the states from lowest to highest average value (bear to bull).
        self.reorder(np.argsort(means))
        return list(names)[: self.N]

    def to_dict(self):
        return {"pi": self.pi.tolist(), "A": self.A.tolist(), "B": self.B.tolist()}

    @classmethod
    def from_dict(cls, d):
        pi = np.array(d["pi"])
        m = cls(n_states=len(pi), n_symbols=np.array(d["B"]).shape[1])
        m.pi, m.A, m.B = pi, np.array(d["A"]), np.array(d["B"])
        return m