from pathlib import Path
import shutil
root=Path('argo/selectors')
p=root/'neural_selector.py'
q=root/'modality_aware_selectors.py'
a=p.read_text()
b=q.read_text()
backup=Path('backup_before_corr_6432')
backup.mkdir()
for f in (p,q): shutil.copy2(f,backup/f.name)
def sub(x,y):
    global a
    assert a.count(x)==1,x
    a=a.replace(x,y)
def section(x,y,z):
    i=a.index(x)
    sub(a[i:a.index(y,i)],z)
section('class _CorrectionMLP:', '    def update(self,x,target', '''def _correction_inputs(features, evidence, observed):
    """Four diagnostics, class probabilities and observed-label indicators."""
    prob = np.asarray(evidence, dtype=float)
    n, classes = prob.shape
    labels = np.asarray(observed, dtype=int).reshape(n)
    if np.any((labels < 0) | (labels >= classes)):
        raise ValueError("Observed label outside model class range")
    one_hot = np.zeros_like(prob)
    one_hot[np.arange(n), labels] = 1.
    diagnostics = np.asarray(features, dtype=float).reshape(n, 4)
    x = np.concatenate((diagnostics, prob, one_hot), axis=1)
    return np.clip(np.nan_to_num(x, nan=0.), 0., 1.)


class _CorrectionMLP:
    """Independent 64/32 ReLU network for class logits or repair values."""
    def __init__(self, in_dim, out_dim, seed=61, categorical=False):
        self.in_dim, self.out_dim = int(in_dim), int(out_dim)
        self.categorical = categorical
        rng = np.random.default_rng(seed)
        self.w1 = rng.normal(0, np.sqrt(2 / in_dim), (in_dim, 64))
        self.b1 = np.zeros(64)
        self.w2 = rng.normal(0, np.sqrt(2 / 64), (64, 32))
        self.b2 = np.zeros(32)
        self.w3 = rng.normal(0, np.sqrt(2 / 32), (32, out_dim))
        self.b3 = np.zeros(out_dim)

    def _layers(self, x):
        h1 = np.maximum(x @ self.w1 + self.b1, 0)
        h2 = np.maximum(h1 @ self.w2 + self.b2, 0)
        return h1, h2, h2 @ self.w3 + self.b3

    def forward(self, x):
        _, h2, z = self._layers(np.asarray(x, dtype=float))
        return h2, z

    def fit(self, x, y, epochs=20, lr=.01, weights=None):
        x, y = np.asarray(x, dtype=float), np.asarray(y)
        n = len(x)
        if not n:
            return 0.
        w = np.ones(n) if weights is None else np.asarray(weights, dtype=float).reshape(n)
        w = w / (w.mean() + 1e-12)
        for _ in range(max(1, int(epochs))):
            h1, h2, z = self._layers(x)
            if self.categorical:
                dz = np.exp(z - z.max(axis=1, keepdims=True))
                dz /= dz.sum(axis=1, keepdims=True)
                dz[np.arange(n), y.astype(int).reshape(n)] -= 1
            else:
                dz = (z - y.reshape(n, self.out_dim)) / self.out_dim
            dz *= w[:, None] / n
            dh2 = (dz @ self.w3.T) * (h2 > 0)
            dh1 = (dh2 @ self.w2.T) * (h1 > 0)
            self.w3 -= lr * (h2.T @ dz)
            self.b3 -= lr * dz.sum(axis=0)
            self.w2 -= lr * (h1.T @ dh2)
            self.b2 -= lr * dh2.sum(axis=0)
            self.w1 -= lr * (x.T @ dh1)
            self.b1 -= lr * dh1.sum(axis=0)
        return float(np.mean(dz * dz))

''')
section('        The correction head is a per-observed','        if self._correction_bias is None:', '''        Fuse learned class logits with log evidence. Use the transition
        prior when the trained network is unavailable or incompatible.
        """
''')
section('        if self._relabel_head is not None and features is not None:', '        logits = blend', '''        if (self._relabel_head is not None and features is not None
                and self._relabel_head.out_dim == n_cls):
            _, prior = self._relabel_head.forward(features)
''')
sub('            counts = np.ones((n_classes', '''            pair_probs = (shared["proba"] if shared and shared.get("proba") is not None
                          else model.predict_proba(X_flat))
            pair_proba = np.asarray(pair_probs, dtype=float)
            n_classes = pair_proba.shape[1]
            counts = np.ones((n_classes''')
sub('                pair_proba = np.asarray(shared["proba"], dtype=float)\n','')
sub('                pair_proba = np.asarray(model.predict_proba(X_flat), dtype=float)\n','')
sub('            self._relabel_head = _CorrectionMLP(4, n_classes', '''            correction_x = _correction_inputs(relabel_x, pair_proba, y_synth_arr)
            self._relabel_head = _CorrectionMLP(correction_x.shape[1], n_classes''')
sub('self._relabel_head.fit(relabel_x,','self._relabel_head.fit(correction_x,')
sub('        evidence = combined[idx]', '''        evidence = combined[idx]
        correction_x = _correction_inputs(features[idx], evidence, observed)''')
sub('observed, evidence, features[idx])','observed, evidence, correction_x)')
sub('            "features": np.clip(np.nan_to_num(features[idx],nan=0.0,posinf=1.0,neginf=0.0),0.0,1.0),','            "features": correction_x,')
sub('if self._relabel_head is not None and "features" in corr:', '''if (self._relabel_head is not None and "features" in corr
                    and corr["features"].shape[1] == self._relabel_head.in_dim):''')
for name in ('relabel','repair'):
    h='self._'+name+'_head'
    k='                "output_dim": '+h+'.out_dim,'
    sub(k,k+'\n                "hidden_dims": [64, 32],\n                "w3": '+h+'.w3.tolist(), "b3": '+h+'.b3.tolist(),')
for obs,prob in [('observed','trusted'),('observed_y','proba')]:
    key='        evidence = '+prob+'[idx]\n        corr_logits'
    assert b.count(key)==1
    b=b.replace(key,'''        evidence = '''+prob+'''[idx]
        from .neural_selector import _correction_inputs
        confidence = evidence.max(axis=1)
        loss = self._loss_score(-np.log(np.clip('''+prob+'''[np.arange(len(y)), y], 1e-8, 1.0)))
        diagnostics = np.column_stack((np.where(evidence.argmax(1) != '''+obs+''', confidence, 0.),
                                       loss[idx], confidence, np.zeros(len(idx))))
        correction_x = _correction_inputs(diagnostics, evidence, '''+obs+''')
        corr_logits''')
    b=b.replace('_relabel_correction_logits('+obs+', evidence)', '_relabel_correction_logits('+obs+', evidence, correction_x)')
    b=b.replace('"observed": '+obs+'.copy(), "chosen": new_labels.copy(),','"features": correction_x,\n            "observed": '+obs+'.copy(), "chosen": new_labels.copy(),')
for f,s in [(p,a),(q,b)]: compile(s,str(f),'exec')
for f,s in [(p,a),(q,b)]: f.write_text(s)
