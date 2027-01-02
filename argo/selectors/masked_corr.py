"""Mixed continuous and categorical masked reconstruction."""
import numpy as np


def softmax(z):
    p = np.exp(z - z.max(axis=1, keepdims=True))
    return p / p.sum(axis=1, keepdims=True)


class MaskedRepair:
    def __init__(self, clean, categorical, network, language=()):
        self.center = np.nan_to_num(np.nanmean(clean, axis=0))
        scale = np.nanstd(clean, axis=0)
        self.scale = np.where(scale > 1e-7, scale, 1.)
        self.low = np.nan_to_num(np.nanmin(clean, axis=0))
        self.high = np.nan_to_num(np.nanmax(clean, axis=0))
        self.language = np.asarray(language, int)
        # Optional schema rule: a source category may only stay unchanged or
        # move to its known canonical category.  The network still decides.
        self.language_mapping = {}
        excluded = set(language)
        self.levels = {int(j): np.unique(clean[np.isfinite(clean[:, j]), j])
                       for j in categorical if j not in excluded}
        self.numeric = np.array([j for j in range(clean.shape[1]) if j not in self.levels and j not in excluded], int)
        offset = len(self.numeric)
        self.groups = {}
        for j, levels in self.levels.items():
            self.groups[j] = slice(offset, offset + len(levels))
            offset += len(levels)
        self.lang_slice = slice(offset, offset+len(language))
        offset += len(language)
        # Preserve the suspicious value as well as a view with that value
        # hidden.  The former carries code-to-name clues; the latter supplies
        # context when the original value cannot be trusted.
        self.net = network(4 * clean.shape[1], offset)
        self.ref = np.nan_to_num(np.nanmedian(clean, axis=0))
        self.offset = np.zeros(offset)
        # Numeric outputs are standardized residuals relative to the input.
        self.offset[:len(self.numeric)] = 0.
        for j, block in self.groups.items():
            levels = self.levels[j]
            counts = np.array([(clean[:, j] == v).sum() for v in levels]) + 1.
            self.ref[j] = levels[counts.argmax()]
            self.offset[block] = np.log(counts / counts.sum())
        if len(language):
            counts = np.nansum(clean[:, self.language] > .5, axis=0) + 1.
            self.ref[self.language] = counts / counts.sum()
            self.offset[self.lang_slice] = np.log(counts / counts.sum())
        self.rng = np.random.default_rng(61)

    def encode(self, raw, mask):
        z = np.clip((raw - self.center) / self.scale, -8, 8)
        ref = np.clip((self.ref-self.center)/self.scale, -8, 8)
        raw_view = np.where(np.isfinite(z), z, 0.)
        context_view = np.where(mask, 0., raw_view)
        return np.concatenate((raw_view, context_view, mask,
                               np.where(mask, ref, 0.)), axis=1)

    def fit(self, dirty, clean, epochs):
        # The clean side is used only in Stage I. Random masking also covers
        # columns absent from a particular synthetic corruption batch.
        valid = np.isfinite(clean)
        changed = valid & ~np.isclose(dirty, clean, atol=1e-7, rtol=1e-6)
        num = self.numeric
        targets = np.nan_to_num((clean[:, num] - dirty[:, num]) / self.scale[num])
        for epoch in range(epochs):
            mask = changed | (valid & (self.rng.random(clean.shape) < .1))
            lang = self.language
            if len(lang):
                corrupt = changed[:,lang].any(1) | (self.rng.random(len(mask)) < .10)
                mask[:,lang] = corrupt[:,None]
            if not mask.any():
                mask = valid.copy()
            x = self.encode(dirty, mask)
            h1, h2, z = self.net._layers(x)
            z += self.offset
            dz = np.zeros_like(z)
            residual = (z[:, :len(num)] - targets) * mask[:, num]
            loss = np.sum(residual ** 2)
            dz[:, :len(num)] = 2 * residual
            for j, block in self.groups.items():
                rows = np.flatnonzero(mask[:, j])
                if not len(rows):
                    continue
                p = softmax(z[rows, block])
                target = np.searchsorted(self.levels[j], clean[rows, j])
                pos = np.arange(len(rows)), target
                loss -= np.log(np.maximum(p[pos], 1e-12)).sum()
                p[pos] -= 1
                dz[rows, block] = p
            count = mask.sum()
            if len(lang):
                rows = np.flatnonzero(mask[:,lang[0]] & ((clean[:,lang] > .5).sum(1)==1))
                count += len(rows) - mask[:,lang].sum()
                if len(rows):
                    p = softmax(z[rows,self.lang_slice])
                    pos = np.arange(len(rows)), clean[rows][:,lang].argmax(1)
                    loss -= np.log(np.maximum(p[pos],1e-12)).sum()
                    p[pos] -= 1
                    dz[rows,self.lang_slice] = p
            count = max(1, count)
            self.net.backward(x, h1, h2, dz / count, .03)
        return float(loss / count)

    def propose(self, raw, mask, explore, onehot=None):
        x = self.encode(raw, mask)
        _, z = self.net.forward(x)
        z += self.offset
        result = raw.copy()
        num = self.numeric
        # During RL the policy samples a latent standardized value; clipping
        # and one-hot projection are deterministic parts of the environment.
        sigma = .05
        mu = z[:, :len(num)]
        eps = self.rng.normal(size=mu.shape) if explore else np.zeros_like(mu)
        values = np.clip(raw[:, num] + (mu + sigma * eps) * self.scale[num],
                         self.low[num], self.high[num])
        result[:, num] = np.where(mask[:, num], values, raw[:, num])
        grad = np.zeros_like(z)
        grad[:, :len(num)] = -eps / sigma * mask[:, num]
        for j, block in self.groups.items():
            rows = np.flatnonzero(mask[:, j])
            if not len(rows):
                continue
            p = softmax(z[rows, block])
            choice = p.argmax(1)
            result[rows, j] = self.levels[j][choice]
            p[np.arange(len(rows)), choice] -= 1
            grad[rows, block] = p
        if len(self.language):
            lang = self.language
            for i in np.flatnonzero(mask[:, lang].any(1)):
                active = np.flatnonzero(mask[i, lang])
                result[i, lang[active]] = 0.
                if np.any(raw[i, lang[~mask[i, lang]]] > .5):
                    continue
                block = self.lang_slice.start + active
                original = int(np.argmax(raw[i, lang[active]]))
                canonical_column = self.language_mapping.get(int(lang[active[original]]))
                if canonical_column is not None and canonical_column in lang[active]:
                    canonical = int(np.where(lang[active] == canonical_column)[0][0])
                    allowed = np.array([original, canonical], dtype=int)
                else:
                    allowed = np.arange(len(active), dtype=int)
                p = softmax(z[i,block[allowed]][None,:])[0]
                choice_local = int(p.argmax())
                choice = int(allowed[choice_local])
                original_local = int(np.where(allowed == original)[0][0])
                if (choice != original and p[choice_local] >= 0.60
                        and p[choice_local] - p[original_local] >= 0.20):
                    result[i, lang[active[choice]]] = 1.
                    p[choice_local] -= 1
                    grad[i,block[allowed]] = p
                else:
                    result[i, lang[active[original]]] = 1.
        elif onehot is not None and len(onehot):
            for i in np.flatnonzero(mask[:, onehot].any(axis=1)):
                group = onehot[mask[i, onehot]]
                known = onehot[~mask[i, onehot]]
                result[i, group] = 0.
                if not np.any(raw[i, known] > .5):
                    scores = np.array([z[i, self.groups[j]][-1] - z[i, self.groups[j]][0]
                                       if j in self.groups else values[i, np.searchsorted(num, j)]
                                       for j in group])
                    result[i, group[scores.argmax()]] = 1.
                for j in group:
                    if j in self.groups:
                        block = self.groups[j]
                        g = softmax(z[i:i+1, block])[0]
                        g[int(result[i, j])] -= 1
                        grad[i, block] = g
                    else:
                        grad[i, np.searchsorted(num, j)] = 0.
        return result, dict(features=x, gradient=grad, mask=mask)

    def metadata(self):
        return dict(language=self.language.tolist(), reference=self.ref.tolist(), offset=self.offset.tolist(), center=self.center.tolist(), scale=self.scale.tolist(),
                    low=self.low.tolist(), high=self.high.tolist(),
                    numeric=self.numeric.tolist(),
                    levels={str(j): v.tolist() for j, v in self.levels.items()})
