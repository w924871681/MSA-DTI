from common import *
KEY = ["stage", "VM", "slug", "H", "K", "arch"]
ANCHOR = KEY + ["anchor"]
LAMBDAS = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0)
WIDE = (0.000316227766, 0.00316227766, 0.0316227766, 0.316227766, 3.16227766, 31.6227766)
AMPLITUDES = (0.25, 0.5, 1.)
ORDINARY = ("iso", "wide", "trace", "support", "target", "diag")
MENUS = {
    "raw": ("raw",), "bias": ("raw", "bias"), "response": ("raw", "bias", "affine"),
    "ridge": ("raw", "bias", "affine", "iso"),
}
COMMON = MENUS["ridge"]
for extra in ("wide", "trace", "support", "target", "diag", "excess"):
    MENUS[extra] = COMMON + (extra,)
MENUS["all_simple"] = ("raw", "bias", "affine") + ORDINARY
MENUS["all_plus"] = MENUS["all_simple"] + ("excess",)
MENUS["excess_alone"] = ("raw", "bias", "affine", "excess")

def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def atom_json(path, rec):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(rec, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8")
    temp.replace(path)

def bank_for(hs, ps, ys, hv, pv, W, b):
    """All slope and bias targets come from the K support residuals. hv contributes only inputs."""
    k, dim = hs.shape
    out = ys.shape[1]
    hs_mean = hs.mean(axis=0)
    hvc = hv - hs_mean
    scale = max(float(np.square(hvc).mean()), 1e-12)**.5
    zs, zv = (hs-hs_mean)/scale, hvc/scale
    cs, cv = zs.T @ zs/k, zv.T @ zv/len(zv)
    ev, directions = np.linalg.eigh((cv-cs + (cv-cs).T)*.5)
    excess = (directions * np.maximum(ev, 0.)) @ directions.T
    identity = np.eye(dim)
    residual = ys-ps
    bias = residual.mean(axis=0)
    rhs = zs.T @ (residual-bias)/k
    states = []
    def add(family, label, delta_w, delta_b, factor=1.):
        states.append((family, label, (W+factor*delta_w).astype(np.float32),
                       (b+factor*delta_b).astype(np.float32)))
    zero = np.zeros((out,dim), dtype=float)
    add("raw", "raw", zero, np.zeros(out))
    for i,t in enumerate(AMPLITUDES):
        add("bias", f"bias_{i}", zero, bias,t)
    pc = ps-ps.mean(axis=0)
    var = np.square(pc).mean(axis=0)
    cov = (pc*(residual-bias)).mean(axis=0)
    for j,lam in enumerate(LAMBDAS):
        slope = np.divide(cov, (1.+lam)*var, out=np.zeros_like(cov), where=var>1e-14)
        dw = slope[:,None]*W
        db = bias+slope*(b-ps.mean(axis=0))
        for i,t in enumerate(AMPLITUDES):
            add("affine",f"affine_{j}_{i}",dw,db,t)
    metrics = {"iso":identity,"wide":identity,"trace":(1.+np.trace(excess)/dim)*identity,
               "support":identity+cs,"target":identity+cv,"diag":identity+np.diag(np.diag(excess)),
               "excess":identity+excess}
    for family, metric in metrics.items():
        for j,lam in enumerate(WIDE if family=="wide" else LAMBDAS):
            coef = np.linalg.solve(cs+lam*metric, rhs).T/scale
            intercept = bias - coef@hs_mean
            for i,t in enumerate(AMPLITUDES):
                add(family,f"{family}_{j}_{i}",coef,intercept,t)
    families, labels, weights, biases = zip(*states, strict=True)
    return (np.array(families),np.array(labels),np.stack(weights),np.stack(biases),
            np.array([scale, np.trace(cs), np.trace(cv), np.trace(excess), (ev>0).sum()]))

def per_horizon(h, y, original_pred, ref_w, ref_b, weights, biases):
    """Exact quadratic for the additive prediction movement, preserving the measured GPU anchor."""
    design = np.column_stack((h, np.ones(len(h))))
    error = original_pred-y
    gram, cross = design.T@design/len(h), error.T@design/len(h)
    base = np.square(error).mean(axis=0)
    diff = np.concatenate((weights.astype(float)-ref_w, (biases.astype(float)-ref_b)[:,:,None]),axis=-1)
    flat = diff.reshape(-1,diff.shape[-1])
    quadratic = ((flat @ gram)*flat).sum(axis=1).reshape(diff.shape[:2])
    scores = base + 2*(diff*cross).sum(axis=-1)+quadratic
    if not np.isfinite(scores).all() or scores.min() < -1e-9:
        raise ArithmeticError("nonfinite or negative head risk")
    return np.maximum(scores,0.)

def allowed(families, menu):
    return np.concatenate([np.flatnonzero(families==f) for f in menu])

def pick(scores, ix):
    return int(ix[np.flatnonzero(scores[ix] <= scores[ix].min()+1e-14)[0]])

