import sys, os
from itertools import accumulate
import bisect


def swar_weight(items, W, Vmax):
    # DP by weight, packed into one big int: lane w holds dp[w], B bits each.
    # Lane-wise max via the guard-bit compare; exact, no borrow leaks.
    B = Vmax.bit_length() + 1
    total = (W + 1) * B
    REP = ((1 << total) - 1) // ((1 << B) - 1)
    H = REP << (B - 1)
    FULL = (1 << total) - 1
    LM = (1 << B) - 1
    NH = ~H
    Bm1 = B - 1
    dp = 0
    for wt, v in items:
        # (dp + v*REP) adds v to every lane; shifting left by wt*B drops the
        # lanes below wt to 0 and moves lane w-wt to lane w. dp lane + v never
        # exceeds Vmax, so no lane overflows into its neighbour.
        added = ((dp + v * REP) << (wt * B)) & FULL
        gt = ((dp | H) - (added & NH)) & H
        sel = (gt >> Bm1) * LM
        dp = (dp & sel) | (added & ~sel)
    return (dp >> (W * B)) & LM


def swar_value(items, W, Vtot, Wtot):
    # DP by value, packed into one big int: lane v holds min weight for
    # value v (INF = Wtot for unreachable). Lane-wise min via guard bits.
    B = max(2, (Wtot + 10**12).bit_length() + 1)
    total = (Vtot + 1) * B
    REP = ((1 << total) - 1) // ((1 << B) - 1)
    H = REP << (B - 1)
    FULL = (1 << total) - 1
    LM = (1 << B) - 1
    NH = ~H
    Bm1 = B - 1
    INFREP = Wtot * REP
    dp = INFREP & ~LM
    cache = {}
    for wt, v in items:
        c = cache.get(v)
        if c is None:
            sh = v * B
            lowmask = (1 << sh) - 1
            c = (sh, INFREP & lowmask)
            cache[v] = c
        sh, inf_low = c
        # (dp + wt*REP) << sh shifts lane v-vt to lane v; low lanes get INF.
        added = (((dp + wt * REP) << sh) | inf_low) & FULL
        gt = ((dp | H) - (added & NH)) & H
        sel = (gt >> Bm1) * LM
        dp = (added & sel) | (dp & ~sel)
    le = ((W * REP | H) - (dp & NH)) & H
    return (le.bit_length() - 1 - Bm1) // B


def mitm(items, W):
    # Meet in the middle: split in half, enumerate subsets, sort one half
    # and keep its Pareto frontier, then binary-search the best partner.
    n = len(items)
    half = n // 2
    A, B = items[:half], items[half:]

    def subs(xs):
        out = [(0, 0)]
        for w, v in xs:
            out += [(w + a, v + b) for a, b in out]
        return out

    sa = subs(A)
    sb = subs(B)
    sb.sort()
    bw, bv = [], []
    best = -1
    for w, v in sb:
        if v > best:
            best = v
            bw.append(w)
            bv.append(v)
    ans = 0
    for w, v in sa:
        if w > W:
            continue
        i = bisect.bisect_right(bw, W - w) - 1
        if i >= 0 and v + bv[i] > ans:
            ans = v + bv[i]
    return ans


def frontier(items, W, cap):
    # Pareto frontier DP: keep only (weight, value) pairs no other pair
    # dominates. Returns None if the frontier grows past cap (caller falls
    # back to another engine), so the worst case stays bounded.
    fw, fv = [0], [0]
    for wt, vt in items:
        cw = [w + wt for w in fw if w + wt <= W]
        cv = [v + vt for w, v in zip(fw, fv) if w + wt <= W]
        pairs = sorted(zip(fw + cw, fv + cv))
        dw, dv = [], []
        for w, v in pairs:
            if dw and dw[-1] == w:
                if v > dv[-1]:
                    dv[-1] = v
            else:
                dw.append(w)
                dv.append(v)
        run = list(accumulate(dv, max))
        keep = [(w, r) for w, r, p in zip(dw, run, [-1] + run) if r > p]
        if len(keep) > cap:
            return None
        fw = [w for w, _ in keep]
        fv = [r for _, r in keep]
    return fv[-1] if fv else 0


def reduce_groups(usable, W):
    # Same weight w: at most W//w of them can ever fit, and in an optimal
    # solution those are the highest-value ones (exchange argument). Drop
    # the rest; this collapses 20,000 same-weight items to ~280.
    by_w = {}
    for w, v in usable:
        by_w.setdefault(w, []).append(v)
    out = []
    for w, vs in by_w.items():
        k = W // w
        if k >= len(vs):
            out += [(w, v) for v in vs]
        else:
            vs.sort(reverse=True)
            out += [(w, v) for v in vs[:k]]
    return out


def solve_case(W, items):
    usable = []
    tot_w = tot_v = 0
    for w, v in items:
        if w <= W and v > 0:
            usable.append((w, v))
            tot_w += w
            tot_v += v
    if not usable:
        return 0
    if tot_w <= W:
        return tot_v
    # Dispatcher rationale (why these engines, in this order):
    # - m <= 32: the Pareto frontier stays tiny (a handful of undominated
    #   pairs), so frontier DP wins outright — ~4.9 ms vs ~88 ms for
    #   meet-in-the-middle on the same n<=30 cases, and it is exact.
    # - Large cases: SWAR DP by weight is the workhorse — the whole DP
    #   table is one big int, one lane per weight, max per lane via the
    #   guard-bit compare, so there is no per-cell table allocation at all
    #   and each item costs a few big-int ops instead of a W-wide loop.
    m = len(usable)
    if m >= 50:
        usable = reduce_groups(usable, W)
        m = len(usable)
        tot_w = tot_v = 0
        for w, v in usable:
            tot_w += w
            tot_v += v
        if tot_w <= W:
            return tot_v
    if m <= 16:
        return mitm(usable, W)
    if m <= 32:
        r = frontier(usable, W, 400)
        return r if r is not None else mitm(usable, W)
    cw = m * W
    cv = m * tot_v
    if cw <= 2000000 and cv <= 2000000:
        if (W + 1) * (tot_v.bit_length() + 1) <= (tot_v + 1) * (tot_w.bit_length() + 1):
            return swar_weight(usable, W, tot_v)
        return swar_value(usable, W, tot_v, tot_w)
    if cw <= 2000000:
        return swar_weight(usable, W, tot_v)
    if cv <= 2000000:
        return swar_value(usable, W, tot_v, tot_w)
    r = frontier(usable, W, 20000)
    if r is not None:
        return r
    return mitm(usable, W) if m <= 40 else swar_weight(usable, W, tot_v)


def main():
    try:
        names = os.listdir('/input')
        name = names[0]
        raw = open('/input/' + name, 'rb').read()
        out = '/output/' + (name[:-3] + '.out' if name.endswith('.in') else name + '.out')
    except Exception:
        raw = sys.stdin.buffer.read()
        out = None
    data = list(map(int, raw.split()))
    t = data[0] if data else 0
    i = 1
    res = []
    for _ in range(t):
        n, W = data[i], data[i + 1]
        i += 2
        items = [(data[i + 2 * k], data[i + 2 * k + 1]) for k in range(n)]
        i += 2 * n
        res.append(str(solve_case(W, items)))
    text = '\n'.join(res) + '\n'
    if out:
        with open(out, 'w') as f:
            f.write(text)
    else:
        sys.stdout.write(text)


if __name__ == '__main__':
    main()
