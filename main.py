# Minimum vertex cover via maximum independent set.
# Split into components, solve bipartite components by
# König matching, and the rest by MCS maximum clique on
# the complement with a greedy colouring bound.

# Standard library only.
import os


def mis_component(adj, n):
    full = (1 << n) - 1
    comp = [full & ~adj[v] & ~(1 << v) for v in range(n)]
    best = 0
    taken = 0
    for v in sorted(range(n), key=lambda x: adj[x].bit_count()):
        if not (taken >> v) & 1:
            best += 1
            taken |= adj[v] | (1 << v)

    def expand(r, p):
        nonlocal best
        ordered = []
        colors = []
        uncolored = p
        color = 0
        while uncolored:
            color += 1
            avail = uncolored
            while avail:
                lsb = avail & -avail
                v = lsb.bit_length() - 1
                ordered.append(v)
                colors.append(color)
                uncolored &= ~lsb
                avail &= ~lsb
                avail &= ~comp[v]
        prefix = 0
        prefixes = []
        for v in ordered:
            prefixes.append(prefix)
            prefix |= 1 << v
        for i in range(len(ordered) - 1, -1, -1):
            if r + colors[i] <= best:
                return
            v = ordered[i]
            new_p = prefixes[i] & comp[v]
            if new_p:
                expand(r + 1, new_p)
            elif r + 1 > best:
                best = r + 1

    expand(0, full)
    return best


def mis_size(adj, n):
    seen = 0
    total = 0
    for s in range(n):
        if (seen >> s) & 1:
            continue
        comp = []
        stack = [s]
        seen |= 1 << s
        while stack:
            v = stack.pop()
            comp.append(v)
            m = adj[v] & ~seen
            while m:
                lsb = m & -m
                seen |= lsb
                stack.append(lsb.bit_length() - 1)
                m ^= lsb
        k = len(comp)
        if k == 1:
            total += 1
            continue
        idx = {v: i for i, v in enumerate(comp)}
        sub = [0] * k
        for v in comp:
            m = adj[v]
            while m:
                lsb = m & -m
                u = lsb.bit_length() - 1
                if u in idx:
                    sub[idx[v]] |= 1 << idx[u]
                m ^= lsb
        color = [-1] * k
        bip = True
        for s2 in range(k):
            if color[s2] >= 0:
                continue
            color[s2] = 0
            stack = [s2]
            while stack and bip:
                v = stack.pop()
                m = sub[v]
                while m:
                    lsb = m & -m
                    u = lsb.bit_length() - 1
                    if color[u] < 0:
                        color[u] = color[v] ^ 1
                        stack.append(u)
                    elif color[u] == color[v]:
                        bip = False
                        break
                    m ^= lsb
            if not bip:
                break
        if not bip:
            total += mis_component(sub, k)
            continue
        match = [-1] * k

        def aug(v, vis):
            m = sub[v]
            while m:
                lsb = m & -m
                u = lsb.bit_length() - 1
                if not vis[u]:
                    vis[u] = True
                    if match[u] < 0 or aug(match[u], vis):
                        match[u] = v
                        return True
                m ^= lsb
            return False

        matching = 0
        for v in range(k):
            if color[v] == 0 and aug(v, [False] * k):
                matching += 1
        total += k - matching
    return total


def main():
    inp = os.environ.get('MAKEFUN_INPUT_DIR', '/input')
    out = os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')
    name = [f for f in os.listdir(inp) if f.endswith('.in')][0]
    data = list(map(int, open(os.path.join(inp, name), 'rb').read().split()))
    it = iter(data)
    t = next(it)
    answers = []
    for _ in range(t):
        n = next(it)
        m = next(it)
        adj = [0] * n
        for _ in range(m):
            u = next(it)
            v = next(it)
            adj[u] |= 1 << v
            adj[v] |= 1 << u
        answers.append(str(n - mis_size(adj, n)))
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, name[:-3] + '.out'), 'w') as f:
        f.write('\n'.join(answers) + '\n')


# One answer per graph, in input order.
if __name__ == '__main__':
    main()
