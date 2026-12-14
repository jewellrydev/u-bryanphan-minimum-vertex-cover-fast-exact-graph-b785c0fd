import os


def _augment(s_mask, comp, adj):
    # Improve an independent set by free vertices, (1,2)-swaps
    # (two tight vertices sharing one neighbour in the set replace it),
    # and single swaps that may unlock a later augmentation.
    seen = set()
    for _ in range(60):
        if s_mask in seen:
            break
        seen.add(s_mask)
        outside = comp & ~s_mask
        free = 0
        groups = {}
        m = outside
        while m:
            b = m & -m
            u = b.bit_length() - 1
            m ^= b
            nb = adj[u] & s_mask
            if not nb:
                free = b
                break
            if nb & (nb - 1) == 0:
                if nb in groups:
                    groups[nb].append(u)
                else:
                    groups[nb] = [u]
        if free:
            s_mask |= free
            continue
        done = False
        for s_bit, us in groups.items():
            if len(us) < 2:
                continue
            for i in range(len(us)):
                u = us[i]
                au = adj[u]
                for j in range(i + 1, len(us)):
                    w = us[j]
                    if not au >> w & 1:
                        s_mask = (s_mask ^ s_bit) | (1 << u) | (1 << w)
                        done = True
                        break
                if done:
                    break
            if done:
                break
        if done:
            continue
        swapped = False
        for s_bit, us in groups.items():
            cand = (s_mask ^ s_bit) | (1 << us[0])
            if cand not in seen:
                s_mask = cand
                swapped = True
                break
        if not swapped:
            break
    return s_mask


def _comp_alpha(comp, adj, cadj):
    size = comp.bit_count()
    if size <= 2:
        return 1
    # Bipartite check by bitset BFS colouring; if bipartite, Koenig:
    # alpha = size - maximum matching.
    side0 = comp & -comp
    side1 = 0
    seen = side0
    frontier = side0
    turn = 0
    bipartite = True
    while frontier:
        expand = 0
        f = frontier
        while f:
            b = f & -f
            expand |= adj[b.bit_length() - 1]
            f ^= b
        expand &= comp
        if expand & (side0 if turn == 0 else side1):
            bipartite = False
            break
        turn ^= 1
        frontier = expand & ~seen
        if turn == 0:
            side0 |= frontier
        else:
            side1 |= frontier
        seen |= frontier
    if bipartite:
        if side0.bit_count() > side1.bit_count():
            side0, side1 = side1, side0
        match_to = {}

        def try_k(u, seen_v):
            nb = adj[u] & comp
            while nb:
                b = nb & -nb
                v = b.bit_length() - 1
                nb ^= b
                if v in seen_v:
                    continue
                seen_v.add(v)
                if v not in match_to or try_k(match_to[v], seen_v):
                    match_to[v] = u
                    return True
            return False

        matching = 0
        m = side0
        while m:
            b = m & -m
            u = b.bit_length() - 1
            m ^= b
            if try_k(u, set()):
                matching += 1
        return size - matching

    # Initial independent set: greedy in increasing-degree order,
    # improved by swaps on larger components.
    verts = []
    m = comp
    while m:
        b = m & -m
        verts.append(b.bit_length() - 1)
        m ^= b
    verts.sort(key=lambda v: (adj[v] & comp).bit_count())
    avail = comp
    s_mask = 0
    for v in verts:
        if avail >> v & 1:
            s_mask |= 1 << v
            avail &= ~((1 << v) | adj[v])
    best = [s_mask.bit_count()]

    # Maximum clique on the complement graph (BBMC style): colour
    # classes of the complement are cliques of the original graph,
    # so the class count bounds the independent-set size.
    def color_classes(p_mask):
        classes = []
        append = classes.append
        adj_local = adj
        p = p_mask
        while p:
            av = p
            cls = 0
            while av:
                b = av & -av
                cls |= b
                p ^= b
                av &= adj_local[b.bit_length() - 1]
            append(cls)
        return classes

    def expand(r, p_mask, classes):
        bb = best[0]
        for ci in range(len(classes) - 1, -1, -1):
            if r + ci + 1 <= bb:
                return
            cls = classes[ci]
            while cls:
                b = cls & -cls
                v = b.bit_length() - 1
                cls ^= b
                new_p = p_mask & cadj[v]
                if new_p:
                    expand(r + 1, new_p, color_classes(new_p))
                    bb = best[0]
                elif r + 1 > bb:
                    bb = r + 1
                    best[0] = bb
                p_mask ^= b
                if r + ci + 1 <= bb:
                    return

    classes = color_classes(comp)
    if size >= 18 and len(classes) - best[0] > 1:
        s_mask = _augment(s_mask, comp, adj)
        if s_mask.bit_count() > best[0]:
            best[0] = s_mask.bit_count()
    if len(classes) > best[0]:
        expand(0, comp, classes)
    return best[0]


def solve_graph(n, adj):
    full = (1 << n) - 1
    mask = full
    alpha = 0
    # Reductions: isolated vertices join the independent set; a leaf
    # joins it and its neighbour leaves the graph. An isolated edge
    # contributes exactly one.
    while mask:
        take = 0
        remove = 0
        pairs = 0
        m = mask
        while m:
            b = m & -m
            v = b.bit_length() - 1
            nb = adj[v] & mask
            if not nb:
                take |= b
                remove |= b
            elif nb & (nb - 1) == 0:
                if adj[nb.bit_length() - 1] & mask == b:
                    if not remove & b:
                        pairs += 1
                        remove |= b | nb
                else:
                    take |= b
                    remove |= b | nb
            m ^= b
        if not remove:
            break
        alpha += take.bit_count() + pairs
        mask &= ~remove
    if mask:
        cadj = [full ^ (1 << v) ^ adj[v] for v in range(n)]
        rem = mask
        while rem:
            lsb = rem & -rem
            comp = lsb
            frontier = lsb
            while frontier:
                expand_bits = 0
                f = frontier
                while f:
                    b = f & -f
                    expand_bits |= adj[b.bit_length() - 1]
                    f ^= b
                frontier = expand_bits & rem & ~comp
                comp |= frontier
            rem ^= comp
            alpha += _comp_alpha(comp, adj, cadj)
    return n - alpha


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    name = None
    for entry in os.listdir(in_dir):
        if entry.endswith(".in"):
            name = entry
            break
    with open(os.path.join(in_dir, name), "rb") as fh:
        data = fh.read()
    nums = list(map(int, data.split()))
    answers = []
    if nums:
        pos = 1
        for _ in range(nums[0]):
            n = nums[pos]
            m = nums[pos + 1]
            pos += 2
            adj = [0] * n
            for _ in range(m):
                u = nums[pos]
                v = nums[pos + 1]
                pos += 2
                if u != v:
                    adj[u] |= 1 << v
                    adj[v] |= 1 << u
            answers.append(str(solve_graph(n, adj)))
    os.makedirs(out_dir, exist_ok=True)
    out_name = name[:-3] + ".out" if name else "out.out"
    with open(os.path.join(out_dir, out_name), "w") as fh:
        if answers:
            fh.write("\n".join(answers) + "\n")


if __name__ == "__main__":
    main()
