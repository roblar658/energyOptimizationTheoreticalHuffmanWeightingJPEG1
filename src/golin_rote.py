"""
Golin-Rote (1998) Dynamic Programming for Optimal Prefix-Free Binary Codes
with Unequal Letter Costs (w0, w1), plus Standard Huffman Baseline.

Referanse:
    M. J. Golin & G. Rote (1998), "A Dynamic Programming Algorithm for
    Constructing Optimal Prefix-Free Codes with Unequal Letter Costs",
    IEEE Transactions on Information Theory, Vol. 44, No. 5, pp. 1770-1781.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Dict, Iterable, List, Sequence, Tuple


@dataclass
class CodebookResult:
    """Resultat fra konstruksjon av prefiksfri kodebok."""

    codebook: Dict[Any, str]
    decode_tree: Dict[str, Any]
    weights: Tuple[float, float]
    int_weights: Tuple[int, int]
    weighted_cost: float
    raw_bit_length: int
    total_symbols: int
    exact: bool
    states_explored: int
    algorithm: str


def rationalize_weights(w0: float, w1: float, max_denom: int = 8) -> Tuple[int, int]:
    """
    Konverterer positive flyttalls- eller heltallsvekter (w0, w1) til
    reduserte positive heltall (c0, c1) for Golin-Rote DP.
    """
    if w0 <= 0 or w1 <= 0:
        raise ValueError(f"Vektene w0 og w1 må være strengt positive, fikk ({w0}, {w1}).")

    if abs(w0 - round(w0)) < 1e-9 and abs(w1 - round(w1)) < 1e-9:
        c0, c1 = int(round(w0)), int(round(w1))
        g = math.gcd(c0, c1)
        return max(1, c0 // g), max(1, c1 // g)

    frac = Fraction(w0 / w1).limit_denominator(max_denom)
    c0, c1 = frac.numerator, frac.denominator
    g = math.gcd(c0, c1)
    return max(1, c0 // g), max(1, c1 // g)


def find_kraft_root(a: int, b: int) -> float:
    """Finner den unike roten rho > 1 av den generaliserte Kraft-ligningen rho^(-a) + rho^(-b) = 1."""
    lo, hi = 1.0, 2.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if mid ** (-a) + mid ** (-b) > 1.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def verify_prefix_free(codebook: Dict[Any, str]) -> bool:
    """Verifiserer at ingen kodeord er et prefiks av et annet kodeord."""
    codes = sorted(codebook.values())
    for i in range(len(codes) - 1):
        if codes[i + 1].startswith(codes[i]):
            return False
    return True


def build_decode_tree(codebook: Dict[Any, str]) -> Dict[str, Any]:
    """Bygger et binært oppslagstre for rask prefiksfri dekoding."""
    root: Dict[str, Any] = {}
    for sym, code in codebook.items():
        node = root
        for ch in code:
            if ch not in node:
                node[ch] = {}
            node = node[ch]
        node["$"] = sym
    return root


def build_huffman_codebook(freq_map: Dict[Any, int]) -> CodebookResult:
    """
    Standard binær Huffman-koding (tilsvarende like bokstavkostnader w0 = w1 = 1).
    Brukes som referanse (baseline) mot Golin-Rote DP.
    """
    items = [(sym, int(cnt)) for sym, cnt in freq_map.items() if cnt > 0]
    n = len(items)
    if n == 0:
        return CodebookResult({}, {}, (1.0, 1.0), (1, 1), 0.0, 0, 0, True, 0, "Huffman")
    if n == 1:
        sym, cnt = items[0]
        cb = {sym: "0"}
        return CodebookResult(cb, build_decode_tree(cb), (1.0, 1.0), (1, 1), float(cnt), cnt, cnt, True, 1, "Huffman")

    heap: List[Tuple[int, int, list]] = []
    uid = 0
    for sym, cnt in items:
        heapq.heappush(heap, (cnt, uid, [True, sym]))
        uid += 1

    while len(heap) > 1:
        f1, _, n1 = heapq.heappop(heap)
        f2, _, n2 = heapq.heappop(heap)
        heapq.heappush(heap, (f1 + f2, uid, [False, n1, n2]))
        uid += 1

    cb: Dict[Any, str] = {}

    def assign_safe(node: list, prefix: str) -> None:
        if node[0]:
            cb[node[1]] = prefix
        else:
            assign_safe(node[1], prefix + "0")
            assign_safe(node[2], prefix + "1")

    assign_safe(heap[0][2], "")
    total_bits = sum(cnt * len(cb[sym]) for sym, cnt in items)
    total_syms = sum(cnt for _, cnt in items)
    return CodebookResult(
        codebook=cb,
        decode_tree=build_decode_tree(cb),
        weights=(1.0, 1.0),
        int_weights=(1, 1),
        weighted_cost=float(total_bits),
        raw_bit_length=total_bits,
        total_symbols=total_syms,
        exact=True,
        states_explored=n,
        algorithm="Huffman",
    )


def _shannon_fano_kraft_ub(p: Sequence[float], a: int, b: int, rho: float) -> Tuple[List[str], float]:
    """
    Rask O(n log n) øvre grense via Kraft-splitt (rho^(-a) : rho^(-b)) for sorterte sannsynligheter p.
    Gir et gyldig prefiksfritt fullstendig binærtre for stram beskjæring i Golin-Rote DP.
    """
    n = len(p)
    if n == 0:
        return [], 0.0
    if n == 1:
        return ["a"], a * p[0]

    p_left_target = rho ** (-a)
    pref = [0.0] * (n + 1)
    for i in range(n):
        pref[i + 1] = pref[i] + p[i]

    codes = [""] * n
    total_cost = 0.0

    def rec(lo: int, hi: int, prefix: str, depth: int) -> None:
        nonlocal total_cost
        cnt = hi - lo
        if cnt == 1:
            codes[lo] = prefix
            total_cost += depth * p[lo]
            return
        if cnt == 2:
            codes[lo] = prefix + "a"
            codes[lo + 1] = prefix + "b"
            total_cost += (depth + a) * p[lo] + (depth + b) * p[lo + 1]
            return

        tot = pref[hi] - pref[lo]
        target = pref[lo] + tot * p_left_target
        l_idx, r_idx = lo + 1, hi - 1
        while l_idx < r_idx:
            mid = (l_idx + r_idx) // 2
            if pref[mid] < target:
                l_idx = mid + 1
            else:
                r_idx = mid
        best_k = l_idx
        if best_k > lo + 1 and abs(pref[best_k - 1] - target) < abs(pref[best_k] - target):
            best_k -= 1
        rec(lo, best_k, prefix + "a", depth + a)
        rec(best_k, hi, prefix + "b", depth + b)

    rec(0, n, "", 0)
    return codes, total_cost


def _golin_rote_beam_dp(
    p: Sequence[float],
    a: int,
    b: int,
    rho: float,
    beam_width: int = 450,
) -> Tuple[List[str], float]:
    """
    Nivå-for-nivå Golin-Rote DP med strålebeskjæring (beam pruning) guidet av
    Kraft-Gibbs-heuristikken. Brukes kun som rask høypresisjons-fallback dersom
    eksakt DP overstiger max_states ved svært store (n, b).
    """
    n = len(p)
    W = [0.0] * (n + 1)
    for i in range(n - 1, -1, -1):
        W[i] = W[i + 1] + p[i]
    P_pref = [0.0] * (n + 1)
    for i in range(n):
        P_pref[i + 1] = P_pref[i] + p[i]

    log_rho = math.log(rho)
    rho_pow = [rho ** (-j) for j in range(b)]
    H_rem = [0.0] * (n + 1)
    suf = 0.0
    for m in range(n - 1, -1, -1):
        if p[m] > 0.0:
            suf += -p[m] * math.log(p[m])
        H_rem[m] = (suf + W[m] * math.log(W[m])) / log_rho if W[m] > 0.0 else 0.0

    def score_state(g_val: float, m: int, l_vec: Tuple[int, ...]) -> float:
        if m == n:
            return g_val
        K = sum(l_vec[j] * rho_pow[j] for j in range(b) if l_vec[j])
        if K <= 0.0:
            return float("inf")
        return g_val + max(0.0, H_rem[m] - W[m] * (math.log(K) / log_rho))

    start_l = (1,) + (0,) * (b - 1)
    layers: List[Dict[Tuple[int, Tuple[int, ...]], Tuple[float, Any, int, int]]] = [
        {(0, start_l): (0.0, None, 0, 0)}
    ]
    best_goal: Tuple[float, int, Any] = (float("inf"), -1, None)

    max_levels = n * b + 16
    for lvl in range(max_levels):
        cur_layer = layers[lvl]
        if not cur_layer:
            break
        nxt_layer: Dict[Tuple[int, Tuple[int, ...]], Tuple[float, Any, int, int]] = {}
        for state, (g_val, _, _, _) in cur_layer.items():
            m, l_vec = state
            S = sum(l_vec)
            if m + S == n:
                extra = 0.0
                cm = m
                for j in range(b):
                    cnt = l_vec[j]
                    if cnt > 0:
                        extra += j * (P_pref[cm + cnt] - P_pref[cm])
                        cm += cnt
                tot = g_val + extra
                if tot < best_goal[0]:
                    best_goal = (tot, lvl, state)
                continue

            l0 = l_vec[0]
            if l0 == 0:
                new_l = l_vec[1:] + (0,)
                ns = (m, new_l)
                ng = g_val + W[m]
                if ns not in nxt_layer or ng < nxt_layer[ns][0]:
                    nxt_layer[ns] = (ng, state, 0, 0)
                continue

            max_e = min(l0, n - m - S)
            min_e = 1 if (S == l0 and m + l0 < n) else 0
            for e in range(min_e, max_e + 1):
                q = l0 - e
                nm = m + q
                nl = list(l_vec[1:]) + [0]
                nl[a - 1] += e
                nl[b - 1] += e
                ns = (nm, tuple(nl))
                ng = g_val + W[nm]
                if ns not in nxt_layer or ng < nxt_layer[ns][0]:
                    nxt_layer[ns] = (ng, state, q, e)

        if len(nxt_layer) > beam_width:
            ranked = sorted(
                nxt_layer.items(),
                key=lambda kv: score_state(kv[1][0], kv[0][0], kv[0][1]),
            )[:beam_width]
            nxt_layer = dict(ranked)
        layers.append(nxt_layer)
        if not nxt_layer:
            break

    if best_goal[2] is None:
        return _shannon_fano_kraft_ub(p, a, b, rho)

    tot_cost, end_lvl, cur_state = best_goal
    steps: List[Tuple[int, int]] = []
    _, pl = cur_state
    for j in range(b - 1, -1, -1):
        steps.append((pl[j], 0))
    for lvl in range(end_lvl, 0, -1):
        _, prev_state, q, e = layers[lvl][cur_state]
        steps.append((q, e))
        cur_state = prev_state
    steps.reverse()

    active: Dict[int, List[str]] = {0: [""]}
    leaf_codes: List[str] = []
    for L, (q, e) in enumerate(steps):
        nodes = active.pop(L, [])
        for code in nodes[:q]:
            leaf_codes.append(code)
        for code in nodes[q:]:
            active.setdefault(L + a, []).append(code + "a")
            active.setdefault(L + b, []).append(code + "b")
    return leaf_codes, tot_cost


def build_golin_rote_codebook(
    freq_map: Dict[Any, int],
    w0: float = 1.0,
    w1: float = 1.0,
    use_astar: bool = True,
    max_states: int = 35000,
    force_dp_when_equal: bool = False,
) -> CodebookResult:
    """
    Konstruerer en optimal prefiksfri binærkode for ulike bokstavkostnader (w0 for '0', w1 for '1')
    ved hjelp av Golin-Rote (1998) dynamisk programmering på nivå-avkuttings-DAG-en.

    Tilstand i Golin-Rote DAG:
        (m, (l_0, l_1, ..., l_{b-1}))
        der m = antall løvnoder ferdigplassert på dyp < L,
        og l_j = antall åpne noder som ankommer på dyp L + j (for 0 <= j < b).

    Overgang ved nivå L:
        Velg e ekspansjoner blant l_0 åpne noder (q = l_0 - e blir løvnoder),
        hver ekspansjon produserer barn på dyp L + a og L + b.
        Stegkostnad ved å flytte snittlinjen L -> L + 1 er W(m + q) = sum(p_{m+q+1..n}).
    """
    items = [(sym, int(cnt)) for sym, cnt in freq_map.items() if cnt > 0]
    n = len(items)
    c0, c1 = rationalize_weights(w0, w1)

    if n == 0:
        return CodebookResult({}, {}, (float(w0), float(w1)), (c0, c1), 0.0, 0, 0, True, 0, "Golin-Rote DP")

    if n == 1:
        sym, cnt = items[0]
        bit = "0" if w0 <= w1 else "1"
        cb = {sym: bit}
        w_cost = cnt * (w0 if bit == "0" else w1)
        return CodebookResult(
            codebook=cb,
            decode_tree=build_decode_tree(cb),
            weights=(float(w0), float(w1)),
            int_weights=(c0, c1),
            weighted_cost=float(w_cost),
            raw_bit_length=cnt,
            total_symbols=cnt,
            exact=True,
            states_explored=1,
            algorithm="Golin-Rote DP",
        )

    if c0 == c1 and not force_dp_when_equal:
        hres = build_huffman_codebook(freq_map)
        w_cost = sum(
            cnt * (hres.codebook[sym].count("0") * w0 + hres.codebook[sym].count("1") * w1)
            for sym, cnt in items
        )
        return CodebookResult(
            codebook=hres.codebook,
            decode_tree=hres.decode_tree,
            weights=(float(w0), float(w1)),
            int_weights=(1, 1),
            weighted_cost=float(w_cost),
            raw_bit_length=hres.raw_bit_length,
            total_symbols=hres.total_symbols,
            exact=True,
            states_explored=hres.states_explored,
            algorithm="Golin-Rote DP (c0=c1 -> Huffman)",
        )

    swapped = c0 > c1
    a, b = (c1, c0) if swapped else (c0, c1)
    bit_a = "1" if swapped else "0"
    bit_b = "0" if swapped else "1"

    items.sort(key=lambda kv: kv[1], reverse=True)
    syms = [kv[0] for kv in items]
    p = [float(kv[1]) for kv in items]
    total_syms = sum(kv[1] for kv in items)

    W = [0.0] * (n + 1)
    for i in range(n - 1, -1, -1):
        W[i] = W[i + 1] + p[i]

    P_pref = [0.0] * (n + 1)
    for i in range(n):
        P_pref[i + 1] = P_pref[i] + p[i]

    rho = find_kraft_root(a, b)
    log_rho = math.log(rho)
    rho_pow = [rho ** (-j) for j in range(b)]

    H_rem = [0.0] * (n + 1)
    suf = 0.0
    for m in range(n - 1, -1, -1):
        if p[m] > 0.0:
            suf += -p[m] * math.log(p[m])
        H_rem[m] = (suf + W[m] * math.log(W[m])) / log_rho if W[m] > 0.0 else 0.0

    _, ub = _shannon_fano_kraft_ub(p, a, b, rho)

    def heuristic(m: int, l_vec: Tuple[int, ...]) -> float:
        if not use_astar or m == n:
            return 0.0
        K = 0.0
        for j in range(b):
            if l_vec[j]:
                K += l_vec[j] * rho_pow[j]
        if K <= 0.0:
            return float("inf")
        h_val = H_rem[m] - W[m] * (math.log(K) / log_rho)
        return h_val - 1e-11 if h_val > 1e-11 else 0.0

    start_l = (1,) + (0,) * (b - 1)
    start = (0, start_l)
    goal = (n, (0,) * b)

    dist: Dict[Tuple[int, Tuple[int, ...]], float] = {start: 0.0}
    parent: Dict[Tuple[int, Tuple[int, ...]], Tuple[Any, int, int]] = {}
    pq: List[Tuple[float, float, Tuple[int, Tuple[int, ...]]]] = [
        (heuristic(0, start_l), 0.0, start)
    ]
    expanded = 0
    exact = True

    while pq:
        f_val, g_val, state = heapq.heappop(pq)
        if use_astar and f_val > ub + 1e-9:
            break
        if g_val > dist.get(state, float("inf")) + 1e-12:
            continue
        expanded += 1
        if state == goal:
            break
        if expanded > max_states:
            exact = False
            break

        m, l_vec = state
        l0 = l_vec[0]
        S = sum(l_vec)

        if m + S == n:
            extra = 0.0
            cm = m
            for j in range(b):
                cnt = l_vec[j]
                if cnt > 0:
                    extra += j * (P_pref[cm + cnt] - P_pref[cm])
                    cm += cnt
            new_g = g_val + extra
            if new_g < dist.get(goal, float("inf")) - 1e-12:
                dist[goal] = new_g
                parent[goal] = (state, -1, -1)
                if new_g < ub:
                    ub = new_g
                heapq.heappush(pq, (new_g, new_g, goal))
            continue

        if l0 == 0:
            shift = 1
            while shift < b and l_vec[shift] == 0:
                shift += 1
            new_l = l_vec[shift:] + (0,) * shift
            new_state = (m, new_l)
            new_g = g_val + shift * W[m]
            h_val = heuristic(m, new_l)
            if (not use_astar or new_g + h_val <= ub + 1e-9) and new_g < dist.get(new_state, float("inf")) - 1e-12:
                dist[new_state] = new_g
                parent[new_state] = (state, -2, shift)
                heapq.heappush(pq, (new_g + h_val, new_g, new_state))
            continue

        max_e = min(l0, n - m - S)
        min_e = 1 if (S == l0 and m + l0 < n) else 0
        for e in range(min_e, max_e + 1):
            q = l0 - e
            new_m = m + q
            nl = list(l_vec[1:]) + [0]
            nl[a - 1] += e
            nl[b - 1] += e
            new_l = tuple(nl)
            new_g = g_val + W[new_m]
            h_val = heuristic(new_m, new_l)
            if use_astar and new_g + h_val > ub + 1e-9:
                continue
            new_state = (new_m, new_l)
            if new_g < dist.get(new_state, float("inf")) - 1e-12:
                dist[new_state] = new_g
                parent[new_state] = (state, q, e)
                heapq.heappush(pq, (new_g + h_val, new_g, new_state))

    algo_name = "Golin-Rote DP (eksakt)"
    if exact and goal in parent:
        steps: List[Tuple[int, int]] = []
        cur = goal
        while cur != start:
            prev, q, e = parent[cur]
            if q == -1:
                _, pl = prev
                for j in range(b - 1, -1, -1):
                    steps.append((pl[j], 0))
            elif q == -2:
                for _ in range(e):
                    steps.append((0, 0))
            else:
                steps.append((q, e))
            cur = prev
        steps.reverse()

        active: Dict[int, List[str]] = {0: [""]}
        leaf_codes: List[str] = []
        for L, (q, e) in enumerate(steps):
            nodes = active.pop(L, [])
            for code in nodes[:q]:
                leaf_codes.append(code)
            for code in nodes[q:]:
                active.setdefault(L + a, []).append(code + bit_a)
                active.setdefault(L + b, []).append(code + bit_b)
    else:
        exact = False
        algo_name = "Golin-Rote DP (beam)"
        ab_codes, _ = _golin_rote_beam_dp(p, a, b, rho, beam_width=450)
        leaf_codes = [c.replace("a", bit_a).replace("b", bit_b) for c in ab_codes]

    cb = {syms[i]: leaf_codes[i] for i in range(n)}
    raw_bits = sum(int(p[i]) * len(leaf_codes[i]) for i in range(n))
    weighted_cost = sum(
        p[i] * (leaf_codes[i].count("0") * w0 + leaf_codes[i].count("1") * w1)
        for i in range(n)
    )

    return CodebookResult(
        codebook=cb,
        decode_tree=build_decode_tree(cb),
        weights=(float(w0), float(w1)),
        int_weights=(c0, c1),
        weighted_cost=float(weighted_cost),
        raw_bit_length=raw_bits,
        total_symbols=total_syms,
        exact=exact,
        states_explored=expanded,
        algorithm=algo_name,
    )


def encode_symbols(symbols: Iterable[Any], codebook: Dict[Any, str]) -> str:
    """Koder en symbolsekvens til en binær bitstreng ved bruk av prefiksfri kodebok."""
    return "".join(codebook[s] for s in symbols)


def decode_symbols(bitstream: str, decode_tree: Dict[str, Any], count: int | None = None) -> List[Any]:
    """Dekoder en binær bitstreng tilbake til nøyaktig opprinnelig symbolsekvens."""
    out: List[Any] = []
    if not bitstream or not decode_tree:
        return out
    node = decode_tree
    for ch in bitstream:
        node = node[ch]
        if "$" in node:
            out.append(node["$"])
            node = decode_tree
            if count is not None and len(out) >= count:
                break
    return out
