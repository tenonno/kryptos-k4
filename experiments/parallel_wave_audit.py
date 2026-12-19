"""Read-only cross-checks of H94/H100/H101 and the literary lag-nine statistic.

Run python -m experiments.parallel_wave_audit. Writes only this audit's JSON.
"""
import json
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np

from k4.data import CRIB_CHARS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET

ALPHAS = (STD_ALPHABET, KRYPTOS_ALPHABET)
N = len(K4_CIPHERTEXT)


def reverse_autokey():
    rows = []
    for length in range(1, 31):
        feasible = 0
        maxima = []
        witness = None
        for text, feedback, mode in product(ALPHAS, ALPHAS, ("vig", "beau", "var")):
            best = 0
            plain = [""] * N
            primer = [0] * length
            for start in range(N - 1, N - length - 1, -1):
                indices = range(start, -1, -length)
                best_chain = -1
                for initial in range(26):
                    shift = initial
                    values = []
                    for i in indices:
                        c = text.index(K4_CIPHERTEXT[i])
                        v = {"vig": c-shift, "beau": shift-c, "var": c+shift}[mode]
                        values.append(text[v % 26])
                        shift = feedback.index(values[-1])
                    score = sum(CRIB_CHARS.get(i) == ch for i, ch in zip(indices, values))
                    if score > best_chain:
                        best_chain = score
                        for i,ch in zip(indices, values):
                            plain[i] = ch
                        primer[N - 1 - start] = initial
                best += best_chain
            maxima.append(best)
            if best == 24:
                feasible += 1
                for i, ch in enumerate(plain):
                    shift = feedback.index(plain[i+length]) if i+length<N else primer[N-1-i]
                    p = text.index(ch)
                    assert text[{"vig": p+shift,"beau":shift-p,"var":p-shift}[mode] % 26] == K4_CIPHERTEXT[i]
                if witness is None:
                    witness = {"text_alphabet":text, "feedback_alphabet":feedback, "mode":mode,
                               "primer_in_read_order":"".join(feedback[x] for x in primer)}
        rows.append({"length":length, "distinct_crib_residues":len({i%length for i in CRIB_CHARS}),
                     "max_crib":max(maxima), "feasible_labels":feasible, "example":witness})
    return rows


def sum_graph(p1, p2, weights):
    adjacency = [[] for _ in range(p1+p2)]
    for i,w in zip(CRIB_CHARS,weights):
        a,b = i%p1,p1+i%p2
        adjacency[a].append((b,w))
        adjacency[b].append((a,w))
    values = {}
    components = 0
    for root, edges in enumerate(adjacency):
        if not edges or root in values:
            continue
        components += 1
        values[root] = 0
        stack = [root]
        while stack:
            a = stack.pop()
            for b,w in adjacency[a]:
                required = (w-values[a])%26
                if b in values and values[b] != required:
                    return False, None
                if b not in values:
                    values[b] = required
                    stack.append(b)
    return True, len(weights) - len(values) + components


def h101():
    counts = {"labels":0,"feasible":0,"feasible_without_cycles":0,"examples_with_cycles":[]}
    for p1 in range(2,18):
        for p2 in range(p1+1,19):
            for alpha,mode in product(ALPHAS, ("vig","beau","var")):
                weights = []
                for i,ch in CRIB_CHARS.items():
                    c,p = alpha.index(K4_CIPHERTEXT[i]),alpha.index(ch)
                    weights.append({"vig":c-p,"beau":c+p,"var":p-c}[mode]%26)
                ok,cycles = sum_graph(p1,p2,weights)
                counts["labels"] += 1
                if ok:
                    counts["feasible"] += 1
                    if cycles == 0:
                        counts["feasible_without_cycles"] += 1
                    else:
                        counts["examples_with_cycles"].append((p1,p2,alpha,mode,cycles))
    return counts


def block_witness(width, period, alpha, sign, outer, cipher=K4_CIPHERTEXT, cribs=CRIB_CHARS):
    # Assign distinct destinations to the known offsets within each full block.
    # The last partial block of K4 contains no cribs at these widths.
    assert max(cribs) < (len(cipher)//width)*width
    choices = []
    for s in range(width):
        known = [i for i in cribs if i%width==s]
        if not known:
            continue
        options = []
        for d in range(width):
            key = {}
            for i in known:
                j = i-s+d
                v = (alpha.index(cipher[j])-sign*alpha.index(cribs[i]))%26
                k = (j if outer else i)%period
                if k in key and key[k]!=v:
                    break
                key[k]=v
            else:
                options.append((d,key))
        choices.append(options)
    choices.sort(key=len)

    def assign(level, used, key):
        if level==len(choices):
            return True
        for d,extra in choices[level]:
            if d not in used and all(key.get(k,v)==v for k,v in extra.items()):
                if assign(level+1,used|{d},key|extra):
                    return True
        return False
    return assign(0,set(),{})


def h100():
    rng = np.random.default_rng(4051)
    controls = 0
    for sign, outer in product((1,-1),(False,True)):
        alpha = KRYPTOS_ALPHABET
        perm = rng.permutation(11)
        shifts = rng.integers(26,size=7)
        plain = rng.choice(list(alpha), size=N)
        cipher = [""]*N
        for i, ch in enumerate(plain):
            j = i//11*11+perm[i%11] if i//11<N//11 else i
            cipher[j] = alpha[(sign*alpha.index(ch)+shifts[(j if outer else i)%7])%26]
        assert block_witness(11,7,alpha,sign,outer,cipher,{i:plain[i] for i in CRIB_CHARS})
        controls += 1
    settings = list(product(range(2,15),range(1,13),ALPHAS,(1,-1),(False,True)))
    return {"positive_controls":controls,"canonical":len(settings),
            "feasible":sum(block_witness(*s) for s in settings)}


def lag_nine():
    seed, batches, size = 901207, 100, 1000
    rng = np.random.default_rng(seed)
    lookups = [np.array([a.index(c) for c in STD_ALPHABET]) for a in ALPHAS]
    sample = np.array([STD_ALPHABET.index(c) for c in K4_CIPHERTEXT])

    def statistics(inputs):
        sums = []
        for lookup in lookups:
            v = lookup[inputs]
            d = abs(v[:,9:]-v[:,:-9])
            d = np.minimum(d,26-d)
            sums.append(np.lib.stride_tricks.sliding_window_view(d,4,axis=1).sum(axis=-1))
        both = np.minimum(*sums)
        return both[:,21],both.min(axis=1)

    local, global_min = (int(x[0]) for x in statistics(sample[None,:]))
    counts = np.zeros(3,dtype=int)
    for _ in range(batches):
        shuffled = rng.permuted(np.broadcast_to(sample,(size,N)),axis=1)
        here, anywhere = statistics(shuffled)
        counts += [sum(here<=local),sum(anywhere<=local),sum(anywhere<=global_min)]
    return {"seed":seed,"shuffles":batches*size,"observed_east":local,"observed_best_anywhere":global_min,
            "num_offsets":N-9-4+1,"tail_counts":counts.tolist(),
            "p_plus_one_fixed_east_anywhere_as_good_as_east_anywhere_as_good_as_best":
            ((counts+1)/(batches*size+1)).tolist()}


def corpus_and_frequency():
    root = Path(__file__).resolve().parent
    corpus = json.loads((root / "pd_corpus_rk/results.json").read_bytes())
    counts = sorted(Counter(K4_CIPHERTEXT).values(), reverse=True)
    books = corpus["books"]
    subset = [b for b in books if b["tier1"]]
    direct = sum(b["cleaned_chars"]-N+1 for b in books)*12
    routes = sum(b["cleaned_chars"]-N+1 for b in subset)*552
    assert direct == corpus["scan_results"]["direct_total_evaluations"]
    assert routes == corpus["scan_results"]["routes_552_tier1"]["total_route_evaluations"]
    return {"top_eight_counts":counts[:8], "k4_top_eight_sum":sum(counts[:8]),
            "direct_books":len(books), "direct_evaluations":direct,
            "route_books":len(subset), "route_evaluations":routes}


if __name__ == "__main__":
    result = {"h94_reverse_plaintext":reverse_autokey(),"h100":h100(),"h101_no_trans":h101(),
              "east":lag_nine(),"frequency_and_corpus":corpus_and_frequency()}
    Path(__file__).with_name("parallel_wave_audit_results.json").write_text(json.dumps(result,indent=2)+"\n")
