"""K4の等間隔展開図を横切る直線の読み順を全角度で検査する。"""

from collections import Counter
from itertools import combinations
import json
import math
from pathlib import Path
import random

from k4.data import CRIBS, CRIB_CHARS, K4_CIPHERTEXT, STD_ALPHABET as AZ, check_cribs
from k4.sculpture_layout import CIPHER_PANEL_ROWS

HERE = Path(__file__).resolve().parent
FIRST, SECOND = sorted(CRIBS)
TRAIN = {FIRST+i: ch for i,ch in enumerate(CRIBS[FIRST])}
TEST = {SECOND+i: ch for i,ch in enumerate(CRIBS[SECOND])}


def coordinates():
    line = 24
    start = CIPHER_PANEL_ROWS[line].rindex('?') + 1
    cells = [(col,row) for row in range(line,len(CIPHER_PANEL_ROWS))
             for col in range(start if row == line else 0,len(CIPHER_PANEL_ROWS[row]))]
    assert ''.join(CIPHER_PANEL_ROWS[y][x] for x,y in cells) == K4_CIPHERTEXT
    return cells


def directions(points):
    rays = set()
    for (x,y),(u,v) in combinations(points,2):
        a,b = v-y,x-u
        g = math.gcd(a,b)
        rays.update([(a//g,b//g),(-a//g,-b//g)])
    bounds = sorted(rays,key=lambda ab: math.atan2(ab[1],ab[0]))
    orders = {}
    for j,(a,b) in enumerate(bounds):
        c,d = bounds[(j+1)%len(bounds)]
        mid = (a+c,b+d)
        def score(i):
            x,y = points[i]
            return mid[0]*x+mid[1]*y
        assert len({score(i) for i in range(len(points))}) == len(points)
        path = tuple(sorted(range(len(points)),key=score))
        orders[path] = dict(normal=mid, operation='read')
    # 独立検算。境界の方向に直交する軸で同点を辞書順に解消する。
    edge = {tuple(sorted(range(len(points)),key=lambda i:
            (a*points[i][0]+b*points[i][1], sign*(-b*points[i][0]+a*points[i][1]))))
            for a,b in bounds for sign in (-1,1)}
    assert set(orders)==edge
    direct_count = len(orders)
    for path, meta in list(orders.items()):
        inverse = tuple(sorted(range(len(path)),key=path.__getitem__))
        orders.setdefault(inverse,dict(normal=meta['normal'],operation='write'))
    return direct_count, orders


def table(ct,path,known):
    t, rev = {}, {}
    for i,p in known.items():
        c = ct[path[i]]
        if t.setdefault(c,p) != p or rev.setdefault(p,c) != c:
            return None
    return t


def encrypt(message,path,alphabet):
    ct = ['']*len(path)
    for i,slot in enumerate(path):
        ct[slot] = alphabet[AZ.index(message[i])]
    return ''.join(ct)


def evaluate(ct,orders):
    train_count = 0
    held = []
    full = []
    for path,meta in orders.items():
        t = table(ct,path,TRAIN)
        if t is None:
            continue
        train_count += 1
        predictions = {i:p for i in TEST if (p:=t.get(ct[path[i]])) is not None}
        held.append([len(predictions),sum(p==TEST[i] for i,p in predictions.items())])
        t = table(ct,path,CRIB_CHARS)
        if t is None:
            continue
        domain = t.get(ct[path[38]],''.join(p for p in AZ if p not in t.values()))
        t.update(zip([c for c in AZ if c not in t],[p for p in AZ if p not in t.values()],strict=True))
        alphabet = ''.join(sorted(t,key=t.get))
        msg = ''.join(t[ct[i]] for i in path)
        assert check_cribs(msg) == (len(CRIB_CHARS),len(CRIB_CHARS)) and encrypt(msg,path,alphabet) == ct
        full.append(dict(**meta,order_1based=[v+1 for v in path],origin='first cell in order',
                         encryption_alphabet=alphabet,plaintext=msg,position39=domain))
    return dict(train=train_count,holdout_scores=held,full=full)


def main():
    points = coordinates()
    n, orders = directions(points)
    ct = K4_CIPHERTEXT
    real = evaluate(ct,orders)
    supply, needed = Counter(ct),Counter(CRIB_CHARS.values())
    deficit = {c:[supply[c],n] for c,n in needed.items() if supply[c]<n}
    qs = [i+1 for i in range(len(ct)-1) if points[i][1]==points[i+1][1] and ct[i:i+2]=='QS']
    controls = []
    rng = random.Random(148)
    for _ in range(16):
        path = rng.choice(list(orders))
        secret = ''.join(rng.sample(AZ,len(AZ)))
        msg = ''.join(CRIB_CHARS.get(i,rng.choice(AZ)) for i in range(len(ct)))
        cipher = encrypt(msg,path,secret)
        pos = evaluate(cipher,orders)
        planted = next(r for r in pos['full'] if r['order_1based']==[v+1 for v in path])
        assert msg[38] in planted['position39']
        shuffled = ''.join(rng.sample(ct,len(ct)))
        neg = evaluate(shuffled,orders)
        controls.append(dict(cipher=cipher,planted_path_1based=[v+1 for v in path],
                             planted_alphabet=secret,planted_message=msg,
                             positive=pos,shuffled_cipher=shuffled,negative=neg))
    result = dict(direct_orders=n,total_unique_orders=len(orders),coordinate_axes='column right, row down',
                  letter_deficit=deficit,qs_starts=qs,real=real,controls=controls)
    (HERE/'results.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(n,len(orders),deficit,qs,real['train'],len(real['full']),Counter(map(tuple,real['holdout_scores'])))
    print('neg pass',sum(bool(c['negative']['full']) for c in controls))


if __name__ == '__main__':
    main()
