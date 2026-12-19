// H266。平文生成にH264 draw.rsの型・後向き計算を利用する。
// 出力用の乱数は独立に進め、H264の平文字列との一致を保つ。
type Word = [usize; N];
type Board = [[u32; D]; D];
type Profile = [[u32; A]; 4];

struct Stream(u64);
impl Stream {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    fn index<const B: u64>(&mut self) -> usize {
        loop {
            let x = self.next() as u128 * B as u128;
            if (x as u64) >= B.wrapping_neg() % B {
                return (x >> 64) as usize;
            }
        }
    }
}
struct Table {
    input: [u32; 676],
    marked: [u32; 676],
    image: [usize; 676],
    reverse: [u32; 676],
}
impl Table {
    fn new() -> Self {
        Self {
            input: [0; 676],
            marked: [0; 676],
            image: [0; 676],
            reverse: [0; 676],
        }
    }
    fn encode(
        &mut self,
        s: usize,
        stamp: u32,
        plain: &Word,
        bits: &Word,
        code: &mut Word,
        rng: &mut Stream,
    ) -> [usize; 2] {
        let mut count = [0; 2];
        for i in (s..N - 1).step_by(2) {
            let x = A * plain[i] + plain[i + 1];
            if self.input[x] != stamp {
                self.input[x] = stamp;
                count[s] += 1;
                // 各刻字偶奇に合う169対から抽出、既出対ならやり直す。
                let fixed = A * bits[i] + bits[i + 1];
                loop {
                    let v = rng.index::<169>();
                    let y = fixed + 2 * (A * (v / H) + v % H);
                    if self.marked[y] != stamp {
                        self.marked[y] = stamp;
                        self.image[x] = y;
                        break;
                    }
                }
            }
            let value = self.image[x];
            code[i] = value / A;
            code[i + 1] = value % A;
        }
        let extra = if s == 0 { N - 1 } else { 0 };
        code[extra] = bits[extra] + 2 * rng.index::<13>();
        for i in (1 - s..N - 1).step_by(2) {
            let cell = &mut self.reverse[A * code[i] + code[i + 1]];
            count[1 - s] += usize::from(*cell != stamp);
            *cell = stamp;
        }
        count
    }
}

fn main() {
    let mut source = String::new();
    io::stdin().read_to_string(&mut source).unwrap();
    let mut data = source.split_whitespace();
    let samples: u32 = data.next().unwrap().parse().unwrap();
    let mut rng = Rng(data.next().unwrap().parse().unwrap());
    let seed: u64 = data.next().unwrap().parse().unwrap();
    let mut output = [Stream(seed), Stream(seed ^ 0x72be1f600001b4a5)];
    let mut baseline = Stream(seed ^ 0xfda093215615e8b1);
    let count: usize = data.next().unwrap().parse().unwrap();
    let q: Word = std::array::from_fn(|_| data.next().unwrap().parse().unwrap());
    let fixed: Word = std::array::from_fn(|_| data.next().unwrap().parse().unwrap());
    let bits: Word = std::array::from_fn(|i| q[i] ^ (1 - i % 2));
    let model: Model =
        std::array::from_fn(|_| std::array::from_fn(|_| data.next().unwrap().parse().unwrap()));
    let mut cdf = Vec::new();
    let mut parts = Vec::<Labels>::new();
    let mut total = 0.;
    for _ in 0..count {
        let labels = std::array::from_fn(|_| data.next().unwrap().parse().unwrap());
        total += backward(&q, &fixed, &labels, &model, false).0;
        cdf.push(total);
        parts.push(labels);
    }
    let mut draws = vec![0u32; count];
    for _ in 0..samples {
        let u = rng.uniform() * total;
        draws[cdf.partition_point(|&x| x <= u).min(count - 1)] += 1;
    }
    let targets: Vec<usize> = data.map(|t| t.parse().unwrap()).collect();
    // 0,1 は各方式の両種類数、2 は独立一様、3 は両方式とも同じ組。
    // 4 は各方式の自分側のみ。5,6 は一方の両種類数と他方の自分側が一致。
    let mut matrices: [Board; 7] = [[[0; D]; D]; 7];
    let mut letters: [Vec<Profile>; 2] = std::array::from_fn(|_| vec![[[0; A]; 4]; D * D]);
    let mut null_seen = [[0_u32; 676]; 2];
    let mut resolver = Table::new();
    let mut stamp = 0u32;
    let mut text = fixed;
    let mut encrypted = [[0; N]; 2];
    for (id, &n) in draws.iter().enumerate() {
        if n == 0 {
            continue;
        }
        let path = backward(&q, &fixed, &parts[id], &model, true).1;
        for _ in 0..n {
            stamp += 1;
            let mut prev = A;
            for step in &path {
                if step.restart {
                    prev = A;
                }
                let u = rng.uniform();
                let j = step.cut[prev]
                    .iter()
                    .map(|&x| usize::from(x <= u))
                    .sum::<usize>();
                prev = step.letters[j];
                text[step.pos] = prev;
            }
            let mut d = [[0; 2]; 2];
            let states = [output[0].0, output[1].0];
            for s in 0..2 {
                d[s] = resolver.encode(
                    s,
                    2 * stamp + s as u32,
                    &text,
                    &bits,
                    &mut encrypted[s],
                    &mut output[s],
                );
                let [x, y] = d[s];
                matrices[s][x][y] += 1;
                let cell = &mut letters[s][x * D + y];
                for j in 0..4 {
                    cell[j][text[TARGET + j]] += 1;
                }
            }
            if d[0] == d[1] {
                matrices[3][d[0][0]][d[0][1]] += 1;
            }
            matrices[4][d[0][0]][d[1][1]] += 1;
            for s in 0..2 {
                if d[0][1 - s] == d[1][1 - s] {
                    matrices[5 + s][d[s][0]][d[s][1]] += 1;
                }
            }
            let mut null = [0usize; 2];
            let mut left = 2 * baseline.index::<13>() + bits[0];
            for (i, &b) in bits.iter().enumerate().skip(1) {
                let right = 2 * baseline.index::<13>() + b;
                let s = (i - 1) % 2;
                let old = &mut null_seen[s][A * left + right];
                null[s] += usize::from(*old != stamp);
                *old = stamp;
                left = right;
            }
            matrices[2][null[0]][null[1]] += 1;
            if stamp == 1 || stamp == samples / 2 || stamp == samples {
                println!("{:?}", (parts[id], text, encrypted, states));
            }
        }
    }
    assert_eq!(samples, stamp);
    println!("{:?}", draws);
    println!("{:?}", matrices);
    for side in letters {
        for &which in &targets {
            if which < D * D {
                println!("{:?}", side[which]);
            } else {
                let k = which - D * D;
                let mut sum = [[0; A]; 4];
                for j in 0..D {
                    let v = if k < D { k * D + j } else { j * D + (k - D) };
                    for i in 0..4 {
                        for x in 0..A {
                            sum[i][x] += side[v][i][x];
                        }
                    }
                }
                println!("{:?}", sum);
            }
        }
    }
}
