//! 求めた行を暗号化方向にだけ読み、全ての成功について97位置の条件を再検算。
pub fn valid(code: &[u8], key: &[u8], pins: &[u8], starts: usize, out: &[u8]) -> bool {
    let plain = &out[..97];
    let table = &out[97..];
    let mut already = [0u32; 26];
    for row in table.chunks_exact(26) {
        let mut visited = 0u32;
        for (i, &y) in row.iter().enumerate() {
            if y >= 26 {
                return false;
            }
            let m = 1u32 << y;
            if (visited | already[i]) & m != 0 {
                return false;
            }
            already[i] |= m;
            visited |= m;
        }
    }
    let mut tags = [255_u8; 26];
    for i in 0..97 {
        let p = plain[i];
        if p >= 26 || (pins[i] < 26 && p != pins[i]) || pins[i] == 128 + p {
            return false;
        }
        let y = table[key[i % key.len()] as usize * 26 + p as usize];
        if y != code[i] {
            return false;
        }
        let bit = ((i + y as usize + 1) % 2) as u8;
        let t = &mut tags[p as usize];
        if *t != 255 && *t != bit {
            return false;
        }
        *t = bit;
    }
    for color in [0, 1] {
        if tags.iter().filter(|&&x| x == color).count() > 13 {
            return false;
        }
    }
    for s in 0..2 {
        if starts & (1 << s) == 0 {
            continue;
        }
        let mut map = [u16::MAX; 676];
        let mut taken = [false; 676];
        for i in (s..96).step_by(2) {
            let p = 26 * plain[i] as usize + plain[i + 1] as usize;
            let c = 26 * code[i] as usize + code[i + 1] as usize;
            if map[p] == u16::MAX {
                if taken[c] {
                    return false;
                }
                map[p] = c as u16;
                taken[c] = true;
            } else if map[p] as usize != c {
                return false;
            }
        }
    }
    true
}
