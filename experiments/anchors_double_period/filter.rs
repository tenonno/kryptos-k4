// H192　公開対応の各連結成分で許される起点から、偶奇の矛盾しない組だけを数える。
use std::io::{self,Read};

type Cell = (usize,usize,usize); // 暗号文の位置、内側・外側の鍵の位置

struct Stage {
    index: usize,
    local: Vec<u64>,
    linked: Vec<(usize,Vec<u64>)>,
}

#[inline]
fn valid(bits:u64) -> bool {
    let lo = bits as u32;
    let hi = (bits>>32) as u32;
    (lo & hi)==0 && lo.count_ones()<=13 && hi.count_ones()<=13
}

struct Cipher<'a> {
    code:&'a [usize], tables:&'a [usize], node: Vec<usize>, maps:Vec<Vec<usize>>,
}

impl Cipher<'_> {
    #[inline]
    fn plain(&self,(i,u,v):Cell, ix:usize, iy:usize) -> usize {
        let inner=self.maps[u][ix];
        let outer=self.maps[v][iy];
        let middle=self.tables[676+self.code[i]*26+outer];
        self.tables[middle*26+inner]
    }
    #[inline]
    fn requirement(&self,cell:Cell,x:usize,y:usize) -> u64 {
        let pt=self.plain(cell,x,y);
        1u64 << (pt + 32*((self.code[cell.0]+cell.0+1)%2))
    }

    fn stages(&self,variables:usize,unknown:&[Cell]) -> Vec<Stage> {
        let mut remaining=vec![true;variables];
        let mut sizes=vec![0;variables];
        for (n,&v) in self.node.iter().enumerate() {
            sizes[v]=self.maps[n].len();
        }
        let mut edges=vec![vec![Vec::new();variables];variables];
        for &cell in unknown {
            let a=self.node[cell.1];
            let b=self.node[cell.2];
            edges[a][b].push(cell);
            if a!=b {edges[b][a].push(cell);}
        }
        let mut stages=Vec::new();
        for _ in 0..variables {
            // 既に両端が決まる条件を優先。未使用の鍵位置も26値を全て試す。
            let v=(0..variables).filter(|&k|remaining[k]).max_by_key(|&k|{
                let open:usize=(0..variables).filter(|&j|j==k || !remaining[j])
                    .map(|j|edges[k][j].len()).sum();
                let future:usize=(0..variables).filter(|&j|j!=k && remaining[j])
                    .map(|j|edges[k][j].len()).sum();
                (sizes[k]==1,open*32+future.min(25)+((26-sizes[k])*2))
            }).unwrap();
            let width=sizes[v];
            let mut local=vec![0u64;width];
            for &cell in &edges[v][v] {
                for x in 0..width {local[x] |= self.requirement(cell,x,x);}
            }
            let mut linked=Vec::new();
            for j in 0..variables {
                if remaining[j] || edges[v][j].is_empty(){continue;}
                let mut marks=vec![0u64;width*sizes[j]];
                for &cell in &edges[v][j] {
                    for before in 0..sizes[j] {
                        for x in 0..width {
                            marks[before*width+x] |= if self.node[cell.1]==v {
                                self.requirement(cell,x,before)
                            } else {self.requirement(cell,before,x)};
                        }
                    }
                }
                linked.push((j,marks));
            }
            stages.push(Stage{index:v,local,linked});
            remaining[v]=false;
        }
        stages
    }
}

struct Run<'a> {
    cipher:Cipher<'a>, stages:Vec<Stage>, targets:Vec<Cell>, chosen:Vec<usize>,
    count:u64, probes:u64, limit:u64, covered:Vec<u32>, proofs:Vec<String>,
}

impl Run<'_> {
    fn visit(&mut self,depth:usize,seen:u64)->bool {
        if depth==self.stages.len(){
            self.count+=1;
            let mut new=false;
            for (k,&item) in self.targets.iter().enumerate() {
                let c=&self.cipher;
                let value=c.plain(item,self.chosen[c.node[item.1]],self.chosen[c.node[item.2]]);
                let mark=1u32<<value;
                if self.covered[k]&mark==0 {
                    new=true;
                    self.covered[k] |= mark;
                }
            }
            if new {
                self.proofs.push(self.chosen.iter().map(|&j|(b'A'+j as u8) as char).collect());
            }
            return true;
        }
        let width=self.stages[depth].local.len();
        for value in 0..width {
            if self.probes>=self.limit{return false;}
            self.probes+=1;
            let stage=&self.stages[depth];
            let mut bits=seen|stage.local[value];
            for (j,marks) in &stage.linked {
                bits|=marks[self.chosen[*j]*width+value];
            }
            if valid(bits) {
                self.chosen[stage.index]=value;
                if !self.visit(depth+1,bits){return false;}
            }
        }
        true
    }
}

fn decode(s:&str)->Vec<usize> {
    s.bytes().map(|b|(b-b'A') as usize).collect()
}

fn main(){
    let mut data=String::new();
    io::stdin().read_to_string(&mut data).unwrap();
    let mut words=data.split_ascii_whitespace();
    macro_rules! next {() => {words.next().unwrap().parse::<usize>().unwrap()};}
    let code=decode(words.next().unwrap());
    let known=words.next().unwrap().as_bytes();
    let target:Vec<usize>=(0..next!()).map(|_|next!()).collect();
    let single=next!() as u64;
    let mut budget=next!() as u64;
    let tables:Vec<Vec<usize>>=(0..8).map(|_|decode(words.next().unwrap())).collect();
    let mut initial=0u64;
    for (i,&ch) in known.iter().enumerate() {
        if ch!=b'-' {
            initial |= 1u64<<((ch-b'A') as usize+32*((code[i]+i+1)%2));
        }
    }
    assert!(valid(initial));
    while let Some(config)=words.next() {
        let idx:usize=config.parse().unwrap();
        let (p,q,n)=(next!(),next!(),next!());
        let mut node=Vec::new();
        let mut maps=Vec::new();
        for _ in 0..p+q {
            node.push(next!());
            maps.push(decode(words.next().unwrap()));
        }
        if budget==0 {
            println!("0 0 0");
            continue;
        }
        let c=Cipher{code:&code,tables:&tables[idx],node,maps};
        let at=|i:usize|(i,i%p,p+i%q);
        let unknown:Vec<Cell>=(0..code.len()).filter(|&i|known[i]==b'-').map(at).collect();
        let stages=c.stages(n,&unknown);
        let mut run=Run{cipher:c,stages,targets:target.iter().copied().map(at).collect(),
            chosen:vec![0;n],count:0,probes:0,limit:single.min(budget),
            covered:vec![0;target.len()],proofs:Vec::new()};
        let done=run.visit(0,initial);
        budget-=run.probes;
        println!("{} {} {} {}",done as u8,run.probes,run.count,run.proofs.join(" "));
    }
}
