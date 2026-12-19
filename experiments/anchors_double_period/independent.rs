// H192 再計算。平文字と刻字の間に置ける中間文字から、直接に鍵の対応を作る。
use std::io::{self,Read};
use std::fmt::Write as _;
const FREE:u8=255;

fn number(a:&[u8],x:u8)->usize {
    a.iter().position(|&c|c==x).unwrap()
}

struct Case {
    hidden:Vec<usize>,ct:Vec<usize>,masks:[u32;2],wanted:Vec<usize>,
    exposed:Vec<(usize,[usize;26],[usize;26])>,decrypt:Vec<usize>,
}

fn configure(std:&[u8],kry:&[u8],mode:usize,code:&[u8],mask:&[u8],wanted:&[usize])->Case {
    let (a,b)=if mode<4 {(std,kry)} else {(kry,std)};
    let first=if mode%4>=2 {25} else {1};
    let second=if mode%2==1 {25} else {1};
    let ct:Vec<usize>=code.iter().map(|&c|number(std,c)).collect();
    let mut exposed=Vec::new();
    let mut hidden=Vec::new();
    let mut masks=[0u32;2];
    for (i,&pt) in mask.iter().enumerate(){
        if pt==b'-'{hidden.push(i);continue;}
        masks[(i+ct[i]+1)%2] |= 1<<number(std,pt);
        let mut left=[0;26];
        let mut right=[0;26];
        for &middle in std {
            let x=(number(a,middle)+26-first*number(a,pt)%26)%26;
            let y=(number(b,code[i])+26-second*number(b,middle)%26)%26;
            left[x]=y;right[y]=x;
        }
        exposed.push((i,left,right));
    }
    let mut decrypt=vec![usize::MAX;26*676];
    for (x,&c) in std.iter().enumerate(){
        for k in 0..26 {
            let t=a[(first*number(a,c)+k)%26];
            for h in 0..26 {
                let end=b[(second*number(b,t)+h)%26];
                let j=number(std,end)*676+k*26+h;
                assert_eq!(decrypt[j],usize::MAX);
                decrypt[j]=x;
            }
        }
    }
    Case{hidden,ct,masks,wanted:wanted.to_vec(),exposed,decrypt}
}

struct Part {
    nodes:Vec<usize>, choices:Vec<[u8;52]>, tests:Vec<usize>,
}

fn build(data:&Case,p:usize,q:usize)->Vec<Part>{
    let mut adj=vec![Vec::new();p+q];
    for (i,forward,reverse) in &data.exposed {
        let u=i%p;let v=p+i%q;
        adj[u].push((v,forward));adj[v].push((u,reverse));
    }
    let mut parts=Vec::new();
    let mut used=[false;52];
    for root in (0..p+q).rev(){
        if used[root]{continue;}
        let mut nodes=vec![root];
        used[root]=true;
        let mut j=0;
        while j<nodes.len(){
            for &(other,_) in &adj[nodes[j]]{
                if !used[other]{used[other]=true;nodes.push(other);}
            }
            j+=1;
        }
        let mut choices=Vec::new();
        'choice:for value in 0..26 {
            let mut assign=[FREE;52];
            assign[root]=value;
            for &u in &nodes {
                assert!(assign[u]!=FREE);
                for &(v,transform) in &adj[u]{
                    let y=transform[assign[u] as usize] as u8;
                    if assign[v]!=FREE && assign[v]!=y {continue 'choice;}
                    assign[v]=y;
                }
            }
            choices.push(assign);
        }
        if choices.is_empty(){return Vec::new();}
        parts.push(Part{nodes,choices,tests:Vec::new()});
    }
    parts
}

fn order(mut todo:Vec<Part>,data:&Case,p:usize,q:usize)->Vec<Part>{
    let mut selected=Vec::new();
    let mut hits=[false;52];
    let mut unknown=data.hidden.clone();
    while !todo.is_empty() {
        let mut best=None;
        for (idx,part) in todo.iter().enumerate(){
            let mut now=hits;
            for &x in &part.nodes {now[x]=true;}
            let n=unknown.iter().filter(|&&i|now[i%p]&&now[p+i%q]).count();
            let score=(n*8+26-part.choices.len(),part.nodes.len(),idx);
            if best.is_none() || Some(score)>best {best=Some(score);}
        }
        let mut chosen=todo.swap_remove(best.unwrap().2);
        for &x in &chosen.nodes {hits[x]=true;}
        unknown.retain(|&i|{
            if hits[i%p]&&hits[p+i%q]{chosen.tests.push(i);false} else {true}
        });
        selected.push(chosen);
    }
    assert!(unknown.is_empty());
    selected
}

struct Output {count:u64, support:Vec<u32>, keys:Vec<String>, save:bool}

fn visit(data:&Case,p:usize,q:usize,blocks:&[Part],shifts:&mut [u8;52],tags:[u32;2],out:&mut Output) {
    let read=|i:usize,key:&[u8;52]|data.decrypt[data.ct[i]*676+key[i%p] as usize*26+key[p+i%q] as usize];
    if blocks.is_empty(){
        out.count+=1;
        for (t,&i) in data.wanted.iter().enumerate() {
            out.support[t] |= 1<<read(i,shifts);
        }
        if out.save {
            out.keys.push(shifts[..p+q].iter().map(|&x|(x+b'A') as char).collect());
        }
        return;
    }
    let block=&blocks[0];
    'candidate:for values in &block.choices{
        for &u in &block.nodes {shifts[u]=values[u];}
        let mut seen=tags;
        for &i in &block.tests{
            let pt=read(i,shifts);
            let bit=(data.ct[i]+i+1)%2;
            if seen[1-bit] & (1<<pt)!=0 {continue 'candidate;}
            seen[bit] |= 1<<pt;
            if seen[bit].count_ones()>13 {continue 'candidate;}
        }
        visit(data,p,q,&blocks[1..],shifts,seen,out);
    }
}

fn main(){
    let mut text=String::new();
    io::stdin().read_to_string(&mut text).unwrap();
    let mut w=text.split_whitespace();
    let std=w.next().unwrap().as_bytes();
    let kry=w.next().unwrap().as_bytes();
    let ct=w.next().unwrap().as_bytes();
    let mask=w.next().unwrap().as_bytes();
    let bound:usize=w.next().unwrap().parse().unwrap();
    let save=w.next().unwrap()=="1";
    let wanted:Vec<usize>=w.map(|s|s.parse().unwrap()).collect();
    let mut records=String::new();
    for mode in 0..8 {
        let data=configure(std,kry,mode,ct,mask,&wanted);
        for p in 2..=26 {
            for q in 2..=26 {
                if bound==19 && p+q>19 {continue;}
                let parts=build(&data,p,q);
                if parts.is_empty(){continue;}
                let factors=parts.iter().map(|r|r.choices.len().to_string()).collect::<Vec<_>>().join(",");
                let mut out=Output{count:0,support:vec![0;wanted.len()],keys:Vec::new(),
                                   save:save && (p+q==36)};
                if p+q<=bound {
                    let sorted=order(parts,&data,p,q);
                    visit(&data,p,q,&sorted,&mut [FREE;52],data.masks,&mut out);
                }
                write!(&mut records,"{}_{}_{} {} {}",p,q,mode,factors,out.count).unwrap();
                if out.count>0 {
                    for mask in out.support {write!(&mut records," {}",mask).unwrap();}
                    for key in out.keys {write!(&mut records," {}",key).unwrap();}
                }
                records.push('\n');
            }
        }
    }
    print!("{}",records);
}
