// Independent pilot. From repository root run node extension/experiments/holdem_pilot.cjs
const fs = require('node:fs');
const path = require('node:path');
const ext = path.resolve(__dirname, '..');
const week5 = path.resolve(ext, '..', 'results', 'holdem');
const { inflateRawSync } = require('node:zlib');
const text = console.log;
const cache = {};
function store(k,v){cache[k]=v}
function load(k){return cache[k] ?? fs.readFileSync(path.join(week5,k))}
// The archived arrays are little-endian NumPy v1 files with 128-byte headers.
const unpack = ()=>{
let read=x=>Array.from(x),inflate=a=>inflateRawSync(Uint8Array.from(a)),out={}
function np(raw,key){let header=String.fromCharCode(...raw.slice(0,128)),data=Uint8Array.from(raw.slice(128));text([key,header.slice(10,85),data.length]);out[key]=Array.from(new (header.includes('f8')?Float64Array:header.includes('f4')?Float32Array:Int8Array)(data.buffer))}
for(let fname of ['pool_train.npz','abstraction.npz']){let a=read(load(fname)),p=0,u=i=>a[p+i]+256*a[p+i+1],l=i=>u(i)+65536*u(i+2);while(l(0)==0x04034b50){let name=String.fromCharCode(...a.slice(p+30,p+30+u(26))),n=l(18)==4294967295?l(30+u(26)+12):l(18),off=p+30+u(26)+u(28),data=a.slice(off,off+n);np(u(8)?inflate(data):data,name.split('.')[0]);p=off+n}}
np(read(load('dcfr.npy')),'dcfr');store("dataArrays",out)
}
unpack();
let {cards,equity,outcome,class_eq,edges,dcfr}=load('dataArrays'),nodes=[],seed=42;
function rand(){seed=(Math.imul(1664525,seed)+1013904223)>>>0;return seed/4294967296}
function bucket(s,e){let b=0;while(b<9&&e>=edges[9*s+b])b++;return b}
function dec(p,s,x,y,a){let n={p,s,c:[x,y],a,i:nodes.length,k:[]};nodes.push(n);return n}
function post(s,v){if(s==4)return {show:v};let w=v+[0,2,4,4][s],n=dec(1,s,v,v,[1,2]),m=dec(0,s,v,v,[1,2]);m.k.push(post(s+1,v));let l=dec(1,s,w,v,[0,1]);l.k=[{fold:v},post(s+1,w)];m.k.push(l);let r=dec(0,s,v,w,[0,1]);r.k=[{fold:-v},post(s+1,w)];n.k=[m,r];return n}
let root=dec(0,0,1,2,[0,1,2]),bb=dec(1,0,2,2,[1,2]);bb.k.push(post(1,2));let sb=dec(0,0,2,4,[0,1]);sb.k=[{fold:-2},post(1,4)];bb.k.push(sb);let rr=dec(1,0,4,2,[0,1]);rr.k=[{fold:2},post(1,4)];root.k=[{fold:-1},bb,rr]
function validate(tab){for(let n of nodes)for(let b=0;b<10;b++){let p=tab.slice(30*n.i+3*b,30*n.i+3*b+3);if(p.some((x,a)=>!Number.isFinite(x)||x<0||(!n.a.includes(a)&&x))||Math.abs(p.reduce((a,b)=>a+b)-1)>1e-6)throw Error(n.i)}}
validate(dcfr)
function score(h){
let counts=Array(13).fill(0),masks=[0,0,0,0],mask=0;
for(let c of h){let r=c>>2;counts[r]++;mask|=1<<r;masks[c&3]|=1<<r}
function straight(m){let a=m&(m>>1)&(m>>2)&(m>>3)&(m>>4);return a?35-Math.clz32(a):(m&4111)==4111?3:-1}
let q=-1,t=-1,p=-1,f=0,k=0,l=0;
for(let i=12;i>=0;i--){if(counts[i]==4)q=i;else if(counts[i]>=3&&t<0)t=i;else if(counts[i]>=2){if(p<0)p=i;else if(!f)f=i+1}}
for(let m of masks){let a=straight(m);if(a>=0)return 8e6+a}
function top(m,n){let v=0;while(n--){let r=31-Math.clz32(m);v=v*13+r;m^=1<<r}return v}
if(q>=0)return 7e6+q*13+top(mask^(1<<q),1);
if(t>=0&&p>=0)return 6e6+t*13+p;
for(let m of masks){let a=m;for(let j=0;j<4;j++)a&=a-1;if(a)return 5e6+top(m,5)}
let a=straight(mask);if(a>=0)return 4e6+a;
if(t>=0)return 3e6+t*169+top(mask^(1<<t),2);
if(f)return 2e6+p*169+(f-1)*13+top(mask^(1<<p)^(1<<(f-1)),1);
if(p>=0)return 1e6+p*2197+top(mask^(1<<p),3);
return top(mask,5)}
function sign(h,o,b){return Math.sign(score(h.concat(b))-score(o.concat(b)))}

for(let i=0;i<24000;i++){
  const d=cards.slice(9*i,9*i+9);
  if(sign(d.slice(0,2),d.slice(2,4),d.slice(4))!==outcome[i]) throw Error('Deal '+i);
}
console.log('Verified 24000 showdown labels');
let H=32,F=178,arr=(n,f)=>Array.from({length:n},(_,i)=>f(i)),bins=equity.map((e,i)=>bucket(i%4,e)),features=arr(1600,i=>{let n=nodes[Math.floor(i/10)],b=i%10;return [[n.i,1],[160+n.s,1],[164,n.p],[165,n.c[0]/14],[166,n.c[1]/14],[167+b,1],[177,b/9]]})
let sigma=nodes.flatMap(n=>arr(10,()=>[0,1,2].map(a=>n.a.includes(a)?1/n.a.length:0)).flat())
function net(buf,steps,policy){
let size=(F+1)*H+(H+1)*H+(H+1)*3,W=Float64Array.from(arr(size,()=>0.3*(rand()-.5))),M=new Float64Array(size),V=M.slice(),g=M.slice(),l=(F+1)*H,o=l+(H+1)*H,X=new Float64Array(H),Y=X.slice(),Z=new Float64Array(3)
function forward(i){
let n=nodes[Math.floor(i/10)]
for(let j=0;j<H;j++){let v=W[F*H+j];for(let [k,x] of features[i])v+=W[k*H+j]*x;X[j]=Math.max(0,v)}
for(let j=0;j<H;j++){let v=W[l+H*H+j];for(let k=0;k<H;k++)v+=W[l+k*H+j]*X[k];Y[j]=Math.max(0,v)}
Z.fill(0);for(let a of n.a){let v=W[o+H*3+a];for(let k=0;k<H;k++)v+=W[o+k*3+a]*Y[k];Z[a]=policy?Math.exp(v):v}
if(policy){let s=Z[0]+Z[1]+Z[2];for(let a of n.a)Z[a]/=s}}
for(let t=1;t<=steps;t++){g.fill(0);let sum=0
for(let m=0;m<64;m++){let [i,w,y]=buf[Math.floor(rand()*buf.length)];sum+=w;forward(i);let n=nodes[Math.floor(i/10)],err=0
for(let a of n.a)err+=Z[a]*(Z[a]-y[a])
for(let a of n.a)Z[a]=2*w*(policy?Z[a]*(Z[a]-y[a]-err):Z[a]-y[a])
for(let a of n.a)g[o+H*3+a]+=Z[a]
for(let j=0;j<H;j++){let d=0;for(let a of n.a){g[o+3*j+a]+=Z[a]*Y[j];d+=Z[a]*W[o+3*j+a]}if(Y[j]<=0)d=0;g[l+H*H+j]+=d;Y[j]=d;for(let k=0;k<H;k++)g[l+k*H+j]+=X[k]*d}
for(let k=0;k<H;k++)if(X[k]>0){let d=0;for(let j=0;j<H;j++)d+=W[l+k*H+j]*Y[j];g[F*H+k]+=d;for(let [j,x] of features[i])g[j*H+k]+=x*d}}
let alpha=.003*Math.sqrt(1-.999**t)/(1-.9**t)
for(let j=0;j<size;j++){let d=g[j]/sum;M[j]=.9*M[j]+.1*d;V[j]=.999*V[j]+.001*d*d;W[j]-=alpha*M[j]/(Math.sqrt(V[j])+1e-8)}}
return arr(1600,i=>{forward(i);let v=Array.from(Z,x=>Math.max(x,0)),s=v[0]+v[1]+v[2],n=nodes[Math.floor(i/10)];return v.map((x,a)=>s?x/s:n.a.includes(a)?1/n.a.length:0)}).flat()}
let adv=[[],[]],avg=[]
function walk(n,p,t,d){if(!n.a)return (1-2*p)*(n.fold??n.show*outcome[d]);let i=n.i*10+bins[d*8+4*n.p+n.s],pi=sigma.slice(3*i,3*i+3);
if(n.p!=p){avg.push([i,t,pi]);let x=rand(),j=0;while(j<n.a.length-1&&(x-=pi[n.a[j]])>0)j++;return walk(n.k[j],p,t,d)}
let q=[0,0,0],v=0;for(let j=0;j<n.a.length;j++){let a=n.a[j];q[a]=walk(n.k[j],p,t,d);v+=q[a]*pi[a]}for(let a of n.a)q[a]=(q[a]-v)/14;adv[p].push([i,t,q]);return v}
for(let t=1;t<=10;t++)for(let p=0;p<2;p++){for(let d=0;d<250;d++)walk(root,p,t,Math.floor(rand()*24000));let v=net(adv[p],120,false);sigma=sigma.map((x,i)=>nodes[Math.floor(i/30)].p==p?v[i]:x);validate(sigma)}
let deep=net(avg,500,true);validate(deep);store("jsDeep",deep);text([adv.map(a=>a.length),avg.length,deep.slice(0,3),deep.slice(27,30)])
function draw(known,n){let a=[];while(a.length<n){let x=Math.floor(rand()*52);if(!known.includes(x)&&!a.includes(x))a.push(x)}return a}
let len=[0,3,4,5]
function prob(tab,n,h,b){let e=0;if(!n.s){let a=h[0]>>2,c=h[1]>>2,u=Math.max(a,c),v=Math.min(a,c);e=class_eq[u==v?u:(h[0]%4==h[1]%4?13:91)+u*(u-1)/2+v]}else{b=b.slice(0,len[n.s]);for(let i=0;i<12;i++){let d=draw(h.concat(b),7-b.length);e+=(1+sign(h,d.slice(0,2),b.concat(d.slice(2))))/24}}
let i=30*n.i+3*bucket(n.s,e);return tab.slice(i,i+3)}
function run(tab,N){seed=91;let deals=Array.from({length:N},()=>draw([],9)),scores=[],fallback=0,total=0,ess=0
for(let deal of deals){let row=0;for(let p of [0,1]){let n=root,history=[];while(n.a){let h=deal.slice(n.p*2,n.p*2+2),b=deal.slice(4,4+len[n.s]),j=0;
if(n.p!=p){let pi=prob(tab,n,h,b),x=rand();while(j<n.a.length-1&&(x-=pi[n.a[j]])>0)j++;history.push([n,n.a[j]])}
else{let v=n.c[1-p],u=n.c[p],r=n.a.indexOf(2),sum=0,sq=0,q=[0,0,0],prior=[0,0,0]
for(let i=0;i<24;i++){let d=draw(h.concat(b),7-b.length),o=d.slice(0,2),z=sign(h,o,b.concat(d.slice(2))),w=1;for(let [prev,a] of history)w*=prob(tab,prev,o,b)[a];let f=r<0?0:prob(tab,n.k[r],o,b)[0],values=[-u,v*z,r<0?0:f*v+(1-f)*n.k[r].c[p]*z];for(let a of n.a){q[a]+=w*values[a];prior[a]+=values[a]}sum+=w;sq+=w*w}
if(!sum){fallback++;q=prior}total++;ess+=sum?sum*sum/sq:24;for(let k=1;k<n.a.length;k++)if(q[n.a[k]]>q[n.a[j]])j=k}
n=n.k[j]}
row+=(1-2*p)*(n.fold??n.show*sign(deal.slice(0,2),deal.slice(2,4),deal.slice(4)))/2}scores.push(row)}
let mean=scores.reduce((a,b)=>a+b,0)/N,hw=98*Math.sqrt(scores.reduce((s,x)=>s+(x-mean)**2,0)/(N*(N-1)));return {scores,N,mean:mean*50,hw,total,fallback,ess:ess/total}}

const records = fs.readFileSync(path.join(ext,'results','holdem_pilot','paired_returns.csv'),'utf8').trim().split(/\r?\n/).slice(1).map(row=>row.split(',').map(Number));
for (const [name,policy] of [['dcfr',dcfr],['deep',deep]]) {
  validate(policy);
  const {scores,...stats}=run(policy,2048);
  if(records.length!==scores.length || scores.some((v,i)=>v!==records[i][name==='dcfr'?1:2])) throw Error('Pair scores differ for '+name);
  console.log(name, stats, 'All pair scores verified');
}
