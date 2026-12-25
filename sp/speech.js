/* Проверка речи. Всё считается в браузере, запись никуда не отправляется.
   Маленькая модель распознавания (sherpa-onnx, zipformer 3.3M, GigaSpeech, Apache 2.0) слушает фразу
   и для каждого места, где услышала другое, сравнивает: больше похоже на нужное слово или на услышанное. */
(function(G){
const SR=16000,NB=80;let ort=null,E,D,J,TOK,base='sp/';
/* ---------- признаки: как в Kaldi, 80 полос ---------- */
const N=512,W=400,H=160,win=new Float64Array(W),mel=[];
for(let i=0;i<W;i++)win[i]=Math.pow(.5-.5*Math.cos(2*Math.PI*i/(W-1)),.85);
{const m=f=>1127*Math.log(1+f/700),lo=m(20),hi=m(SR/2-400),d=(hi-lo)/(NB+1);
 for(let b=0;b<NB;b++){const l=lo+b*d,c=l+d,r=c+d,a=[];for(let i=0;i<N/2;i++){const x=m(SR/N*i);if(x>l&&x<r)a.push([i,x<=c?(x-l)/(c-l):(r-x)/(r-c)])}mel.push(a)}}
const cs=new Float64Array(N/2),sn=new Float64Array(N/2);for(let i=0;i<N/2;i++){cs[i]=Math.cos(2*Math.PI*i/N);sn[i]=Math.sin(2*Math.PI*i/N)}
function fft(re,im){for(let i=1,j=0;i<N;i++){let b=N>>1;for(;j&b;b>>=1)j^=b;j^=b;if(i<j){let t=re[i];re[i]=re[j];re[j]=t;t=im[i];im[i]=im[j];im[j]=t}}
 for(let L=2;L<=N;L<<=1){const h=L>>1,s=N/L;for(let i=0;i<N;i+=L)for(let k=0;k<h;k++){const c=cs[k*s],q=-sn[k*s],a=i+k,b=a+h,x=re[b]*c-im[b]*q,y=re[b]*q+im[b]*c;re[b]=re[a]-x;im[b]=im[a]-y;re[a]+=x;im[a]+=y}}}
const EPS=Math.log(1.1920929e-7);
function fbank(x){const n=Math.floor((x.length+H/2)/H),out=new Float32Array(n*NB),fr=new Float64Array(W),re=new Float64Array(N),im=new Float64Array(N),L=x.length;
 for(let f=0;f<n;f++){const st=H*f+H/2-W/2;let s=0;for(let i=0;i<W;i++){let k=st+i;while(k<0||k>=L){k=k<0?-k-1:2*L-1-k}fr[i]=x[k];s+=fr[i]}s/=W;for(let i=0;i<W;i++)fr[i]-=s;
  for(let i=W-1;i>0;i--)fr[i]-=.97*fr[i-1];fr[0]-=.97*fr[0];re.fill(0);im.fill(0);for(let i=0;i<W;i++)re[i]=fr[i]*win[i];fft(re,im);
  for(let b=0;b<NB;b++){let e=0;for(const[i,w]of mel[b])e+=w*(re[i]*re[i]+im[i]*im[i]);out[f*NB+b]=e>1.1920929e-7?Math.log(e):EPS}}
 return{n,d:out}}
/* ---------- модель ---------- */
let ld=null;
function init(b,onp){if(b)base=b;return ld||(ld=(async()=>{ort=G.ort;ort.env.wasm.numThreads=1;ort.env.wasm.simd=true;ort.env.logLevel='error';if(!ort.env.wasm.wasmPaths)ort.env.wasm.wasmPaths=new URL(base,G.location?.href||'file:///').href;
 const get=async n=>{const r=await fetch(base+n);if(!r.ok)throw Error(n);const j=await r.json();return typeof j.b=='string'?Uint8Array.from(atob(j.b),c=>c.charCodeAt(0)):j};
 TOK=await get('bpe.json');onp?.(.1);const[e,d,j]=await Promise.all(['encoder.json','decoder.json','joiner.json'].map(get));onp?.(.5);
 const o={executionProviders:['wasm']};E=await ort.InferenceSession.create(e,o);D=await ort.InferenceSession.create(d,o);J=await ort.InferenceSession.create(j,o);onp?.(1);return true})().catch(e=>{ld=null;throw e}))}
/* формы начального состояния кодировщика */
const L6=[64,32,16,8,16,32],K6=[15,15,7,7,7,15],HD=[4,4,4,8,4,4];
function states(meta){const s={};for(const[n,dims,t]of meta)s[n]=new ort.Tensor(t,t=='int64'?new BigInt64Array(dims.reduce((a,b)=>a*b,1)):new Float32Array(dims.reduce((a,b)=>a*b,1)),dims);return s}
let META=null;
async function encode(x){if(!META)META=await fetch(base+'st.json').then(r=>r.json());
 const p=Math.round(SR*.35),y=new Float32Array(x.length+p*3);y.set(x,p);const F=fbank(y),n=Math.ceil(Math.max(1,F.n-45)/32)+1,X=new Float32Array((45+32*n)*NB).fill(EPS);X.set(F.d.subarray(0,Math.min(F.d.length,X.length)));
 let st=states(META);const out=[];let dm=320;for(let i=0;i<n;i++){const r=await E.run({x:new ort.Tensor('float32',X.slice(i*32*NB,(i*32+45)*NB),[1,45,NB]),...st});st={};for(const k in r)if(k!='encoder_out')st[k.slice(4)]=r[k];const o=r.encoder_out;dm=o.dims[2];out.push(o.data)}
 const T=out.reduce((a,b)=>a+b.length/dm,0),Z=new Float32Array(T*dm);let q=0;for(const a of out){Z.set(a,q);q+=a.length}return{T,dm,d:Z}}
const DC=new Map;
async function decs(cs){const nd=cs.filter(c=>!DC.has(c));if(nd.length){const y=new BigInt64Array(nd.length*2);nd.forEach((c,i)=>{const[a,b]=c.split(',');y[i*2]=BigInt(a);y[i*2+1]=BigInt(b)});const r=(await D.run({y:new ort.Tensor('int64',y,[nd.length,2])})).decoder_out;nd.forEach((c,i)=>DC.set(c,r.data.slice(i*r.dims[1],(i+1)*r.dims[1])))}}
/* логарифмы вероятностей для каждого контекста: [T][V] */
class Lat{constructor(h){this.h=h;this.t=new Map}
 async need(cs){cs=[...new Set(cs)].filter(c=>!this.t.has(c));if(!cs.length)return;await decs(cs);const{T,dm,d}=this.h;
  for(let s=0;s<cs.length;s+=24){const g=cs.slice(s,s+24),n=g.length,a=new Float32Array(T*n*dm),b=new Float32Array(T*n*dm);for(let t=0;t<T;t++)for(let c=0;c<n;c++){a.set(d.subarray(t*dm,(t+1)*dm),(t*n+c)*dm);b.set(DC.get(g[c]),(t*n+c)*dm)}
   const r=(await J.run({encoder_out:new ort.Tensor('float32',a,[T*n,dm]),decoder_out:new ort.Tensor('float32',b,[T*n,dm])})).logit,V=r.dims[1];
   for(let c=0;c<n;c++){const o=new Float32Array(T*V);for(let t=0;t<T;t++){const k=(t*n+c)*V;let m=-1e9;for(let v=0;v<V;v++)if(r.data[k+v]>m)m=r.data[k+v];let z=0;for(let v=0;v<V;v++)z+=Math.exp(r.data[k+v]-m);z=m+Math.log(z);for(let v=0;v<V;v++)o[t*V+v]=r.data[k+v]-z}this.t.set(g[c],{V,o})}}}
 ctx(ids){const r=['-1,0'];let a=-1,b=0;for(const y of ids){a=b;b=y;r.push(a+','+b)}return r}
 score(ids,path){const cs=this.ctx(ids).map(c=>this.t.get(c)),U=ids.length,T=this.h.T;let a=new Float64Array(U+1).fill(-1e9);a[0]=0;const bt=path?[]:null;
  for(let t=0;t<T;t++){const b=new Float64Array(U+1),z=path?new Uint8Array(U+1):0;for(let u=0;u<=U;u++){const s=a[u]+cs[u].o[t*cs[u].V];if(!u){b[0]=s;continue}const e=a[u-1]+cs[u-1].o[t*cs[u-1].V+ids[u-1]];if(path){b[u]=Math.max(s,e);z[u]=e>s?1:0}else{const m=Math.max(s,e);b[u]=m+Math.log(Math.exp(s-m)+Math.exp(e-m))}}a=b;if(path)bt.push(z)}
  if(!path)return a[U];const at=[];let u=U;for(let t=T-1;t>=0&&u>0;t--)if(bt[t][u]){at[u-1]=t;u--}return at}
 async greedy(){let a=-1,b=0;const r=[];for(let t=0;t<this.h.T;t++){const c=a+','+b;await this.need([c]);const{V,o}=this.t.get(c);let m=0;for(let v=1;v<V;v++)if(o[t*V+v]>o[t*V+m])m=v;if(m>2){r.push([m,t]);a=b;b=m}}return r}}
/* ---------- текст ---------- */
const N1='zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen'.split(' '),N10='  twenty thirty forty fifty sixty seventy eighty ninety'.split(' ');
const num=n=>n<20?N1[n]:n<100?N10[n/10|0]+(n%10?' '+N1[n%10]:''):n<1000?N1[n/100|0]+' hundred'+(n%100?' and '+num(n%100):''):n<1e6?num(n/1000|0)+' thousand'+(n%1000?' '+num(n%1000):''):String(n).split('').map(c=>N1[c]).join(' ');
const yr=n=>n>=1100&&n<2000||n>2009&&n<2100?num(n/100|0)+' '+(n%100?(n%100<10?'oh ':'')+num(n%100):'hundred'):num(n);
const AM={neighbour:'neighbor',neighbours:'neighbors',colour:'color',colours:'colors',favourite:'favorite',centre:'center',theatre:'theater',metre:'meter',metres:'meters',kilometre:'kilometer',kilometres:'kilometers',grey:'gray',travelling:'traveling',travelled:'traveled',cancelled:'canceled',realise:'realize',realised:'realized',organise:'organize',organised:'organized',apologise:'apologize',recognise:'recognize',programme:'program',behaviour:'behavior',honour:'honor',labour:'labor',flavour:'flavor',jewellery:'jewelry',pyjamas:'pajamas',cheque:'check',tyre:'tire',ok:'okay',mr:'mr',mrs:'mrs',okay:'okay',harbour:'harbor',harbours:'harbors',"neighbour's":"neighbor's",neighbourhood:'neighborhood',humour:'humor',rumour:'rumor',traveller:'traveler',travellers:'travelers',defence:'defense',licence:'license',practise:'practice',mum:'mom',"mum's":"mom's",storey:'story',plough:'plow',mould:'mold',sceptical:'skeptical',analyse:'analyze',emphasise:'emphasize',criticise:'criticize',dr:'doctor',tv:'t v',cv:'c v',wifi:'wi fi',bye:'bye',hm:'hmm'};
const ORD={one:'first',two:'second',three:'third',five:'fifth',eight:'eighth',nine:'ninth',twelve:'twelfth'},ord=s=>s.replace(/\S+$/,w=>ORD[w]||w.replace(/y$/,'ie')+'th');
const words=t=>t.replace(/\*/g,'').normalize('NFD').replace(/[\u0300-\u036f]/g,'').replace(/[’‘`]/g,"'").split(/\s+/).flatMap(w=>w.split(/(?<=[a-z])[-–—\/](?=[a-z])/i)).map(w=>{let c=w.toLowerCase().replace(/^[^a-z0-9£$€]+|[^a-z0-9%]+$/g,''),m;if(!c)return null;if(/^\d{5,}$|^0\d+$/.test(c))c=[...c].map(d=>N1[+d]).join(' ');else if(/^\d{1,2}:\d\d$/.test(c)){const[h,q]=c.split(':');c=num(+h)+(+q?' '+(+q<10?'oh ':'')+num(+q):" o'clock")}else if(m=c.match(/^([£$€]?)(\d[\d,]*)(\.\d+)?(%|st|nd|rd|th|s)?$/)){const n=+m[2].replace(/,/g,'');c=(m[1]||m[2].includes(',')||m[2].length!=4||m[3]?num(n):yr(n))+(m[3]?' point '+[...m[3].slice(1)].map(d=>N1[d]).join(' '):'')+(m[1]=='£'?' pounds':m[1]=='$'?' dollars':m[1]=='€'?' euros':'')+(m[4]=='%'?' percent':'');if(/st|nd|rd|th/.test(m[4]||''))c=ord(num(n))}else if(/^([a-z]\.)+[a-z]?$/.test(c))c=c.split('.').join(' ').trim();else if(/^[A-Z]{2,4}$/.test(w.replace(/\W/g,''))&&!AM[c]&&!/[aeiou]/.test(c))c=c.split('').join(' ');c=AM[c]||c.replace(/[^a-z' ]/g,'');return c?{w,n:c.toUpperCase().split(' ')}:null}).filter(Boolean);
/* разбиение слова на части: та же униграммная модель, что при обучении */
let PC=null;const seg=new Map;
function enc(w){if(seg.has(w))return seg.get(w);if(!PC){PC=new Map;TOK.forEach(([p,s],i)=>{if(i>2)PC.set(p,[i,s])})}const t='▁'+w,n=t.length,b=[[0,-1,0]];for(let i=1;i<=n;i++){b[i]=[-1e9,-1,2];for(let k=Math.max(0,i-12);k<i;k++){const p=PC.get(t.slice(k,i));if(p&&b[k][0]+p[1]>b[i][0])b[i]=[b[k][0]+p[1],k,p[0]]}}const r=[];for(let i=n;i>0;i=b[i][1]){if(b[i][1]<0)return null;r.unshift(b[i][2])}seg.set(w,r);return r}
const ids=W=>W.flatMap(w=>enc(w)||[]);
/* пути нескольких лучших расшифровок */
async function beam(L,B=4){let H=[{y:[],a:-1,b:0,s:0}];const bg=new Map;for(let t=0;t<L.h.T;t++){await L.need(H.map(h=>h.a+','+h.b));const M=new Map;for(const h of H){const{V,o}=L.t.get(h.a+','+h.b),q=[];for(let v=0;v<V;v++)if(v!=1&&v!=2)q.push([o[t*V+v],v]);q.sort((x,y)=>y[0]-x[0]);for(const[l,v]of q.slice(0,B)){const y=v?[...h.y,v]:h.y,k=y.join(),s=h.s+l,z=M.get(k);if(z)z.s=Math.max(z.s,s)+Math.log1p(Math.exp(-Math.abs(z.s-s)));else M.set(k,{y,a:v?h.b:h.a,b:v||h.b,s})}}H=[...M.values()].sort((x,y)=>y.s-x.s).slice(0,B)}return H}
const txt=y=>y.map(i=>TOK[i][0]).join('').replace(/▁/g,' ').trim().split(/\s+/).filter(Boolean);
/* выравнивание расшифровки с нужной фразой: [i0,i1,j0,j1] участки, где слова разошлись */
function diff(a,b){const n=a.length,m=b.length,d=Array.from({length:n+1},(_,i)=>Array.from({length:m+1},(_,j)=>i?j?0:i:j));for(let i=1;i<=n;i++)for(let j=1;j<=m;j++)d[i][j]=Math.min(d[i-1][j-1]+(a[i-1]==b[j-1]?0:1),d[i-1][j]+1,d[i][j-1]+1);let i=n,j=m;const r=[];let c=null;while(i||j){if(i&&j&&a[i-1]==b[j-1]&&d[i][j]==d[i-1][j-1]){if(c){r.unshift(c);c=null}i--;j--;continue}const e=c||[i,i,j,j];if(i&&j&&d[i][j]==d[i-1][j-1]+1){i--;j--}else if(i&&d[i][j]==d[i-1][j]+1)i--;else j--;c=[i,e[1],j,e[3]]}if(c)r.unshift(c);return r}
/* MG: насколько услышанное должно быть убедительнее нужного, чтобы слово считалось ошибкой */
const MG={v:3.5,s:3.5};
const like=(a,b)=>{a=a.replace(/ /g,'');b=b.replace(/ /g,'');if(a==b)return 1;const n=a.length,m=b.length;if(!n||!m)return 0;let p=Array.from({length:m+1},(_,j)=>j);for(let i=1;i<=n;i++){const q=[i];for(let j=1;j<=m;j++)q[j]=Math.min(p[j-1]+(a[i-1]==b[j-1]?0:1),p[j]+1,q[j-1]+1);p=q}return 1-p[m]/Math.max(n,m)};
async function check(x,t){const W=words(t),A=W.flatMap(w=>w.n),L=new Lat(await encode(x)),H=await beam(L),hy=txt(H[0].y),own=W.flatMap((w,i)=>w.n.map(()=>i)),bad=new Map;
 const sc=async w=>{const q=ids(w);if(!q.length)return-1e9;await L.need(L.ctx(q));return L.score(q)};
 let cur=[...hy],R=diff(A,cur);const df=[];
 /* слева направо: заменяем услышанное нужным, если запись это позволяет */
 let sh=0,s0=cur.length?await sc(cur):-1e9;for(const[i0,i1,j0,j1]of R){const heard=cur.slice(j0+sh,j1+sh),want=A.slice(i0,i1),nx=[...cur.slice(0,j0+sh),...want,...cur.slice(j1+sh)],s1=await sc(nx),d=s1-s0,n=Math.max(1,want.length);df.push([want.join(' '),heard.join(' '),+d.toFixed(1)]);
  if(!want.length)continue;const sim=like(want.join(' '),heard.join(' '));
  if(sim==1||d>-MG.v*Math.min(2,n)-(sim>.45?MG.s:0)){cur=nx;s0=s1;sh+=want.length-heard.length;continue}
  /* участок не принят целиком: смотрим каждое слово */
  if(n>1&&n<9){for(let k=0;k<n;k++){const y=want.filter((_,q)=>q!=k),z=[...cur.slice(0,j0+sh),...y,...cur.slice(j1+sh)],v=await sc(z);if(s1-v<-MG.v*.5+1.2)bad.set(own[i0+k],heard.join(' '))}if(![...bad.keys()].some(k=>k>=own[i0]&&k<=own[i1-1]))for(let k=i0;k<i1;k++)bad.set(own[k],heard.join(' '))}else for(let k=i0;k<i1;k++)bad.set(own[k],heard.join(' '))}
 return{w:W.map((w,i)=>({w:w.w,ok:!bad.has(i),h:bad.get(i)||''})),heard:hy.join(' ').toLowerCase(),df,share:W.length?1-bad.size/W.length:0,frames:L.h.T}}
/* сравнить похожие слова: какое из них прозвучало */
async function which(x,list){const L=new Lat(await encode(x)),s=[];for(const w of list){const q=ids(words(w).flatMap(z=>z.n));await L.need(L.ctx(q));s.push(L.score(q)/1)}const m=Math.max(...s),e=s.map(v=>Math.exp(v-m)),z=e.reduce((a,b)=>a+b,0);return e.map(v=>v/z)}
function trim(x){const h=160,n=Math.floor(x.length/h),e=[];for(let i=0;i<n;i++){let s=0;for(let j=0;j<h;j++)s+=x[i*h+j]**2;e.push(Math.sqrt(s/h))}const s=[...e].sort((a,b)=>a-b),nf=s[Math.floor(n*.1)]||0,pk=s[n-1]||0,th=Math.max(nf*2.6,pk*.045,.0025);let a=e.findIndex((z,i)=>z>th&&e[i+1]>th),b=n-1;while(b>a&&!(e[b]>th&&e[b-1]>th))b--;if(a<0||pk<.006)return null;return{x:x.slice(Math.max(0,(a-6)*h),Math.min(x.length,(b+8)*h)),pk,nf,len:(b-a)/100}}
function level(x){let m=0;for(const v of x)m=Math.max(m,Math.abs(v));const g=m?Math.min(12,.6/m):1;return g==1?x:x.map(v=>v*g)}
G.Speech={init,check,which,trim,level,words,enc,MG,get ready(){return!!J}};
})(typeof window!='undefined'?window:globalThis);
