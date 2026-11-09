"""Interactive chart workbench (multi-coin and single-coin views) and the news and data panel."""
import datetime as dt
import html
import json

HUES = ['#3987e5', '#d95926', '#199e70', '#c98500', '#d55181', '#008300', '#9085e9', '#e66767']
CHART_CURRENCIES = ('USD', 'EUR', 'CHF', 'GBP', 'JPY')

CSS = r'''
.wb-head{display:flex;flex-wrap:wrap;gap:8px 16px;justify-content:space-between;align-items:flex-start}
.wb-head p{margin:0}.wb-controls{display:flex;flex-wrap:wrap;gap:8px 16px;align-items:center;margin:10px 0}
.wb-controls label{display:flex;gap:6px;align-items:center;font-size:12px;color:var(--muted)}
.wb-controls select{padding:4px 7px;font-size:12px}
.wb-group{display:flex;flex-wrap:wrap;gap:4px 8px;align-items:center;margin:4px 0;font-size:12px;color:var(--muted)}
.wb-group>b{font-weight:500;min-width:76px}.wb-group label{display:inline-flex;gap:4px;align-items:center;color:var(--text);cursor:pointer}
.wb-group input{accent-color:var(--blue);margin:0}
.wb-group button{background:none;border:0;border-radius:4px;color:var(--muted);cursor:pointer;font:inherit;padding:4px 9px}
.wb-group button:hover{background:var(--line);color:var(--text)}.wb-group button[aria-pressed=true]{background:rgba(41,98,255,.2);color:#6c93ff}
#wb-legend{margin:8px 0 4px;min-height:18px}#wb-legend button{background:none;border:0;color:var(--text);cursor:pointer;font:inherit;padding:0}
#wb-legend button[aria-pressed=false]{color:var(--muted);text-decoration:line-through;opacity:.6}
.wb-sw{display:inline-block;width:14px;height:0!important;background:none!important;border-top:2px solid;margin-right:5px;vertical-align:middle}
#wb-plot canvas{display:block;touch-action:pan-y;cursor:grab}#wb-plot canvas.drag{cursor:grabbing}
#wb-plot .tip{max-width:280px}.wb-up{color:var(--green)}.wb-down{color:var(--red)}
.feed-tabs{margin:8px 0}.feed-filter{margin:8px 0;font-size:12px;color:var(--muted);display:flex;gap:6px;align-items:center}
.feed-filter select{padding:4px 7px;font-size:12px}.news-table td:nth-child(3){white-space:nowrap}
.wb-badge{display:inline-flex;gap:5px;align-items:center;white-space:nowrap}.wb-badge i{width:8px;height:8px;border-radius:50%;background:var(--muted)}
.wb-badge.bullish i,.wb-badge.low i{background:var(--green)}.wb-badge.bearish i,.wb-badge.high i{background:var(--red)}
.wb-badge.important i,.wb-badge.medium i{background:#f7c948}
.chips{display:flex;flex-wrap:wrap;gap:6px;align-items:center}.chip{display:inline-flex;gap:6px;align-items:center;border:1px solid var(--line);border-radius:4px;padding:2px 2px 2px 8px;color:var(--text)}
.chip i{width:8px;height:8px;border-radius:50%;margin:0}.chip button{background:none;border:0;color:var(--muted);cursor:pointer;font:inherit;padding:0 5px}.chip button:hover{color:var(--red)}
.chip-wrap{position:relative;display:inline-block}.chip-add{background:none;border:0;border-radius:4px;color:var(--muted);cursor:pointer;font:inherit;padding:3px 8px}.chip-add:hover{background:var(--line);color:var(--text)}
.chip-menu{position:absolute;top:100%;left:0;z-index:6;background:#000;border:1px solid #444;border-radius:4px;max-height:260px;overflow-y:auto;min-width:110px;padding:4px}
.chip-menu button{display:block;width:100%;background:none;border:0;border-radius:4px;color:var(--text);cursor:pointer;font:inherit;padding:4px 8px;text-align:left}.chip-menu button:hover{background:var(--line)}
.chip-cur{display:inline-flex;gap:6px;align-items:center}.chip-cur select{padding:3px 6px;font-size:12px}
'''

INDICATORS = r'''
var Ind=(function(){
function blank(n){return new Array(n).fill(null)}
function sma(v,n){const out=blank(v.length);for(let i=n-1;i<v.length;i++){let sum=0,ok=true;for(let k=i-n+1;k<=i;k++){if(v[k]==null){ok=false;break}sum+=v[k]}if(ok)out[i]=sum/n}return out}
function ema(v,n){const out=blank(v.length),k=2/(n+1);let prev=null,sum=0,run=0;for(let i=0;i<v.length;i++){if(v[i]==null)continue;if(prev===null){sum+=v[i];run++;if(run===n){prev=sum/n;out[i]=prev}}else{prev=v[i]*k+prev*(1-k);out[i]=prev}}return out}
function stdev(v,i,n){let m=0,s=0;for(let k=i-n+1;k<=i;k++)m+=v[k];m/=n;for(let k=i-n+1;k<=i;k++)s+=(v[k]-m)*(v[k]-m);return Math.sqrt(s/n)}
function rsiValue(g,l){return g===0&&l===0?50:l===0?100:100-100/(1+g/l)}
function rsi(c,n){const out=blank(c.length);let g=0,l=0;for(let i=1;i<c.length;i++){const d=c[i]-c[i-1],up=Math.max(d,0),dn=Math.max(-d,0);if(i<=n){g+=up;l+=dn;if(i===n){g/=n;l/=n;out[i]=rsiValue(g,l)}}else{g=(g*(n-1)+up)/n;l=(l*(n-1)+dn)/n;out[i]=rsiValue(g,l)}}return out}
function stochRsi(c,n,len,smooth){const r=rsi(c,n),raw=blank(c.length);for(let i=n+len-1;i<c.length;i++){const w=r.slice(i-len+1,i+1),lo=Math.min(...w),hi=Math.max(...w);raw[i]=hi===lo?0:(r[i]-lo)/(hi-lo)*100}const k=sma(raw,smooth);return {k:k,d:sma(k,smooth)}}
function macd(c,fast,slow,sig){const a=ema(c,fast),b=ema(c,slow),line=c.map((_,i)=>a[i]==null||b[i]==null?null:a[i]-b[i]),signal=ema(line,sig);return {line:line,signal:signal,hist:line.map((v,i)=>v==null||signal[i]==null?null:v-signal[i])}}
function typical(h,l,c){return c.map((v,i)=>(h[i]+l[i]+v)/3)}
function cci(h,l,c,n){const t=typical(h,l,c),m=sma(t,n),out=blank(c.length);for(let i=n-1;i<c.length;i++){let d=0;for(let k=i-n+1;k<=i;k++)d+=Math.abs(t[k]-m[i]);d/=n;out[i]=d===0?0:(t[i]-m[i])/(.015*d)}return out}
function willr(h,l,c,n){const out=blank(c.length);for(let i=n-1;i<c.length;i++){const hi=Math.max(...h.slice(i-n+1,i+1)),lo=Math.min(...l.slice(i-n+1,i+1));out[i]=hi===lo?-50:(hi-c[i])/(hi-lo)*-100}return out}
function atr(h,l,c,n){const out=blank(c.length);let prev=null,sum=0;for(let i=0;i<c.length;i++){const tr=i?Math.max(h[i]-l[i],Math.abs(h[i]-c[i-1]),Math.abs(l[i]-c[i-1])):h[i]-l[i];if(i<n){sum+=tr;if(i===n-1){prev=sum/n;out[i]=prev}}else{prev=(prev*(n-1)+tr)/n;out[i]=prev}}return out}
function bollinger(c,n,w){const mid=sma(c,n),upper=blank(c.length),lower=blank(c.length);for(let i=n-1;i<c.length;i++){const s=w*stdev(c,i,n);upper[i]=mid[i]+s;lower[i]=mid[i]-s}return {upper:upper,mid:mid,lower:lower}}
function keltner(h,l,c,n,m,w){const mid=ema(c,n),a=atr(h,l,c,m);return {upper:mid.map((v,i)=>v==null||a[i]==null?null:v+w*a[i]),mid:mid,lower:mid.map((v,i)=>v==null||a[i]==null?null:v-w*a[i])}}
function hasVolume(v){return v.some(x=>x>0)}
function vwap(h,l,c,q,n){const out=blank(c.length);if(!hasVolume(q))return out;const t=typical(h,l,c);for(let i=n-1;i<c.length;i++){let money=0,units=0;for(let k=i-n+1;k<=i;k++){money+=q[k];units+=q[k]/t[k]}if(units>0)out[i]=money/units}return out}
function obv(h,l,c,q){if(!hasVolume(q))return blank(c.length);const t=typical(h,l,c),out=[0];for(let i=1;i<c.length;i++){const units=q[i]/t[i];out.push(out[i-1]+(c[i]>c[i-1]?units:c[i]<c[i-1]?-units:0))}return out}
function pivots(days,h,l,c){const month=d=>new Date(d*864e5).toISOString().slice(0,7),last=month(days[days.length-1]);let i=days.length-1;while(i>=0&&month(days[i])===last)i--;if(i<0)return null;const m=month(days[i]);let j=i;while(j>0&&month(days[j-1])===m)j--;const hi=Math.max(...h.slice(j,i+1)),lo=Math.min(...l.slice(j,i+1)),p=(hi+lo+c[i])/3;return {P:p,R1:2*p-lo,S1:2*p-hi,R2:p+hi-lo,S2:p-(hi-lo)}}
function fibonacci(h,l,a,b){let hi=-Infinity,lo=Infinity,hiAt=a,loAt=a;for(let i=a;i<=b;i++){if(h[i]>hi){hi=h[i];hiAt=i}if(l[i]<lo){lo=l[i];loAt=i}}return [0,.236,.382,.5,.618,.786,1].map(r=>({ratio:r,price:hiAt>loAt?hi-(hi-lo)*r:lo+(hi-lo)*r}))}
function supportResistance(c){if(c.length<31)return null;const w=c.slice(-31,-1);return {support:Math.min(...w),resistance:Math.max(...w)}}
return {sma:sma,ema:ema,rsi:rsi,stochRsi:stochRsi,macd:macd,cci:cci,willr:willr,atr:atr,bollinger:bollinger,keltner:keltner,vwap:vwap,obv:obv,pivots:pivots,fibonacci:fibonacci,supportResistance:supportResistance,typical:typical};
})();
'''

APP = r'''
(function(){
const root=document.getElementById('wb');if(!root)return;
const data=JSON.parse(document.getElementById('wb-data').textContent);
const HUES=data.hues,DASH=[[],[7,4],[2,3],[10,3,2,3]],SWATCH=['solid','dashed','dotted','double'];
const MAIN=340,SUB=104,GAP=20,TOP=10,LEFT=8,AXIS=84,XAXIS=26,MIN_BARS=10;
const RANGES=[['1M',30],['3M',91],['6M',182],['1Y',365],['2Y',730],['All',0],['2030',0]];
const GROUPS=[['Trend',[['ma7','MA7'],['ma30','MA30'],['ma200','MA200'],['ema12','EMA12'],['ema26','EMA26'],['vwap','VWAP']]],
  ['Momentum',[['rsi','RSI'],['stochrsi','Stochastic RSI'],['macd','MACD'],['cci','CCI'],['willr','Williams %R']]],
  ['Volatility',[['bb','Bollinger Bands'],['atr','ATR'],['kc','Keltner Channels']]],
  ['Volume',[['vol','Volume bars'],['obv','OBV']]],
  ['Other',[['sr','Support/Resistance'],['pivot','Pivot Points'],['fib','Fibonacci']]]];
const ALL_IDS=GROUPS.flatMap(g=>g[1].map(x=>x[0]));
const INK={ma7:HUES[0],ma30:HUES[1],ma200:HUES[3],ema12:HUES[6],ema26:HUES[4],vwap:'#d1d4dc',bb:HUES[0],kc:HUES[3],sr:'#d1d4dc',pivot:HUES[6],fib:HUES[3]};
const FORECAST='#b388ff',FORECAST_BAND='#7e57c2',UP='#22ab94',DOWN='#f23645',GRID='#1c1c1c',FRAME='#333',MUTED='#868993',TEXT='#d1d4dc';
const $=id=>document.getElementById(id);
const assets={};
const slotted=[...data.defaults,...data.assets.map(a=>a.id).filter(id=>!data.defaults.includes(id))];
data.assets.forEach(a=>{const slot=slotted.indexOf(a.id);a.color=HUES[slot%8];a.pattern=Math.floor(slot/8)%4;a.cache={};assets[a.id]=a});
const unionDays=[...new Set(data.assets.flatMap(a=>a.d))].sort((x,y)=>x-y),aligned=new WeakMap();
const firstCrypto=data.assets.find(a=>a.group==='Crypto');
const S={mode:'multi',cur:'USD',coin:firstCrypto?firstCrypto.id:data.assets[0].id,coins:new Set(data.defaults),hidden:new Set(),
  ind:{multi:new Set(),single:new Set(['ma30','ma200','vol','rsi'])},range:{multi:'1Y',single:'1Y'},future:{multi:false,single:false},view:{multi:null,single:null},hover:null,model:null,live:{}};
const canvas=$('wb-canvas'),plot=$('wb-plot'),ctx=canvas.getContext('2d'),tip=document.createElement('div');tip.className='tip';tip.hidden=true;plot.appendChild(tip);
function iso(d){return new Date(d*864e5).toISOString().slice(0,10)}
function fx(){return data.rates[S.cur]||1}
function moneyOptions(v,cur,exact){const a=Math.abs(v),o={style:'currency',currency:cur};if(a>0&&a<1){o.minimumSignificantDigits=2;o.maximumSignificantDigits=exact?6:4}else if(!exact&&a>=1000)o.maximumFractionDigits=0;return o}
function money(v,exact){return v.toLocaleString('en-US',moneyOptions(v,S.cur,exact))}
function number(v,d){return v.toLocaleString('en-US',{minimumFractionDigits:d,maximumFractionDigits:d})}
function compact(v){const a=Math.abs(v);return a>=1e12?(v/1e12).toFixed(2)+'T':a>=1e9?(v/1e9).toFixed(2)+'B':a>=1e6?(v/1e6).toFixed(2)+'M':a>=1e3?(v/1e3).toFixed(1)+'K':v.toFixed(2)}
function cached(a,key,make){return key in a.cache?a.cache[key]:(a.cache[key]=make())}
const I={sma:(a,n)=>cached(a,'sma'+n,()=>Ind.sma(a.c,n)),ema:(a,n)=>cached(a,'ema'+n,()=>Ind.ema(a.c,n)),
  rsi:a=>cached(a,'rsi',()=>Ind.rsi(a.c,14)),stoch:a=>cached(a,'stoch',()=>Ind.stochRsi(a.c,14,14,3)),macd:a=>cached(a,'macd',()=>Ind.macd(a.c,12,26,9)),
  cci:a=>cached(a,'cci',()=>Ind.cci(a.h,a.l,a.c,20)),willr:a=>cached(a,'willr',()=>Ind.willr(a.h,a.l,a.c,14)),atr:a=>cached(a,'atr',()=>Ind.atr(a.h,a.l,a.c,14)),
  bb:a=>cached(a,'bb',()=>Ind.bollinger(a.c,20,2)),kc:a=>cached(a,'kc',()=>Ind.keltner(a.h,a.l,a.c,20,10,2)),vwap:a=>cached(a,'vwap',()=>Ind.vwap(a.h,a.l,a.c,a.v,20)),
  obv:a=>cached(a,'obv',()=>Ind.obv(a.h,a.l,a.c,a.v)),units:a=>cached(a,'units',()=>{const t=Ind.typical(a.h,a.l,a.c);return a.v.map((q,i)=>q/t[i])})};
const OVERLAYS={ma7:a=>[['MA7',I.sma(a,7)]],ma30:a=>[['MA30',I.sma(a,30)]],ma200:a=>[['MA200',I.sma(a,200)]],ema12:a=>[['EMA12',I.ema(a,12)]],ema26:a=>[['EMA26',I.ema(a,26)]],vwap:a=>[['VWAP',I.vwap(a)]],
  bb:a=>{const b=I.bb(a);return [['BB upper',b.upper],['BB mid',b.mid],['BB lower',b.lower]]},kc:a=>{const k=I.kc(a);return [['KC upper',k.upper],['KC mid',k.mid],['KC lower',k.lower]]}};
const DASHED={bb:[5,3],kc:[2,3]};
const LEVELS={sr:a=>{const s=Ind.supportResistance(a.c);return s?[['Support',s.support],['Resistance',s.resistance]]:[]},
  pivot:a=>{const p=Ind.pivots(a.d,a.h,a.l,a.c);return p?Object.keys(p).map(k=>[k,p[k]]):[]},
  fib:(a,from,to)=>Ind.fibonacci(a.h,a.l,from,to).map(f=>['Fib '+(f.ratio*100).toFixed(1)+'%',f.price])};
function ratio(a,values,scale){return values.map((v,i)=>v==null||!a.c[i]?null:v/a.c[i]*scale)}
function relativeVolume(a){return cached(a,'relvol',()=>{const m=Ind.sma(a.v,20);return a.v.map((v,i)=>m[i]>0?v/m[i]:null)})}
function normalizedObv(a){return cached(a,'nobv',()=>{const obv=I.obv(a),u=I.units(a).filter(x=>x>0),mean=u.reduce((s,x)=>s+x,0)/(u.length||1);return obv.map(v=>v==null?null:v/mean)})}
const f1=v=>number(v,1),f2=v=>number(v,2),pct=v=>number(v,2)+'%',x2=v=>number(v,2)+'x',fxMoney=(v,exact)=>money(v,exact);
const SUBS={
  rsi:{title:'RSI (14)',fixed:[0,100],guides:[70,30],fmt:f1,single:a=>[['RSI',I.rsi(a),HUES[6]]],multi:a=>I.rsi(a)},
  stochrsi:{title:'Stochastic RSI (14, 14, 3, 3)',fixed:[0,100],guides:[80,20],fmt:f1,single:a=>[['%K',I.stoch(a).k,HUES[0]],['%D',I.stoch(a).d,HUES[1]]],multi:a=>I.stoch(a).k},
  macd:{title:'MACD (12, 26, 9)',multiTitle:'MACD (% of price)',guides:[0],money:true,multiFmt:pct,single:a=>[['MACD',I.macd(a).line,HUES[0]],['Signal',I.macd(a).signal,HUES[1]]],bars:a=>({label:'Histogram',values:I.macd(a).hist,color:(v)=>v>=0?UP:DOWN}),multi:a=>ratio(a,I.macd(a).line,100)},
  cci:{title:'CCI (20)',guides:[100,-100],fmt:f1,single:a=>[['CCI',I.cci(a),HUES[6]]],multi:a=>I.cci(a)},
  willr:{title:'Williams %R (14)',fixed:[-100,0],guides:[-20,-80],fmt:f1,single:a=>[['%R',I.willr(a),HUES[6]]],multi:a=>I.willr(a)},
  atr:{title:'ATR (14)',multiTitle:'ATR (% of price)',money:true,multiFmt:pct,single:a=>[['ATR',I.atr(a),HUES[6]]],multi:a=>ratio(a,I.atr(a),100)},
  vol:{title:'Volume',multiTitle:'Volume vs 20-day average',guides:[1],money:true,compact:true,multiFmt:x2,single:()=>[],bars:a=>({label:'Volume',values:a.v,color:(v,i)=>i===0||a.c[i]>=a.c[i-1]?UP:DOWN}),multi:a=>relativeVolume(a),base0:true},
  obv:{title:'OBV',multiTitle:'OBV (days of average volume, from view start)',compact:true,multiFmt:f1,single:a=>[['OBV',I.obv(a),HUES[6]]],multi:a=>normalizedObv(a),rebaseZero:true}};
function alignTo(a,values){if(aligned.has(values))return aligned.get(values);const out=new Array(unionDays.length).fill(null);let p=0;for(let i=0;i<unionDays.length;i++){const day=unionDays[i];while(p+1<a.d.length&&a.d[p+1]<=day)p++;if(a.d[p]<=day&&day-a.d[p]<=5)out[i]=values[p]}aligned.set(values,out);return out}
const extended=new WeakMap();
function withFuture(base){if(extended.has(base))return extended.get(base);const out=base.slice();for(let d=base[base.length-1]+1;d<=data.forecastEnd;d++)out.push(d);extended.set(base,out);return out}
function days(){const base=S.mode==='single'?assets[S.coin].d:unionDays,canExtend=data.forecastEnd&&S.future[S.mode]&&(S.mode==='multi'||assets[S.coin].fc);return canExtend?withFuture(base):base}
function forecastLine(a,column,timeline){if(!a.fc)return [];const key='fc'+column+'-'+timeline.length;return cached(a,key,()=>{const end=a.d.length-1,origin=[a.d[end],a.c[end],a.c[end],a.c[end]],points=[origin,...a.fc.filter(p=>p[0]>origin[0])],out=new Array(timeline.length).fill(null);let p=0;
  timeline.forEach((day,i)=>{if(day<origin[0]||day>points[points.length-1][0]||points.length<2)return;while(p+2<points.length&&points[p+1][0]<day)p++;const a0=points[p],b0=points[p+1],t=(day-a0[0])/(b0[0]-a0[0]);out[i]=a0[column]+(b0[column]-a0[column])*t});return out})}
function view(){const n=days().length;let v=S.view[S.mode];if(!v){v=S.view[S.mode]={a:0,b:n-1};applyRange(S.range[S.mode])}return clamp(S.view[S.mode],n)}
function clamp(v,n){const span=Math.max(Math.min(v.b-v.a,n-1),Math.min(MIN_BARS,n-1));let b=Math.min(v.b,n-1),a=b-span;if(a<0){a=0;b=span}v.a=a;v.b=b;return v}
function applyRange(label){S.future[S.mode]=label==='2030';const n=days().length,bars=RANGES.find(r=>r[0]===label)[1];S.range[S.mode]=label;S.view[S.mode]={a:bars?Math.max(0,n-1-bars):0,b:n-1}}
function firstValue(values,from,to){for(let i=from;i<=to;i++)if(values[i]!=null)return values[i];return null}
function visibleAssets(){return [...S.coins].filter(id=>assets[id]&&!S.hidden.has(id)).map(id=>assets[id])}
function moneyPanel(spec){return spec.money?(v,exact)=>spec.compact?(v<0?'-':'')+compact(Math.abs(v)):money(v,exact):spec.compact?compact:spec.fmt}
function buildSingle(from,to){
  const a=assets[S.coin],rate=fx(),main={candles:a,k:rate,lines:[],levels:[],fmt:(v,exact)=>money(v,exact)},ind=S.ind.single,panels=[main];
  ALL_IDS.forEach(id=>{if(!ind.has(id))return;
    if(OVERLAYS[id])OVERLAYS[id](a).forEach(l=>main.lines.push({label:l[0],values:l[1],color:INK[id],dash:DASHED[id]||[],width:1.3,k:rate}));
    if(LEVELS[id])LEVELS[id](a,Math.min(from,a.c.length-1),Math.min(to,a.c.length-1)).forEach(l=>main.levels.push({label:l[0],y:l[1],k:rate,color:INK[id],dash:[5,4],fit:id==='fib'}))});
  ALL_IDS.forEach(id=>{const spec=SUBS[id];if(!spec||!ind.has(id))return;const k=spec.money?rate:1,p={title:spec.title,fixed:spec.fixed,guides:spec.guides,fmt:moneyPanel(spec),lines:spec.single(a).map(l=>({label:l[0],values:l[1],color:l[2],dash:[],width:1.4,k:k})),levels:[]};
    if(spec.bars){const b=spec.bars(a);p.bars={label:b.label,values:b.values,color:b.color,k:k,base0:!!spec.base0}}panels.push(p)});
  const timeline=days();if(timeline.length>a.d.length)[['Forecast median',1,FORECAST,[5,4],1.5],['Forecast P95',3,FORECAST_BAND,[2,3],1.2],['Forecast P05',2,FORECAST_BAND,[2,3],1.2]].forEach(f=>main.lines.push({label:f[0],values:forecastLine(a,f[1],timeline),color:f[2],dash:f[3],width:f[4],k:rate}));
  return {days:timeline,panels:panels,asset:a}}
function buildMulti(from,to){
  const list=visibleAssets(),main={lines:[],levels:[],fmt:f2,guides:[100]},panels=[main],ind=S.ind.multi,timeline=days();
  list.forEach(a=>{const close=alignTo(a,a.c),future=timeline.length>unionDays.length?forecastLine(a,1,timeline):[],start=firstValue(close,from,to),base=start==null?firstValue(future,from,to):start;if(base==null)return;const k=100/base,extra=v=>a.kind==='index'?number(v,2)+' pts':money(v*fx(),true);
    main.lines.push({label:a.name,values:close,color:a.color,dash:DASH[a.pattern],width:1.8,k:k,tag:true,extra:extra});
    if(future.length)main.lines.push({label:a.name+' forecast',tagLabel:a.name,values:future,color:a.color,dash:[5,4],width:1.4,k:k,tag:true,extra:extra});
    ALL_IDS.forEach(id=>{if(!ind.has(id))return;
      if(OVERLAYS[id])OVERLAYS[id](a).forEach(l=>main.lines.push({label:a.name+' '+l[0],values:alignTo(a,l[1]),color:a.color,dash:[3,3],width:1,alpha:.65,k:k}));
      if(LEVELS[id]){const n=a.d,dFrom=unionDays[from],dTo=unionDays[to];let i=0,j=n.length-1;while(i<j&&n[i]<dFrom)i++;while(j>i&&n[j]>dTo)j--;LEVELS[id](a,i,j).forEach(l=>main.levels.push({label:a.name+' '+l[0],y:l[1],k:k,color:a.color,dash:[2,4]}))}})});
  ALL_IDS.forEach(id=>{const spec=SUBS[id];if(!spec||!ind.has(id))return;
    const p={title:spec.multiTitle||spec.title,fixed:spec.fixed,guides:spec.guides,fmt:spec.multiFmt||spec.fmt,levels:[],lines:[]};
    list.forEach(a=>{const values=alignTo(a,spec.multi(a));if(!values.some(v=>v!=null))return;const line={label:a.name,values:values,color:a.color,dash:DASH[a.pattern],width:1.4,k:1};if(spec.rebaseZero)line.offset=firstValue(values,from,to)||0;p.lines.push(line)});panels.push(p)});
  return {days:timeline,panels:panels,empty:!list.length}}
let frame=0;function schedule(){if(!frame)frame=requestAnimationFrame(paint)}
function dashOf(d){ctx.setLineDash(d||[])}
function value(line,i){const v=line.values[i];return v==null?null:(v-(line.offset||0))*line.k}
function range(panel,from,to){if(panel.fixed)return panel.fixed;let lo=Infinity,hi=-Infinity;const see=v=>{if(v!=null&&isFinite(v)){if(v<lo)lo=v;if(v>hi)hi=v}};
  for(let i=from;i<=to;i++){if(panel.candles){see(panel.candles.h[i]*panel.k);see(panel.candles.l[i]*panel.k)}panel.lines.forEach(l=>see(value(l,i)));if(panel.bars&&panel.bars.values[i]!=null)see(panel.bars.values[i]*panel.bars.k)}
  panel.levels.forEach(l=>{if(l.fit)see(l.y*l.k)});(panel.guides||[]).forEach(g=>{if(g===0||panel.candles===undefined&&lo<=g&&g<=hi)see(g)});if(panel.bars&&panel.bars.base0)see(0);
  if(lo===Infinity)return [0,1];const pad=(hi-lo||Math.abs(hi)||1)*.07;return [panel.bars&&panel.bars.base0?0:lo-pad,hi+pad]}
function tag(y,text,color,dark){ctx.fillStyle=color;const right=canvas.clientWidth;ctx.fillRect(right-AXIS+2,y-9,AXIS-4,18);ctx.fillStyle=dark?'#000':'#fff';ctx.textAlign='left';ctx.fillText(text,right-AXIS+6,y+4)}
function paint(){
  frame=0;const width=plot.clientWidth;if(!width)return;const v=view(),all=days().length,from=Math.max(0,Math.floor(v.a)),to=Math.min(all-1,Math.ceil(v.b));
  const model=S.model=S.mode==='single'?buildSingle(from,to):buildMulti(from,to);let y=TOP;model.panels.forEach((p,i)=>{p.top=y;p.bottom=y+(i?SUB:MAIN);y=p.bottom+GAP});
  const height=y-GAP+XAXIS,dpr=window.devicePixelRatio||1,inner=width-LEFT-AXIS;canvas.style.width=width+'px';canvas.style.height=height+'px';canvas.width=Math.round(width*dpr);canvas.height=Math.round(height*dpr);ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,width,height);ctx.font='12px -apple-system,BlinkMacSystemFont,"Trebuchet MS",Roboto,Ubuntu,sans-serif';canvas.dataset.view=v.a.toFixed(2)+','+v.b.toFixed(2);
  const X=i=>LEFT+(i-v.a+.5)/(v.b-v.a+1)*inner,right=LEFT+inner,barW=Math.max(1,inner/(v.b-v.a+1)*.7);S.geo={X:X,inner:inner,v:v};
  if(model.empty){ctx.fillStyle=MUTED;ctx.textAlign='center';ctx.fillText('Select a coin to compare.',LEFT+inner/2,TOP+MAIN/2);finishTip(null);return}
  model.panels.forEach(p=>{const [lo,hi]=range(p,from,to),Y=val=>p.bottom-(val-lo)/(hi-lo||1)*(p.bottom-p.top);p.Y=Y;p.lo=lo;p.hi=hi;
    ctx.textAlign='left';for(let i=0;i<5;i++){const val=lo+(hi-lo)*i/4,yy=Y(val);ctx.strokeStyle=GRID;ctx.lineWidth=1;dashOf([]);ctx.beginPath();ctx.moveTo(LEFT,yy);ctx.lineTo(right,yy);ctx.stroke();ctx.fillStyle=MUTED;ctx.fillText(p.fmt(val),right+8,yy+4)}
    ctx.save();ctx.beginPath();ctx.rect(LEFT,p.top,inner,p.bottom-p.top);ctx.clip();
    (p.guides||[]).forEach(g=>{if(g<lo||g>hi)return;ctx.strokeStyle=FRAME;dashOf([4,4]);ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(LEFT,Y(g));ctx.lineTo(right,Y(g));ctx.stroke()});
    if(p.bars){const b=p.bars,zero=Y(Math.max(lo,Math.min(hi,0)));for(let i=from;i<=to;i++){const val=b.values[i];if(val==null)continue;ctx.fillStyle=b.color(val,i);const top=Y(val*b.k);ctx.fillRect(X(i)-barW/2,Math.min(top,zero),barW,Math.max(1,Math.abs(zero-top)))}}
    if(p.candles){const c=p.candles,k=p.k;for(let i=from;i<=Math.min(to,c.c.length-1);i++){const color=c.c[i]>=c.o[i]?UP:DOWN,x=X(i);ctx.strokeStyle=color;ctx.fillStyle=color;ctx.lineWidth=1;dashOf([]);ctx.beginPath();ctx.moveTo(x,Y(c.h[i]*k));ctx.lineTo(x,Y(c.l[i]*k));ctx.stroke();const top=Y(Math.max(c.o[i],c.c[i])*k),bottom=Y(Math.min(c.o[i],c.c[i])*k);ctx.fillRect(x-barW/2,top,barW,Math.max(1,bottom-top))}}
    p.lines.forEach(l=>{ctx.strokeStyle=l.color;ctx.lineWidth=l.width;ctx.globalAlpha=l.alpha||1;dashOf(l.dash);ctx.beginPath();let pen=false;for(let i=from;i<=to;i++){const val=value(l,i);if(val==null){pen=false;continue}const px=X(i),py=Y(val);if(pen)ctx.lineTo(px,py);else{ctx.moveTo(px,py);pen=true}}ctx.stroke();ctx.globalAlpha=1});
    p.levels.forEach(l=>{const val=l.y*l.k;if(val<lo||val>hi)return;const yy=Y(val);ctx.strokeStyle=l.color;ctx.lineWidth=1;dashOf(l.dash);ctx.beginPath();ctx.moveTo(LEFT,yy);ctx.lineTo(right,yy);ctx.stroke();dashOf([]);ctx.textAlign='right';ctx.lineWidth=4;ctx.strokeStyle='#000';ctx.strokeText(l.label+' '+p.fmt(val),right-6,yy-4);ctx.fillStyle=TEXT;ctx.fillText(l.label+' '+p.fmt(val),right-6,yy-4)});
    dashOf([]);ctx.restore();
    if(p.title){ctx.textAlign='left';ctx.lineWidth=4;ctx.strokeStyle='#000';ctx.strokeText(p.title,LEFT+6,p.top+14);ctx.fillStyle=MUTED;ctx.fillText(p.title,LEFT+6,p.top+14)}
    ctx.strokeStyle=FRAME;ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(LEFT,p.bottom);ctx.lineTo(right,p.bottom);ctx.stroke()});
  const last=model.panels[model.panels.length-1],first=model.panels[0];
  for(let i=0;i<6;i++){const idx=Math.max(from,Math.min(to,Math.round(v.a+(v.b-v.a)*i/5)));ctx.fillStyle=MUTED;ctx.textAlign=i===0?'left':i===5?'right':'center';ctx.fillText(iso(model.days[idx]),i===0?LEFT:i===5?right:X(idx),last.bottom+18)}
  if(first.candles){const c=first.candles,at=Math.min(to,c.c.length-1);if(at>=from){const close=c.c[at]*first.k;tag(first.Y(close),first.fmt(close),c.c[at]>=c.o[at]?UP:DOWN,false)}}
  else{const tags=first.lines.filter(l=>l.tag&&value(l,to)!=null);if(tags.length<=4){let floor=-Infinity;tags.map(l=>({l:l,y:first.Y(value(l,to))})).sort((a,b)=>a.y-b.y).forEach(t=>{const yy=Math.max(t.y,floor+20);floor=yy;tag(yy,(t.l.tagLabel||t.l.label).slice(0,5)+' '+number(value(t.l,to),1),t.l.color,false)})}}
  drawHover(model,from,to,right)}
function drawHover(model,from,to,right){
  if(!S.hover){finishTip(null);return}const v=S.geo.v,idx=Math.max(from,Math.min(to,Math.round((S.hover.x-LEFT)/S.geo.inner*(v.b-v.a+1)+v.a-.5))),x=S.geo.X(idx),top=model.panels[0].top,bottom=model.panels[model.panels.length-1].bottom;
  ctx.strokeStyle='#787b86';ctx.lineWidth=1;dashOf([3,3]);ctx.beginPath();ctx.moveTo(x,top);ctx.lineTo(x,bottom);ctx.stroke();
  const panel=model.panels.find(p=>S.hover.y>=p.top&&S.hover.y<=p.bottom);
  if(panel){const val=panel.lo+(panel.bottom-S.hover.y)/(panel.bottom-panel.top)*(panel.hi-panel.lo);ctx.beginPath();ctx.moveTo(LEFT,S.hover.y);ctx.lineTo(right,S.hover.y);ctx.stroke();dashOf([]);ctx.font='12px sans-serif';tag(S.hover.y,panel.fmt(val),'#444',false)}
  dashOf([]);ctx.fillStyle='#444';const label=iso(model.days[idx]),w=ctx.measureText(label).width+12,bx=Math.max(LEFT,Math.min(right-w,x-w/2));ctx.fillRect(bx,bottom+4,w,18);ctx.fillStyle='#fff';ctx.textAlign='left';ctx.fillText(label,bx+6,bottom+17);finishTip(model,idx)}
function row(color,pattern,text,cls){const d=document.createElement('div');if(color){const s=document.createElement('i');s.className='wb-sw';s.style.borderTopColor=color;s.style.borderTopStyle=pattern||'solid';d.appendChild(s)}const t=document.createElement('span');t.textContent=text;if(cls)t.className=cls;d.appendChild(t);return d}
function finishTip(model,idx){if(!model||idx==null){tip.hidden=true;return}tip.textContent='';const b=document.createElement('b');b.textContent=iso(model.days[idx]);tip.appendChild(b);
  model.panels.forEach((p,n)=>{
    if(p.candles&&idx<p.candles.c.length){const c=p.candles,k=p.k,prev=idx?c.c[idx-1]:c.o[idx],ch=(c.c[idx]/prev-1)*100;[['Open',c.o],['High',c.h],['Low',c.l],['Close',c.c]].forEach(r=>tip.appendChild(row(null,null,r[0]+': '+money(r[1][idx]*k,true))));tip.appendChild(row(null,null,'Change: '+(ch>0?'+':'')+ch.toFixed(2)+'%',ch>0?'wb-up':ch<0?'wb-down':''));tip.appendChild(row(null,null,'Volume: '+compact(c.v[idx]*k)))}
    if(n&&p.title&&p.lines.length){const h=document.createElement('div');h.style.color=MUTED;h.textContent=p.title;tip.appendChild(h)}
    if(p.bars&&p.bars.values[idx]!=null&&!(p.title==='Volume'))tip.appendChild(row(p.bars.color(p.bars.values[idx],idx),null,p.bars.label+': '+p.fmt(p.bars.values[idx]*p.bars.k,true)));
    p.lines.forEach(l=>{const val=value(l,idx);if(val==null)return;let text=l.label+': '+p.fmt(val,true);if(l.extra&&l.values[idx]!=null)text+='  ('+l.extra(l.values[idx])+')';tip.appendChild(row(l.color,l.dash&&l.dash.length?(l.dash[0]>4?'dashed':'dotted'):'solid',text))})});
  tip.hidden=false;const box=plot.clientWidth;let left=S.hover.x+14;if(left+tip.offsetWidth>box)left=S.hover.x-tip.offsetWidth-14;tip.style.left=Math.max(0,left)+'px'}
function chip(parent,label,pressed,click){const b=document.createElement('button');b.type='button';b.textContent=label;b.setAttribute('aria-pressed',pressed);b.addEventListener('click',click);parent.appendChild(b);return b}
function renderControls(){
  const single=S.mode==='single';$('wb-sub').hidden=single;$('wb-coin-box').hidden=!single;$('wb-assets').hidden=single;
  const modes=$('wb-mode');modes.textContent='';[['multi','Multi-coin'],['single','Single-coin']].forEach(m=>chip(modes,m[1],S.mode===m[0],()=>{S.mode=m[0];S.hover=null;renderControls();schedule()}));
  const ranges=$('wb-ranges');ranges.textContent='';RANGES.forEach(r=>chip(ranges,r[0],S.range[S.mode]===r[0],()=>{applyRange(r[0]);renderControls();schedule()}));
  const box=$('wb-toggles');box.textContent='';GROUPS.forEach(g=>{const row=document.createElement('div');row.className='wb-group';const name=document.createElement('b');name.textContent=g[0];row.appendChild(name);g[1].forEach(t=>chip(row,t[1],S.ind[S.mode].has(t[0]),function(){const set=S.ind[S.mode];set.has(t[0])?set.delete(t[0]):set.add(t[0]);this.setAttribute('aria-pressed',set.has(t[0]));renderLegend();schedule()}));box.appendChild(row)});
  renderLegend();renderTitle()}
function renderLegend(){const box=$('wb-legend');box.textContent='';
  if(S.mode==='multi'){[...S.coins].forEach(id=>{const a=assets[id];if(!a)return;const b=document.createElement('button');b.type='button';b.setAttribute('aria-pressed',!S.hidden.has(id));const s=document.createElement('i');s.className='wb-sw';s.style.borderTopColor=a.color;s.style.borderTopStyle=SWATCH[a.pattern];b.appendChild(s);b.appendChild(document.createTextNode(a.name));b.addEventListener('click',()=>{S.hidden.has(id)?S.hidden.delete(id):S.hidden.add(id);renderLegend();schedule()});box.appendChild(b)})}
  else{ALL_IDS.forEach(id=>{if(!S.ind.single.has(id)||(!OVERLAYS[id]&&!LEVELS[id]))return;const t=GROUPS.flatMap(g=>g[1]).find(x=>x[0]===id),item=document.createElement('span'),s=document.createElement('i');s.className='wb-sw';s.style.borderTopColor=INK[id];s.style.borderTopStyle=DASHED[id]||LEVELS[id]?'dashed':'solid';item.appendChild(s);item.appendChild(document.createTextNode(t[1]));box.appendChild(item)});
    if(days().length>assets[S.coin].d.length){const item=document.createElement('span'),s=document.createElement('i');s.className='wb-sw';s.style.borderTopColor=FORECAST;s.style.borderTopStyle='dashed';item.appendChild(s);item.appendChild(document.createTextNode('Forecast (median, P05, P95)'));box.appendChild(item)}}}
function renderTitle(){if(S.mode==='multi'){$('wb-title').textContent='Multi-coin chart';return}const a=assets[S.coin],q=S.live[S.coin],price=q?q.price:a.c[a.c.length-1];$('wb-title').textContent=a.name+' '+money(price*fx(),true)}
function setupAssets(){const box=$('wb-assets');[...new Set(data.assets.map(a=>a.group))].forEach(group=>{const row=document.createElement('div');row.className='wb-group';const name=document.createElement('b');name.textContent=group;row.appendChild(name);
    data.assets.filter(a=>a.group===group).forEach(a=>{const label=document.createElement('label'),input=document.createElement('input');input.type='checkbox';input.checked=S.coins.has(a.id);input.value=a.id;input.addEventListener('change',()=>{if(input.checked)S.coins.add(a.id);else{S.coins.delete(a.id);S.hidden.delete(a.id)}renderLegend();schedule()});label.appendChild(input);label.appendChild(document.createTextNode(a.name));row.appendChild(label)});box.appendChild(row)});
  const coin=$('wb-coin');data.assets.filter(a=>a.group==='Crypto').forEach(a=>{const o=document.createElement('option');o.textContent=a.id;coin.appendChild(o)});coin.value=S.coin;coin.addEventListener('change',()=>{S.coin=coin.value;renderTitle();schedule()});
  const cur=$('wb-cur');data.currencies.forEach(c=>{const o=document.createElement('option');o.textContent=c;cur.appendChild(o)});cur.addEventListener('change',()=>{S.cur=cur.value;renderTitle();schedule()})}
function point(e){const r=canvas.getBoundingClientRect();return {x:e.clientX-r.left,y:e.clientY-r.top}}
let drag=null;
canvas.addEventListener('pointerdown',e=>{const v=view();drag={x:e.clientX,a:v.a,b:v.b};canvas.setPointerCapture(e.pointerId);canvas.classList.add('drag')});
canvas.addEventListener('pointermove',e=>{S.hover=point(e);if(drag){const v=view(),shift=-(e.clientX-drag.x)/S.geo.inner*(drag.b-drag.a+1);v.a=drag.a+shift;v.b=drag.b+shift;S.range[S.mode]='';markRange()}schedule()});
function endDrag(){drag=null;canvas.classList.remove('drag')}canvas.addEventListener('pointerup',endDrag);canvas.addEventListener('pointercancel',endDrag);
canvas.addEventListener('pointerleave',()=>{if(!drag){S.hover=null;schedule()}});
canvas.addEventListener('wheel',e=>{const n=days().length,v=view(),span=v.b-v.a,zoomOut=e.deltaY>0;if(zoomOut&&span>=n-1)return;e.preventDefault();const p=point(e),pos=Math.max(0,Math.min(1,(p.x-LEFT)/S.geo.inner)),anchor=v.a+pos*span,next=span*(zoomOut?1.15:1/1.15);v.a=anchor-pos*next;v.b=v.a+next;S.range[S.mode]='';markRange();schedule()},{passive:false});
function markRange(){$('wb-ranges').querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',b.textContent===S.range[S.mode]))}
window.addEventListener('live-quotes',e=>{S.live=e.detail;renderTitle()});
new ResizeObserver(schedule).observe(plot);setupAssets();renderControls();schedule();

const feeds=document.getElementById('feeds');
if(feeds){const tabs=feeds.querySelectorAll('[data-feed-tab]'),pages=feeds.querySelectorAll('[data-feed]');
  tabs.forEach(b=>b.addEventListener('click',()=>{tabs.forEach(o=>o.setAttribute('aria-pressed',o===b));pages.forEach(p=>{p.hidden=p.dataset.feed!==b.dataset.feedTab})}));
  const filter=document.getElementById('news-filter'),empty=document.getElementById('news-empty');
  if(filter)filter.addEventListener('change',()=>{const want=' '+filter.value+' ';let shown=0;feeds.querySelectorAll('#news-body tr').forEach(r=>{const ok=!filter.value||r.dataset.tags.includes(want);r.hidden=!ok;if(ok)shown++});empty.hidden=shown>0})}
})();
'''


def esc(value):
    return html.escape(str(value), quote=True)


def compact_number(value):
    return float(f'{value:.7g}')


def asset_row(asset_id, name, group, kind, rows):
    return {'id': asset_id, 'name': name, 'group': group, 'kind': kind,
            'd': [(dt.date.fromisoformat(r[0]) - dt.date(1970, 1, 1)).days for r in rows],
            'o': [compact_number(r[1]) for r in rows], 'h': [compact_number(r[2]) for r in rows],
            'l': [compact_number(r[3]) for r in rows], 'c': [compact_number(r[4]) for r in rows],
            'v': [compact_number(r[5]) for r in rows]}


def day_number(value):
    return (dt.date.fromisoformat(str(value)) - dt.date(1970, 1, 1)).days


def chart_payload(candles, traditional, rates, defaults, forecasts=None):
    assets = [asset_row(coin, coin, 'Crypto', 'usd', rows) for coin, rows in candles.items()]
    assets += [asset_row(key, spec['name'], 'Traditional', spec['kind'], spec['rows'])
               for key, spec in traditional.items()]
    known = {asset['id'] for asset in assets}
    forecast_end = None
    for asset in assets:
        rows = (forecasts or {}).get(asset['id'])
        if rows:
            asset['fc'] = [[day_number(r['date']), compact_number(r['median']), compact_number(r['p05']), compact_number(r['p95'])] for r in rows]
            forecast_end = max(forecast_end or 0, asset['fc'][-1][0])
    return {'assets': assets, 'rates': rates, 'hues': HUES, 'forecastEnd': forecast_end,
            'currencies': [c for c in CHART_CURRENCIES if c in rates],
            'defaults': [c for c in defaults if c in known]}


CHART_HTML = ('<section class="panel" id="wb"><div class="wb-head"><div><h2 id="wb-title"></h2>'
              '<p id="wb-sub">Compare coins and traditional assets side by side</p></div>'
              '<div class="ranges" id="wb-mode" role="group" aria-label="Chart view"></div></div>'
              '<div class="wb-controls"><label id="wb-coin-box" hidden>Coin <select id="wb-coin"></select></label>'
              '<label>Currency <select id="wb-cur"></select></label>'
              '<div class="ranges" id="wb-ranges" role="group" aria-label="Time range"></div></div>'
              '<div id="wb-assets"></div><div id="wb-toggles"></div>'
              '<div class="legend" id="wb-legend"></div><div class="plot" id="wb-plot"><canvas id="wb-canvas"></canvas></div></section>')


def badge(kind, label):
    return f'<span class="wb-badge {esc(kind)}"><i></i>{esc(label)}</span>'


def table_html(headers, rows, body_id='', css='terms news'):
    head = ''.join('<th>' + esc(h) + '</th>' for h in headers)
    identity = f' id="{body_id}"' if body_id else ''
    return f'<div class="scroll"><table class="{css}"><thead><tr>{head}</tr></thead><tbody{identity}>{rows}</tbody></table></div>'


def news_page(news, filter_coins):
    if not news:
        return '<p>No headlines are available right now.</p>'
    rows = ''
    for item in news:
        tags = ' '.join([*item['coins'], *item.get('topics', [])])
        mood = item.get('sentiment')
        rows += (f'<tr data-tags=" {esc(tags)} "><td>{esc(item["published"][:16].replace("T", " "))} UTC</td>'
                 f'<td><a href="{esc(item["url"])}" target="_blank" rel="noopener noreferrer">{esc(item["title"])}</a></td>'
                 f'<td>{badge(mood, mood.capitalize()) if mood else ""}</td><td>{esc(", ".join(item["coins"]))}</td><td>{esc(item["source"])}</td></tr>')
    options = '<option value="">All news</option><option>BlackRock</option>' + ''.join(f'<option>{esc(c)}</option>' for c in filter_coins)
    return (f'<label class="feed-filter">Filter <select id="news-filter">{options}</select></label>'
            '<p>Sentiment is estimated from each headline\'s wording.</p>'
            + table_html(['Time', 'Headline', 'Sentiment', 'Coins', 'Source'], rows, 'news-body', 'terms news news-table')
            + '<p id="news-empty" hidden>No recent headlines for this selection.</p>')


def calendar_page(events):
    if not events:
        return '<p>The economic calendar is not available right now.</p>'
    rows = ''
    for event in events:
        impact = event['impact'].lower()
        rows += (f'<tr><td>{esc(event["when"])} UTC</td><td>{esc(event["title"])}</td><td>{esc(event["country"])}</td>'
                 f'<td>{badge(impact, event["impact"])}</td><td>{esc(event["forecast"] or "n/a")}</td><td>{esc(event["previous"] or "n/a")}</td></tr>')
    return table_html(['Date', 'Event', 'Country', 'Impact', 'Forecast', 'Previous'], rows)


def large(value):
    for limit, suffix in ((1e12, 'T'), (1e9, 'B'), (1e6, 'M')):
        if value >= limit:
            return f'${value / limit:.2f}{suffix}'
    return f'${value:,.0f}'


def tile(name, value, note='', tone=''):
    return (f'<div class="tile"><span>{esc(name)}</span><strong class="{esc(tone)}">{esc(value)}</strong>'
            + (f'<small>{esc(note)}</small>' if note else '') + '</div>')


def signed_tone(value):
    return 'up' if value > 0 else 'down' if value < 0 else ''


def market_page(market):
    tiles = ''
    mood = market.get('fear_greed')
    if mood:
        tiles += tile(f'Fear & Greed · {mood["label"]}', str(mood['value']))
    world = market.get('global') or {}
    if world.get('btc_dominance') is not None:
        tiles += tile('BTC dominance', f'{world["btc_dominance"]:.2f}%')
    if world.get('total_market_cap'):
        tiles += tile('Total crypto market cap', large(world['total_market_cap']))
    macro = market.get('macro') or {}
    dollar = macro.get('DXY')
    if dollar:
        average = dollar.get('average_20')
        trend = '' if not average else 'Rising' if dollar['value'] > average else 'Falling'
        tiles += tile(f'DXY trend · {trend}' if trend else 'DXY trend', f'{dollar["value"]:,.2f}')
    stocks = macro.get('S&P 500')
    if stocks:
        change = stocks['value'] / stocks['previous'] - 1
        tiles += tile('S&P 500 daily change', f'{change:+.2%}', '', signed_tone(change))
    return (f'<div class="tiles">{tiles}</div><p>For information only. Not financial advice.</p>'
            if tiles else '<p>Market data is not available right now.</p>')


def feeds_html(market, filter_coins):
    tabs = [('market', 'Market Data', market_page(market)),
            ('macro', 'Macro Events', calendar_page(market.get('calendar'))),
            ('news', 'Crypto News', news_page(market.get('news'), filter_coins))]
    buttons = ''.join(f'<button type="button" data-feed-tab="{key}" aria-pressed="{"true" if not i else "false"}">{esc(label)}</button>'
                      for i, (key, label, _) in enumerate(tabs))
    pages = ''.join(f'<div data-feed="{key}"{" hidden" if i else ""}>{body}</div>' for i, (key, _, body) in enumerate(tabs))
    return f'<section class="panel" id="feeds"><h2>News and data</h2><div class="ranges feed-tabs" role="group" aria-label="Feeds">{buttons}</div>{pages}</section>'


def payload_script(payload):
    text = json.dumps(payload, separators=(',', ':')).replace('<', '\\u003c')
    return f'<script type="application/json" id="wb-data">{text}</script>'
