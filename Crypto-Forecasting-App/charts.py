"""Self-contained interactive HTML research report and close-based technicals."""
import csv
import datetime as dt
import html
import json
import math
import statistics as st
from pathlib import Path

COLORS=['#2962ff','#089981','#f7a600','#b388ff','#f23645','#26c6da','#e6da79','#81c784','#ff80ab','#ff8a65']
TRADING_COLORS={'close':'#26c6da','ma7':'#ffffff','ma30':'#ffeb3b','ma200':'#2979ff','support':'#22ab94','resistance':'#f23645',
                'rsi':'#b388ff','up':'#22ab94','down':'#f23645','forecast':'#b388ff','band':'#7e57c2'}
HORIZONS=[('1W',7),('1M',30),('1Y',365),('2Y',730),('3Y',1095)]
TERMS=[
    ('Support','The lowest daily close of the prior 30 days. A level where price has recently stopped falling; it can break.'),
    ('Resistance','The highest daily close of the prior 30 days. A level where price has recently stopped rising; it can break.'),
    ('Moving average (MA7, MA30, MA200)','The average close of the last 7, 30 or 200 days. Shows the short, medium and long-term trend.'),
    ('RSI','Relative Strength Index over 14 days, from 0 to 100. Above 70 is often called overbought, below 30 oversold.'),
    ('Volume','The value traded on the day, as reported by Yahoo Finance.'),
    ('Market cap','Current price multiplied by circulating supply, as reported by Yahoo Finance.'),
    ('All-time high','The highest daily close in the full available price history. Intraday highs can be higher.'),
    ('Drawdown','How far the close sits below its all-time high to date.'),
    ('Volatility','How much daily prices move, measured over 30 days and annualized.'),
]

CSS=r'''
:root{--bg:#000;--panel:#000;--line:#242424;--text:#d1d4dc;--muted:#868993;--blue:#2962ff;--green:#22ab94;--red:#f23645}
html{color-scheme:dark;scrollbar-color:#333 #000}*{box-sizing:border-box}[hidden]{display:none!important}
body{background:var(--bg);color:var(--text);font:14px/1.55 -apple-system,BlinkMacSystemFont,"Trebuchet MS",Roboto,Ubuntu,sans-serif;margin:0}
main{max-width:1280px;margin:auto;padding:24px 16px}
h1{font-size:26px;font-weight:600;margin:0 0 12px;color:#fff}h2{font-size:16px;font-weight:600;margin:0 0 6px;color:#fff}
p{color:var(--muted);margin:6px 0 12px}.brand{margin:0 0 2px;font-size:12px}
.notice{background:#000;border:1px solid #4d4118;color:#f7c948;padding:10px 14px;border-radius:4px}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:4px;padding:16px;margin:12px 0}
.selector{display:flex;gap:10px;align-items:center;margin:20px 0 8px;font-weight:600;color:#fff}
select,input{background:var(--bg);color:var(--text);border:1px solid var(--line);border-radius:4px;padding:7px 9px;font:inherit;min-width:0}
select:focus,input:focus,button:focus-visible{outline:1px solid var(--blue);border-color:var(--blue)}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{padding:7px 10px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
th{color:var(--muted);font-weight:500;font-size:12px}th:first-child,td:first-child{text-align:left}
.terms td{white-space:normal;text-align:left}.terms td:first-child{white-space:nowrap;color:#fff}
.chart-head{display:flex;flex-wrap:wrap;gap:8px 16px;justify-content:space-between;align-items:center;margin:8px 0 4px}
.legend{display:flex;flex-wrap:wrap;gap:4px 14px;font-size:12px;color:var(--muted)}.legend i{display:inline-block;width:12px;height:2px;margin-right:5px;vertical-align:middle}
.ranges{display:flex;gap:2px}.ranges button{background:none;border:0;border-radius:4px;color:var(--muted);cursor:pointer;font:inherit;font-size:12px;padding:4px 9px}
.ranges button:hover{background:var(--line);color:var(--text)}.ranges button[aria-pressed=true]{background:rgba(41,98,255,.2);color:#6c93ff}
.plot{position:relative}.plot svg{display:block;width:100%;height:auto}.plot text{fill:var(--muted);font-size:12px}.plot .halo{paint-order:stroke;stroke:#000;stroke-width:4px}
.empty{height:220px;display:flex;align-items:center;justify-content:center}
.tip{position:absolute;top:8px;background:#000;border:1px solid #444;border-radius:4px;color:var(--text);font-size:12px;padding:6px 9px;pointer-events:none;white-space:nowrap;z-index:2}
.tip b{display:block;color:#fff;font-weight:500}
.pf-form{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;align-items:end;margin:12px 0}
.pf-form label{display:grid;gap:4px;font-size:12px;color:var(--muted)}
.btn{background:var(--blue);border:0;border-radius:4px;color:#fff;cursor:pointer;font:inherit;font-weight:600;padding:8px 14px}
.link{background:none;border:0;color:var(--muted);cursor:pointer;font:inherit;padding:0}.link:hover{color:var(--red)}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:10px;margin:12px 0}
.tile{background:var(--bg);border:1px solid var(--line);border-radius:4px;padding:10px 12px}.tile span{display:block;color:var(--muted);font-size:12px}.tile strong{font-size:19px;font-weight:600;color:#fff}.tile small{display:block;color:var(--muted);font-size:12px}
.tile strong.up,.up{color:var(--green)}.tile strong.down,.down{color:var(--red)}
.pf-error{color:var(--red);min-height:1.5em;margin:0}
#live-bar{position:sticky;top:0;z-index:5;display:flex;align-items:center;gap:14px;background:#000;border-bottom:1px solid var(--line);padding:8px 16px;font-size:12px}
#live-items{display:flex;gap:18px;overflow-x:auto;flex:1;min-width:0;scrollbar-width:thin}
.live-item{display:inline-flex;gap:6px;align-items:baseline;white-space:nowrap;font-variant-numeric:tabular-nums}.live-item b{color:#fff;font-weight:600}.live-item small{color:var(--muted);font-size:11px}
#live-stamp{color:var(--muted);white-space:nowrap}
'''

JS=r'''
(function(){
var book=JSON.parse(document.getElementById('report-data').textContent);
var RANGES=[['1W',7],['1M',30],['1Y',365],['2Y',730],['3Y',1095],['2030',0]];
var LEFT=12,RIGHT=900,TOP=14,BOTTOM=318,WIDTH=1000,HEIGHT=352,GRID='#1c1c1c',NS='http://www.w3.org/2000/svg';
function iso(d){return new Date(d*864e5).toISOString().slice(0,10)}
function price(v){var a=Math.abs(v);return v.toLocaleString('en-US',a>=1000?{maximumFractionDigits:0}:a>=1?{minimumFractionDigits:2,maximumFractionDigits:2}:{maximumSignificantDigits:4})}
function big(v){var a=Math.abs(v);return a>=1e12?(v/1e12).toFixed(2)+'T':a>=1e9?(v/1e9).toFixed(2)+'B':a>=1e6?(v/1e6).toFixed(2)+'M':a>=1e3?(v/1e3).toFixed(1)+'K':v.toFixed(0)}
function label(v,f,exact){return f==='pct'?(v*100).toFixed(1)+'%':exact?(f==='usd'?'$':'')+v.toFixed(4):f==='usd'?'$'+price(v):f==='big'?big(v):price(v)}
function isExact(low,high){return high>=.1&&(high-low)/high<.02}
function el(name,attrs,parent){var n=document.createElementNS(NS,name);for(var k in attrs)n.setAttribute(k,attrs[k]);if(parent)parent.appendChild(n);return n}
function text(parent,x,y,value,anchor,fill){var t=el('text',{x:x,y:y,'text-anchor':anchor||'start'},parent);if(fill)t.style.fill=fill;t.textContent=value;return t}
function halo(t){t.classList.add('halo');return t}
function empty(plot){var e=document.createElement('p');e.className='empty';e.textContent='No data points in this time range.';plot.appendChild(e)}
function visible(spec,days){
  var all=spec.series.reduce(function(m,s){return m.concat([s.points[0][0],s.points[s.points.length-1][0]])},[]);
  var low=Math.min.apply(null,all),high=Math.max.apply(null,all),start,end;
  if(spec.mode==='forward'){start=spec.origin;end=days?spec.origin+days:high}
  else if(days){end=spec.origin;start=end-days}else{start=low;end=high}
  return spec.series.map(function(s){
    var pts=s.points.filter(function(p){return p[0]>=start&&p[0]<=end});
    if(spec.rebase&&pts.length){var base=pts[0][1];pts=pts.map(function(p){return [p[0],p[1]/base*100]})}
    return {s:s,pts:pts}
  }).filter(function(v){return v.pts.length})
}
function hover(plot,svg,first,last,path,X,lookup){
  var cross=el('path',{stroke:'#787b86','stroke-dasharray':'3 3',visibility:'hidden'},svg),tip=document.createElement('div');
  tip.className='tip';tip.hidden=true;plot.appendChild(tip);
  function hide(){cross.setAttribute('visibility','hidden');tip.hidden=true}
  svg.addEventListener('mousemove',function(ev){
    var box=svg.getBoundingClientRect(),px=(ev.clientX-box.left)*WIDTH/box.width;
    if(px<LEFT||px>RIGHT){hide();return}
    var found=lookup(first+(px-LEFT)/(RIGHT-LEFT)*(last-first));
    cross.setAttribute('d','M'+X(found.day)+' '+path);cross.setAttribute('visibility','visible');
    tip.textContent='';var title=document.createElement('b');title.textContent=iso(found.day);tip.appendChild(title);
    found.lines.forEach(function(l){var row=document.createElement('div');row.textContent=l[0];row.style.color=l[1];tip.appendChild(row)});
    tip.hidden=false;var left=(ev.clientX-box.left)+14;if(left+tip.offsetWidth>box.width)left=ev.clientX-box.left-tip.offsetWidth-14;tip.style.left=left+'px'
  });
  svg.addEventListener('mouseleave',hide)
}
function draw(plot,spec,days){
  plot.textContent='';
  var view=visible(spec,days),stamps=[],values=[];
  view.forEach(function(v){v.pts.forEach(function(p){stamps.push(p[0]);values.push(p[1])})});
  var first=Math.min.apply(null,stamps),last=Math.max.apply(null,stamps);
  if(!view.length||first===last){empty(plot);return}
  var low=Math.min.apply(null,values),high=Math.max.apply(null,values),pad=(high-low||Math.abs(high)||1)*.08,i;
  high+=pad;low-=pad;var exact=isExact(low,high);
  function X(d){return LEFT+(RIGHT-LEFT)*(d-first)/(last-first)}
  function Y(v){return BOTTOM-(v-low)/(high-low)*(BOTTOM-TOP)}
  var svg=el('svg',{viewBox:'0 0 '+WIDTH+' '+HEIGHT,role:'img'},plot);
  for(i=0;i<5;i++){var v=low+(high-low)*i/4;el('path',{d:'M'+LEFT+' '+Y(v)+'H'+RIGHT,stroke:GRID},svg);text(svg,RIGHT+8,Y(v)+4,label(v,spec.fmt,exact))}
  for(i=0;i<6;i++){var d=Math.round(first+(last-first)*i/5);el('path',{d:'M'+X(d)+' '+TOP+'V'+BOTTOM,stroke:GRID},svg);text(svg,X(d),BOTTOM+20,iso(d),i===0?'start':i===5?'end':'middle')}
  view.forEach(function(v){
    var a={fill:'none',stroke:v.s.color,'stroke-width':v.s.dash?1.3:1.7,'stroke-linejoin':'round',points:v.pts.map(function(p){return X(p[0]).toFixed(1)+','+Y(p[1]).toFixed(1)}).join(' ')};
    if(v.s.dash)a['stroke-dasharray']='5 4';el('polyline',a,svg)
  });
  var head=view[0],tail=head.pts[head.pts.length-1],tagY=Y(tail[1]);
  el('rect',{x:RIGHT+2,y:tagY-10,width:92,height:20,rx:2,fill:head.s.color},svg);text(svg,RIGHT+8,tagY+4,label(tail[1],spec.fmt,exact),'start','#fff');
  hover(plot,svg,first,last,TOP+'V'+BOTTOM,X,function(day){
    function near(pts){return pts.reduce(function(b,p){return Math.abs(p[0]-day)<Math.abs(b[0]-day)?p:b})}
    var anchor=near(view.reduce(function(b,v){return v.pts.length>b.length?v.pts:b},[])),lines=[];
    view.forEach(function(v){var p=near(v.pts);if(Math.abs(p[0]-anchor[0])<=Math.max(7,(last-first)/40))lines.push([v.s.name+': '+label(p[1],spec.fmt,exact),v.s.color==='#2962ff'?'#6c93ff':v.s.color])});
    return {day:anchor[0],lines:lines}
  })
}
function trading(plot,spec,days){
  plot.textContent='';
  var rows=spec.rows,origin=spec.origin,colors=spec.colors,start=days?origin-days:rows[0][0],future=days?[]:spec.forecast,shown=[],values=[],i;
  for(i=0;i<rows.length;i++)if(rows[i][0]>=start&&rows[i][0]<=origin)shown.push(i);
  if(shown.length<2){empty(plot);return}
  var first=rows[shown[0]][0],last=future.length?future[future.length-1][0]:origin,P0=14,P1=318,R0=342,R1=422,V0=446,V1=526;
  shown.forEach(function(j){for(var c=1;c<=4;c++)if(rows[j][c]!==null)values.push(rows[j][c])});
  future.forEach(function(f){values.push(f[1],f[2],f[3])});
  [spec.support,spec.resistance].forEach(function(v){if(v!==null)values.push(v)});
  var low=Math.min.apply(null,values),high=Math.max.apply(null,values),pad=(high-low||Math.abs(high)||1)*.06;low-=pad;high+=pad;
  var exact=isExact(low,high);
  function X(d){return LEFT+(RIGHT-LEFT)*(d-first)/(last-first)}
  function Y(v){return P1-(v-low)/(high-low)*(P1-P0)}
  function R(v){return R1-v/100*(R1-R0)}
  var svg=el('svg',{viewBox:'0 0 '+WIDTH+' 552',role:'img'},plot);
  for(i=0;i<5;i++){var v=low+(high-low)*i/4;el('path',{d:'M'+LEFT+' '+Y(v)+'H'+RIGHT,stroke:GRID},svg);text(svg,RIGHT+8,Y(v)+4,label(v,'usd',exact))}
  for(i=0;i<6;i++){var d=Math.round(first+(last-first)*i/5),x=X(d);el('path',{d:'M'+x+' '+P0+'V'+P1+'M'+x+' '+R0+'V'+R1+'M'+x+' '+V0+'V'+V1,stroke:GRID},svg);text(svg,x,V1+20,iso(d),i===0?'start':i===5?'end':'middle')}
  [P1,R0,R1,V0,V1].forEach(function(y){el('path',{d:'M'+LEFT+' '+y+'H'+RIGHT,stroke:'#333'},svg)});
  function line(c,color,w){var pts=[];shown.forEach(function(j){var val=rows[j][c];if(val!==null)pts.push(X(rows[j][0]).toFixed(1)+','+(c===5?R(val):Y(val)).toFixed(1))});if(pts.length)el('polyline',{fill:'none',stroke:color,'stroke-width':w,'stroke-linejoin':'round',points:pts.join(' ')},svg)}
  function level(val,name,color){if(val===null)return;var y=Y(val);el('path',{d:'M'+LEFT+' '+y+'H'+RIGHT,stroke:color,'stroke-dasharray':'6 4','stroke-width':1.3},svg)}
  function forecast(c,color){if(future.length)el('polyline',{fill:'none',stroke:color,'stroke-width':1.4,'stroke-dasharray':'5 4',points:future.map(function(f){return X(f[0]).toFixed(1)+','+Y(f[c]).toFixed(1)}).join(' ')},svg)}
  level(spec.support,'Support',colors.support);level(spec.resistance,'Resistance',colors.resistance);
  forecast(2,colors.band);forecast(3,colors.band);forecast(1,colors.forecast);
  line(4,colors.ma200,1.4);line(3,colors.ma30,1.4);line(2,colors.ma7,1.2);line(1,colors.close,1.8);
  [[spec.support,'Support',colors.support],[spec.resistance,'Resistance',colors.resistance]].forEach(function(l){if(l[0]!==null)halo(text(svg,RIGHT-6,Y(l[0])-5,l[1]+' '+label(l[0],'usd',exact),'end',l[2]))});
  halo(text(svg,LEFT+6,P0+15,spec.info));
  var tail=rows[shown[shown.length-1]],tagY=Y(tail[1]);
  el('rect',{x:RIGHT+2,y:tagY-10,width:92,height:20,rx:2,fill:colors.close},svg);text(svg,RIGHT+8,tagY+4,label(tail[1],'usd',exact),'start','#000');
  [[70,colors.resistance,'Overbought 70'],[30,colors.support,'Oversold 30']].forEach(function(l){var y=R(l[0]);el('path',{d:'M'+LEFT+' '+y+'H'+RIGHT,stroke:l[1],'stroke-width':1.1},svg);text(svg,RIGHT+8,y+4,String(l[0]))});
  text(svg,RIGHT+8,R0+10,'100');text(svg,RIGHT+8,R1,'0');
  line(5,colors.rsi,1.5);
  [[70,colors.resistance,'Overbought 70'],[30,colors.support,'Oversold 30']].forEach(function(l){halo(text(svg,RIGHT-6,R(l[0])-4,l[2],'end',l[1]))});
  halo(text(svg,LEFT+6,R0+14,'RSI (14)'+(tail[5]===null?'':'  '+tail[5].toFixed(1)),'start',colors.rsi));
  var vmax=shown.reduce(function(m,j){return Math.max(m,rows[j][6]||0)},0),width=Math.max(1,(RIGHT-LEFT)/(last-first+1)*.7);
  function barColor(j){return j===0||rows[j][1]>=rows[j-1][1]?colors.up:colors.down}
  if(vmax>0){shown.forEach(function(j){var val=rows[j][6];if(val){var h=val/vmax*(V1-V0-6);el('rect',{x:X(rows[j][0])-width/2,y:V1-h,width:width,height:h,fill:barColor(j)},svg)}});text(svg,RIGHT+8,V0+10,big(vmax))}
  halo(text(svg,LEFT+6,V0+14,'Volume'+(tail[6]===null?'':'  '+big(tail[6])),'start','#d1d4dc'));
  function show(val,fmt){return val===null?'n/a':fmt(val)}
  function usd(val){return label(val,'usd',exact)}
  hover(plot,svg,first,last,P0+'V'+V1,X,function(day){
    if(future.length&&day>origin){var f=future.reduce(function(b,p){return Math.abs(p[0]-day)<Math.abs(b[0]-day)?p:b});return {day:f[0],lines:[['Forecast median: '+usd(f[1]),colors.forecast],['Forecast P95: '+usd(f[3]),colors.band],['Forecast P05: '+usd(f[2]),colors.band]]}}
    var best=shown[0];shown.forEach(function(j){if(Math.abs(rows[j][0]-day)<Math.abs(rows[best][0]-day))best=j});
    var r=rows[best];
    return {day:r[0],lines:[['Price: '+usd(r[1]),colors.close],['MA7: '+show(r[2],usd),colors.ma7],['MA30: '+show(r[3],usd),colors.ma30],['MA200: '+show(r[4],usd),colors.ma200],['RSI: '+show(r[5],function(x){return x.toFixed(1)}),colors.rsi],['Volume: '+show(r[6],big),barColor(best)]]}
  })
}
function setup(box){
  var spec=book.charts[+box.dataset.chart],head=document.createElement('div'),legend=document.createElement('div'),bar=document.createElement('div'),plot=document.createElement('div');
  head.className='chart-head';legend.className='legend';bar.className='ranges';plot.className='plot';bar.setAttribute('role','group');bar.setAttribute('aria-label','Time range');
  spec.series.forEach(function(s){var item=document.createElement('span'),mark=document.createElement('i');if(s.dash){mark.style.borderTop='2px dashed '+s.color;mark.style.height='0'}else{mark.style.background=s.color}item.appendChild(mark);item.appendChild(document.createTextNode(s.name));legend.appendChild(item)});
  var paint=spec.kind==='trading'?trading:draw;
  RANGES.forEach(function(r){var b=document.createElement('button');b.type='button';b.textContent=r[0];b.setAttribute('aria-pressed',r[0]==='1Y');
    b.addEventListener('click',function(){bar.querySelectorAll('button').forEach(function(o){o.setAttribute('aria-pressed',o===b)});paint(plot,spec,r[1])});bar.appendChild(b)});
  head.appendChild(legend);head.appendChild(bar);box.appendChild(head);box.appendChild(plot);box.dataset.ready='1';paint(plot,spec,365)
}
function init(){document.querySelectorAll('.chart:not([data-ready])').forEach(function(box){if(!box.closest('[hidden]'))setup(box)})}
document.getElementById('coin').addEventListener('change',function(){var c=this.value;document.querySelectorAll('.coin').forEach(function(s){s.hidden=s.dataset.coin!==c});init()});
init();

var live=book.live,liveItems=document.getElementById('live-items'),liveStamp=document.getElementById('live-stamp');
var liveIds=live.order.map(function(c){return live.ids[c]}).filter(Boolean);
function paintLive(data,stamp){
  liveItems.textContent='';
  live.order.forEach(function(c){
    var d=data[c]||live.fallback[c],item=document.createElement('span'),name=document.createElement('b'),now=document.createElement('span');
    item.className='live-item';name.textContent=c;now.textContent='$'+price(d.price);item.appendChild(name);item.appendChild(now);
    if(typeof d.change==='number'){var ch=document.createElement('span');ch.className=d.change>0?'up':d.change<0?'down':'';ch.textContent=(d.change>0?'+':'')+d.change.toFixed(2)+'%';item.appendChild(ch)}
    if(d.cap>0){var cap=document.createElement('small');cap.textContent='MC $'+big(d.cap);item.appendChild(cap)}
    liveItems.appendChild(item)
  });
  liveStamp.textContent=stamp
}
function showDownloaded(){paintLive({},'Last close '+live.asOf)}
function pollLive(){
  if(!liveIds.length)return;
  var control=new AbortController(),timer=setTimeout(function(){control.abort()},15000);
  fetch('https://api.coingecko.com/api/v3/simple/price?ids='+liveIds.join(',')+'&vs_currencies=usd&include_24hr_change=true&include_market_cap=true',{signal:control.signal,cache:'no-store'})
    .then(function(r){if(!r.ok)throw new Error('unavailable');return r.json()})
    .then(function(json){
      var data={},found=0;
      live.order.forEach(function(c){var q=json[live.ids[c]];if(q&&q.usd>0){data[c]={price:q.usd,change:q.usd_24h_change,cap:q.usd_market_cap};found++}});
      if(!found)throw new Error('empty');
      paintLive(data,'Live '+new Date().toLocaleTimeString([],{hour:'2-digit',minute:'2-digit'}))
    })
    .catch(showDownloaded)
    .then(function(){clearTimeout(timer)})
}
showDownloaded();pollLive();setInterval(pollLive,60000);

var pf=book.portfolio,KEY='crypto-report-positions-v1',positions=[],$=function(id){return document.getElementById(id)};
function money(v,cur){return v===null?'n/a':(v<0?'-':'')+(cur==='CHF'?'CHF ':'$')+price(Math.abs(v))}
function signed(v,cur){return v===null?'n/a':(v>0?'+':'')+money(v,cur)}
function chf(v){return pf.usdChf?v*pf.usdChf:null}
function tone(v){return v>0?'up':v<0?'down':''}
function save(){try{localStorage.setItem(KEY,JSON.stringify(positions))}catch(e){}}
function valid(p){return p&&pf.prices[p.coin]&&p.amount>0&&p.buy>0&&(p.cur==='USD'||(p.cur==='CHF'&&pf.usdChf))}
try{positions=(JSON.parse(localStorage.getItem(KEY))||[]).filter(valid)}catch(e){positions=[]}
function cell(tr,value,cls){var td=document.createElement('td');td.textContent=value;if(cls)td.className=cls;tr.appendChild(td);return td}
function tile(parent,name,value,cls,sub){var t=document.createElement('div'),a=document.createElement('span'),b=document.createElement('strong');t.className='tile';a.textContent=name;b.textContent=value;if(cls)b.className=cls;t.appendChild(a);t.appendChild(b);if(sub){var s=document.createElement('small');s.textContent=sub;t.appendChild(s)}parent.appendChild(t)}
function render(){
  var body=$('pf-body'),tiles=$('pf-tiles'),totalValue=0,totalCost=0;body.textContent='';tiles.textContent='';$('pf-result').hidden=!positions.length;
  positions.forEach(function(p,i){
    var now=pf.prices[p.coin],value=p.amount*now,cost=p.amount*(p.cur==='CHF'?p.buy/pf.usdChf:p.buy),gain=value-cost,pct=gain/cost,tr=document.createElement('tr'),c=tone(gain);
    totalValue+=value;totalCost+=cost;cell(tr,p.coin);cell(tr,p.amount.toLocaleString('en-US',{maximumFractionDigits:8}));cell(tr,money(p.buy,p.cur));cell(tr,money(now,'USD'));cell(tr,money(value,'USD'));cell(tr,money(chf(value),'CHF'));
    cell(tr,signed(gain,'USD'),c);cell(tr,signed(chf(gain),'CHF'),c);cell(tr,(pct>0?'+':'')+(pct*100).toFixed(2)+'%',c);
    var act=cell(tr,''),rm=document.createElement('button');rm.type='button';rm.className='link';rm.textContent='Remove';rm.setAttribute('aria-label','Remove '+p.coin+' position');rm.addEventListener('click',function(){positions.splice(i,1);save();render()});act.appendChild(rm);body.appendChild(tr)
  });
  if(positions.length){var gain=totalValue-totalCost,c=tone(gain),pct=gain/totalCost;
    tile(tiles,'Current value',money(totalValue,'USD'),'',money(chf(totalValue),'CHF'));
    tile(tiles,'Total cost',money(totalCost,'USD'),'',money(chf(totalCost),'CHF'));
    tile(tiles,'Unrealised gain/loss',signed(gain,'USD'),c,signed(chf(gain),'CHF'));
    tile(tiles,'Profit/loss',(pct>0?'+':'')+(pct*100).toFixed(2)+'%',c,'of total cost')}
}
$('pf-form').addEventListener('submit',function(ev){
  ev.preventDefault();var p={coin:$('pf-coin').value,amount:parseFloat($('pf-amount').value),buy:parseFloat($('pf-buy').value),cur:$('pf-cur').value};
  if(!valid(p)){$('pf-error').textContent='Enter an amount and an average buy price greater than zero.';return}
  $('pf-error').textContent='';positions.push(p);save();render();$('pf-amount').value='';$('pf-buy').value='';$('pf-amount').focus()
});
render();
})();
'''


def esc(value):
    return html.escape(str(value),quote=True)


def day_number(value):
    return (dt.date.fromisoformat(str(value))-dt.date(1970,1,1)).days


def money(value):
    if value is None:
        return 'n/a'
    size=abs(value)
    if size==0:
        return '$0'
    # Fixed notation keeps very small prices such as SHIB readable.
    return f'${value:,.0f}' if size>=1000 else f'${value:,.2f}' if size>=1 else f'${value:.{3-math.floor(math.log10(size))}f}'


def big_money(value):
    if not value:
        return 'n/a'
    for limit,suffix in ((1e12,'T'),(1e9,'B'),(1e6,'M'),(1e3,'K')):
        if value>=limit:
            return f'${value/limit:.2f}{suffix}'
    return f'${value:,.0f}'


def technicals(prices,peak=0):
    # peak carries the highest close from before the first date of prices.
    dates=list(prices)
    values=list(prices.values())
    avg_gain=avg_loss=None
    output=[]
    def average(i,date,days):
        return st.mean(values[i-days+1:i+1]) if i>=days-1 and (date-dates[i-days+1]).days==days-1 else None
    for i,(date,close) in enumerate(zip(dates,values)):
        peak=max(peak,close)
        contiguous= i>=200 and (date-dates[i-200]).days==200
        sma7=average(i,date,7)
        sma30=average(i,date,30)
        sma50=average(i,date,50)
        sma200=average(i,date,200)
        prior=values[i-30:i] if i>=30 and (date-dates[i-30]).days==30 else []
        ret=math.log(close/values[i-1]) if i and (date-dates[i-1]).days==1 else None
        if ret is None:
            avg_gain=avg_loss=None
        elif i>=14 and (date-dates[i-14]).days==14:
            if avg_gain is None:
                changes=[values[k]-values[k-1] for k in range(i-13,i+1)]
                avg_gain=st.mean(max(c,0) for c in changes)
                avg_loss=st.mean(max(-c,0) for c in changes)
            else:
                change=close-values[i-1]
                avg_gain=(13*avg_gain+max(change,0))/14
                avg_loss=(13*avg_loss+max(-change,0))/14
        rsi=None if avg_gain is None else (50 if avg_gain==avg_loss==0 else
             100 if avg_loss==0 else 100-100/(1+avg_gain/avg_loss))
        returns=[math.log(values[k]/values[k-1]) for k in range(max(1,i-29),i+1)]
        vol=st.pstdev(returns)*math.sqrt(365) if i>=30 and prior else None
        support=min(prior) if prior else None
        resistance=max(prior) if prior else None
        trend='insufficient_history'
        if sma50 is not None and sma200 is not None:
            trend='bullish_alignment' if close>sma50>sma200 else (
                  'bearish_alignment' if close<sma50<sma200 else 'mixed_alignment')
        output.append({'date':str(date),'close':close,'sma7':sma7,'sma30':sma30,'sma50':sma50,'sma200':sma200,
            'prior_30_close_support':support,'prior_30_close_resistance':resistance,
            'drawdown':close/peak-1,'annualized_volatility_30d':vol,'rsi14_wilder':rsi,
            'trend_label':trend,
            'range_status':'above_prior_range' if resistance and close>resistance else (
                'below_prior_range' if support and close<support else 'within_range' if prior else 'unknown')})
    return output


def table(headers,rows,css=''):
    return f'<div class="scroll"><table class="{css}"><thead><tr>'+''.join('<th>'+esc(h)+'</th>' for h in headers)+\
        '</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+esc(v)+'</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table></div>'


def panel(title,body,note=''):
    return '<section class="panel"><h2>'+esc(title)+'</h2>'+('<p>'+esc(note)+'</p>' if note else '')+body+'</section>'


def portfolio_form(coin_names,usd_chf,as_of):
    options=''.join(f'<option>{esc(c)}</option>' for c in coin_names)
    chf_option='<option>CHF</option>' if usd_chf else ''
    rate=f' 1 USD = {usd_chf:.4f} CHF.' if usd_chf else ' The CHF rate could not be downloaded, so CHF values are unavailable.'
    return '<section class="panel" id="portfolio"><h2>My portfolio</h2>'\
        f'<p>Valued at the daily close of {esc(as_of)}, not a live price.{esc(rate)} Your positions stay on this computer and are never uploaded.</p>'\
        '<form class="pf-form" id="pf-form" novalidate>'\
        f'<label>Coin<select id="pf-coin">{options}</select></label>'\
        '<label>Amount held<input id="pf-amount" type="number" min="0" step="any" inputmode="decimal" placeholder="0.5"></label>'\
        '<label>Average buy price<input id="pf-buy" type="number" min="0" step="any" inputmode="decimal" placeholder="40000"></label>'\
        f'<label>Buy price currency<select id="pf-cur"><option>USD</option>{chf_option}</select></label>'\
        '<button class="btn" type="submit">Add position</button></form><p class="pf-error" id="pf-error" role="alert"></p>'\
        '<div id="pf-result" hidden><div class="tiles" id="pf-tiles"></div><div class="scroll"><table><thead><tr>'+\
        ''.join('<th>'+esc(h)+'</th>' for h in ['Coin','Amount held','Average buy price','Current price','Current value (USD)','Current value (CHF)',
                                                 'Unrealised gain/loss (USD)','Unrealised gain/loss (CHF)','Profit/loss %',''])+\
        '</tr></thead><tbody id="pf-body"></tbody></table></div></div></section>'


def report(prices,gold,m2,holdings,backtests,metrics,paths,long_paths,out,synthetic=False,coin_yearends=None,portfolio_label='Randomized example positions',market=None,volumes=None,coin_forecasts=None,coingecko_ids=None):
    out=Path(out)
    market=market or {}
    volumes=volumes or {}
    coin_forecasts=coin_forecasts or {}
    market_coins=market.get('coins',{})
    usd_chf=market.get('usd_chf')
    coin_names=list(prices)  # Keeps the order set in config.json.
    common=sorted(set.intersection(*(set(p) for p in prices.values())))
    if not common:
        raise ValueError('No common dates for chart comparison')
    specs=[]

    def chart(series,fmt='num',mode='history',rebase=False,origin=None):
        # Each series is (name, [(ISO date, finite number), ...], optional style).
        clean=[]
        for index,item in enumerate(series):
            style=item[2] if len(item)>2 else {}
            points=[[day_number(d),float(f'{v:.6g}')] for d,v in item[1] if v is not None and math.isfinite(v)]
            if points:
                clean.append({'name':item[0],'points':points,'color':style.get('color',COLORS[index%len(COLORS)]),
                              'dash':style.get('dash',False)})
        if not clean:
            return '<p>No observations for this chart.</p>'
        start=day_number(origin) if origin else max(s['points'][-1][0] for s in clean)
        specs.append({'series':clean,'fmt':fmt,'mode':mode,'rebase':rebase,'origin':start})
        return f'<div class="chart" data-chart="{len(specs)-1}"></div>'

    def sig(value):
        return None if value is None or not math.isfinite(value) else float(f'{value:.6g}')

    def trading_chart(data,volume_points,forecast,info):
        # One panel: price with overlays, then RSI, then volume, on a shared time axis.
        rows=[[day_number(r['date']),sig(r['close']),sig(r['sma7']),sig(r['sma30']),sig(r['sma200']),sig(r['rsi14_wilder']),
               sig(volume_points.get(dt.date.fromisoformat(r['date'])))] for r in data]
        path=[]
        if forecast:
            path=[[rows[-1][0],rows[-1][1],rows[-1][1],rows[-1][1]]]+\
                 [[day_number(r['date']),sig(r['median']),sig(r['p05']),sig(r['p95'])] for r in forecast]
        c=TRADING_COLORS
        legend=[('Close',c['close'],False),('MA7',c['ma7'],False),('MA30',c['ma30'],False),('MA200',c['ma200'],False),
                ('Support',c['support'],True),('Resistance',c['resistance'],True)]
        if forecast:
            legend+=[('Forecast median',c['forecast'],True),('Forecast P05-P95',c['band'],True)]
        specs.append({'kind':'trading','rows':rows,'forecast':path,'origin':rows[-1][0],'colors':c,'info':info,
                      'support':sig(data[-1]['prior_30_close_support']),'resistance':sig(data[-1]['prior_30_close_resistance']),
                      'series':[{'name':n,'color':color,'dash':dash} for n,color,dash in legend]})
        return f'<div class="chart" data-chart="{len(specs)-1}"></div>'

    latest_close={c:p[max(p)] for c,p in prices.items()}
    as_of=str(common[-1])
    body=portfolio_form(coin_names,usd_chf,as_of)

    def by_horizon(coin):
        rows={row['day']:row for row in coin_forecasts.get(coin,[])}
        chosen=[(label,rows[day]) for label,day in HORIZONS if day in rows]
        if rows:
            chosen.append(('2030',rows[max(rows)]))
        return chosen

    if coin_forecasts:
        labels=[label for label,_ in by_horizon(coin_names[0])]
        rows=[]
        for coin in coin_names:
            now=latest_close[coin]
            rows.append([coin,money(now)]+[f'{money(row["median"])} ({row["median"]/now-1:+.0%})' for _,row in by_horizon(coin)])
        body+=panel('Forecast — predicted price by time range',table(['Coin','Current price']+labels,rows),
            'Median of 200 scenarios that replay blocks of historical daily returns, shown with the change from the current price. Based on past behaviour, so strong past years pull these numbers up. It is not a reliable price target or financial advice.')
    body+='<label class="selector">Inspect coin <select id="coin">'+''.join(f'<option>{esc(c)}</option>' for c in coin_names)+'</select></label>'
    for index,(coin,p) in enumerate(prices.items()):
        info=market_coins.get(coin,{})
        data=technicals(p,info.get('peak_before_start',0))
        with (out/(coin+'_technicals.csv')).open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
        body+=f'<div class="coin" data-coin="{esc(coin)}"'+(' hidden' if index else '')+'>'
        latest=data[-1]
        def stat(field,fmt=money):
            return 'n/a' if latest[field] is None else fmt(latest[field])
        volume_points=volumes.get(coin,{})
        ath=info.get('ath_close') or max(p.values())
        ath_date=info.get('ath_date') or str(max(p,key=p.get))
        rsi='n/a' if latest['rsi14_wilder'] is None else f'{latest["rsi14_wilder"]:.1f}'
        percent=lambda value:f'{value:.1%}'
        body+=panel(coin+' — technical snapshot',table(['Term','Value'],[
            ['As of',latest['date']],['Close',money(latest['close'])],
            ['Support (30-day low)',stat('prior_30_close_support')],['Resistance (30-day high)',stat('prior_30_close_resistance')],
            ['MA7',stat('sma7')],['MA30',stat('sma30')],['MA200',stat('sma200')],['RSI (14)',rsi],
            ['Volume',big_money(volume_points.get(max(p))) if volume_points else 'n/a'],['Market cap',big_money(info.get('market_cap'))],
            ['All-time high (daily close)',f'{money(ath)} on {ath_date}'],['Drawdown from all-time high',stat('drawdown',percent)],
            ['Volatility (30-day, annualized)',stat('annualized_volatility_30d',percent)],
            ['Trend heuristic',latest['trend_label']],['Prior 30-close range',latest['range_status']]]),
            'Heuristic labels describe the chart; they are not validated buy/sell recommendations.')
        forecast=coin_forecasts.get(coin,[])
        info=f'All-time high {money(ath)}  |  Drawdown {stat("drawdown",percent)}  |  Volatility {stat("annualized_volatility_30d",percent)}  |  Market cap {big_money(info.get("market_cap"))}'
        body+=panel(coin+' — price, moving averages, support, resistance, RSI and volume',trading_chart(data,volume_points,forecast,info),
            'Support and resistance are the lowest and highest of the prior 30 daily closes. They are not guaranteed reversal levels. The 2030 view adds the forecast range.')
        for title,field,fmt,note in [
            ('Drawdown from all-time high','drawdown','pct','Distance of each close below the all-time high to date.'),
            ('Volatility (30-day, annualized)','annualized_volatility_30d','pct','Volatility uses a 365-day crypto annualization.')]:
            body+=panel(coin+' — '+title,chart([(title,[(row['date'],row[field]) for row in data])],fmt),note)
        for label,results in backtests[coin].items():
            body+=panel(coin+' — '+label+' holdout returns',chart([
                ('Actual',[(row['date'],row['actual_return']) for row in results]),
                ('Model',[(row['date'],row['model_return']) for row in results])],'pct'),
                'Log returns, not prices. Errors are evaluated only on chronological held-out observations.')
            errors=[(row['date'],row['model_return']-row['actual_return']) for row in results]
            body+=panel(coin+' — prediction error',chart([('Predicted minus actual log return',errors)],'pct'))
        if forecast:
            now=latest['close']
            body+=panel(coin+' — forecast by time range',table(['Time range','Date','Low (P05)','Forecast (median)','High (P95)','Change vs current'],[
                [label,row['date'],money(row['p05']),money(row['median']),money(row['p95']),f'{row["median"]/now-1:+.1%}'] for label,row in by_horizon(coin)]),
                'P05 to P95 is the range of the middle 90% of historical-resampling scenarios, not a calibrated confidence interval.')
            start=(latest['date'],now)
            body+=panel(coin+' — forecast price range',chart([
                ('Forecast median',[start]+[(r['date'],r['median']) for r in forecast],{'color':'#d1d4dc'}),
                ('Forecast P95',[start]+[(r['date'],r['p95']) for r in forecast],{'color':'#22ab94','dash':True}),
                ('Forecast P05',[start]+[(r['date'],r['p05']) for r in forecast],{'color':'#f23645','dash':True})],'usd',mode='forward',origin=latest['date']),
                'Time range buttons look forward from the latest close.')
        body+='</div>'
    normalized=[(c,[(str(d),prices[c][d]) for d in common]) for c in coin_names]
    body+=panel('Relative price performance',chart(normalized,'num',rebase=True),
        'Every coin starts at 100 on the first day of the selected range. Fixed present-day asset selection creates survivorship bias.')
    rows=[]
    daily_returns={c:{d:math.log(v/p[d-dt.timedelta(days=1)]) for d,v in p.items()
                      if d-dt.timedelta(days=1) in p} for c,p in prices.items()}
    for a in coin_names:
        values=[]
        for b in coin_names:
            dates=sorted(set(daily_returns[a]) & set(daily_returns[b]))
            x=[daily_returns[a][d] for d in dates]
            y=[daily_returns[b][d] for d in dates]
            corr=st.correlation(x,y) if len(dates)>=3 and st.pstdev(x)>0 and st.pstdev(y)>0 else None
            values.append('n/a' if corr is None else f'{corr:.2f} (n={len(dates)})')
        rows.append([a]+values)
    body+=panel('Daily log-return correlations',table(['Coin']+coin_names,rows),
        'Pairwise overlapping dates; different cells can use different periods. Co-movement is not guaranteed diversification.')
    body+=panel('Historical forecasting scores',table(['Coin','Feature set','Model','N','Return MAE','Return RMSE'],[
        [row['coin'],row['features'],row['model'],row['n'],f'{row["return_mae"]:.5f}',f'{row["return_rmse"]:.5f}'] for row in metrics]),
        'Compare each model with zero-return persistence and historical mean. No trading returns are inferred.')
    # Macro series each get a separate scale rather than misleading dual axes.
    body+=panel('Gold proxy — GLD adjusted ETF close',chart([('GLD adjusted USD',[(str(d),v) for d,v in gold.items()])],'usd'),
        'ETF proxy, not physical spot gold. Weekends and market hours differ from crypto.')
    body+=panel('US M2 money supply',chart([('M2SL billions USD',[(str(d),v) for d,v in m2.items() if common[0]<=d<=common[-1]])],'num'),
        'Monthly, seasonally adjusted, latest revised observations. Not global M2 or proof of causation. See macro_correlations.csv for growth-rate comparisons.')
    start=long_paths[0]['date']
    body+=panel('Example portfolio scenarios through 2030',chart([
        (label,[(row['date'],row[field]) for row in long_paths],style) for label,field,style in [
            ('Median','median',{'color':'#d1d4dc'}),('P95','p95',{'color':'#22ab94','dash':True}),('P05','p05',{'color':'#f23645','dash':True})]],'usd',mode='forward',origin=start),
        'USD portfolio value looking forward from the latest close. Marginal percentiles from joint block resampling, not calibrated prediction intervals. No future crisis, gold or money-supply path is known.')
    body+=panel(portfolio_label,table(['Coin','Weight','USD value at valuation','Units'],[
        [c,f'{v["weight"]:.2%}',f'{v["allocation_usd"]:,.2f}',f'{v["units"]:.6f}'] for c,v in sorted(holdings.items())]),
        'Positions are valued at the common historical input close, not guaranteed live executable prices. Weights are descriptive, not recommended allocations.')
    body+=panel('Terminology',table(['Term','Meaning'],TERMS,'terms'))
    note='SYNTHETIC TEST PREVIEW — no real historical performance' if synthetic else 'Research output — inspect provenance and data quality before interpretation'
    def last_change(p):
        days=sorted(p)
        return (p[days[-1]]/p[days[-2]]-1)*100 if len(days)>1 else None
    fallback={c:{'price':latest_close[c],'change':last_change(prices[c]),'cap':market_coins.get(c,{}).get('market_cap')} for c in coin_names}
    live={'order':coin_names,'ids':coingecko_ids or {},'fallback':fallback,'asOf':as_of}
    payload=json.dumps({'charts':specs,'portfolio':{'prices':latest_close,'usdChf':usd_chf},'live':live},separators=(',',':')).replace('<','\\u003c')
    doc='<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Crypto Forecasting App</title><style>'+CSS+\
        '</style><div id="live-bar" aria-label="Live prices"><div id="live-items"></div><span id="live-stamp"></span></div><main><p class="brand">gresium / crypto portfolio research</p><h1>Market Structure &amp; Portfolio Scenarios</h1><div class="notice">'+esc(note)+\
        '</div><p>Dates reflect input files. Technical indicators summarize past closes; future paths are conditional historical-resampling scenarios.</p>'+body+\
        '</main><script type="application/json" id="report-data">'+payload+'</script><script>'+JS+'</script></html>'
    (out/'report.html').write_text(doc,encoding='utf-8')
