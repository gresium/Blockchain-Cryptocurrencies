"""Self-contained interactive HTML research report and close-based technicals."""
import csv
import datetime as dt
import html
import json
import math
import statistics as st
from pathlib import Path

import workbench

COLORS=['#2962ff','#089981','#f7a600','#b388ff','#f23645','#26c6da','#e6da79','#81c784','#ff80ab','#ff8a65']
TRADING_COLORS={'close':'#26c6da','ma7':'#ffffff','ma30':'#ffeb3b','ma200':'#2979ff','support':'#22ab94','resistance':'#f23645',
                'rsi':'#b388ff','up':'#22ab94','down':'#f23645','forecast':'#b388ff','band':'#7e57c2'}
HORIZONS=[('1W',7),('1M',30),('6M',182),('1Y',365),('2Y',730),('3Y',1095)]
TERMS=[
    ('Support','The lowest daily close of the prior 30 days. A level where price has recently stopped falling; it can break.'),
    ('Resistance','The highest daily close of the prior 30 days. A level where price has recently stopped rising; it can break.'),
    ('Moving average (MA7, MA30, MA200)','The average close of the last 7, 30 or 200 days. Shows the short, medium and long-term trend.'),
    ('RSI','Relative Strength Index over 14 days, from 0 to 100. Above 70 is often called overbought, below 30 oversold.'),
    ('Volume','The value traded on the day.'),
    ('MACD','The 12-day minus the 26-day exponential average of the close. Above its 9-day signal line means short-term momentum is rising.'),
    ('Bollinger Bands','The 20-day average plus and minus two standard deviations. Wider bands mean larger recent price swings.'),
    ('Market cap','Current price multiplied by circulating supply.'),
    ('Fear & Greed','A daily 0 to 100 crypto sentiment score. Low values mean fear, high values mean greed.'),
    ('DXY','The US Dollar Index, which measures the dollar against a basket of major currencies.'),
    ('All-time high','The highest daily close in the full available price history. Intraday highs can be higher.'),
    ('Drawdown','How far the close sits below its all-time high to date.'),
    ('Volatility','How much daily prices move, measured over 30 days and annualized.'),
    ('Trend heuristic','A simple trend label based on the close and its 50-day and 200-day averages.'),
    ('bullish_alignment','Bullish. The close is above the 50-day average, and the 50-day average is above the 200-day average.'),
    ('bearish_alignment','Bearish. The close is below the 50-day average, and the 50-day average is below the 200-day average.'),
    ('mixed_alignment','Neither bullish nor bearish. The close and its averages are not in a clear order.'),
    ('insufficient_history','There are not yet enough days of prices to calculate this.'),
    ('Prior 30-close range','Where the latest close sits compared with the previous 30 daily closes.'),
    ('within_range, above_prior_range, below_prior_range','Inside the previous 30-day range, above it (bullish breakout), or below it (bearish breakdown).'),
    ('Holdout','Past days kept out of the model while it was trained, so its forecasts can be tested fairly.'),
    ('Log return','A way of measuring a price change. For small moves it is almost the same as the percentage change.'),
    ('model_return','The forecast of the next day\'s return made by the app\'s model.'),
    ('zero_return','A simple benchmark that assumes the price will not change the next day.'),
    ('mean_return','A simple benchmark that assumes the next day will match the average daily return so far.'),
    ('price_only','The model uses only the coin\'s own past prices, with no outside data.'),
    ('Feature set','The group of inputs the model used, such as price_only.'),
    ('Model','The forecasting method in that row: model_return, zero_return or mean_return.'),
    ('N, n=','The number of days used in the calculation.'),
    ('Return MAE','Mean Absolute Error. The average size of the forecast miss on daily returns. Lower is better.'),
    ('Return RMSE','Root Mean Square Error. Like MAE, but large misses count more heavily. Lower is better.'),
    ('Correlation (pearson)','How closely two assets move together, from -1 (opposite) to 1 (identical). 0 means no clear link.'),
    ('Median, P05, P95','The median is the middle of 200 simulated price paths. P05 and P95 mark where 5% of paths fell below and 5% rose above, so 90% landed between them.'),
    ('Scenarios, block resampling','Future paths built by replaying random blocks of past daily returns across all coins together.'),
    ('Calibrated confidence interval','A range proven to contain the outcome at a stated rate. These forecast ranges have not been proven that way.'),
    ('Survivorship bias','Looking only at coins that still exist today, which makes past performance look better than it was.'),
    ('GLD','A fund that tracks the price of gold. Its market is closed on weekends.'),
    ('M2, M2SL','The US money supply: cash, deposits and similar balances, measured monthly.'),
    ('EMA','Exponential moving average. An average of the close that gives more weight to recent days.'),
    ('VWAP','Volume-weighted average price over the last 20 days. Days with more trading count more.'),
    ('Stochastic RSI','Shows where RSI sits within its own recent range, from 0 to 100. Above 80 is often called overbought, below 20 oversold.'),
    ('CCI','Commodity Channel Index. How far the typical price is from its 20-day average. Above 100 is strong, below -100 is weak.'),
    ('Williams %R','Where the close sits within the 14-day high to low range, from 0 to -100. Above -20 is often called overbought, below -80 oversold.'),
    ('ATR','Average True Range. The typical size of a daily price move over 14 days.'),
    ('Keltner Channels','Bands set two ATRs above and below the 20-day EMA. A close outside them is an unusually large move.'),
    ('OBV','On-Balance Volume. A running total that adds volume on up days and subtracts it on down days.'),
    ('Pivot Points','Reference levels from the previous month\'s high, low and close. P is the central level, R1 and R2 are above it, S1 and S2 are below it.'),
    ('Fibonacci','Retracement levels between the high and low of the visible period, at 23.6%, 38.2%, 50%, 61.8% and 78.6%.'),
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
.panel a{color:var(--text)}.panel a:hover{color:#fff}.news th{text-align:left}.pf-error{color:var(--red);min-height:1.5em;margin:0}.pf-preview{color:var(--text);min-height:1.5em;margin:0}
#live-bar{position:sticky;top:0;z-index:5;display:flex;align-items:center;gap:14px;background:#000;border-bottom:1px solid var(--line);padding:8px 16px;font-size:12px}
#live-items{display:flex;gap:18px;overflow-x:auto;flex:1;min-width:0;scrollbar-width:thin}
.live-item{display:inline-flex;gap:6px;align-items:baseline;white-space:nowrap;font-variant-numeric:tabular-nums}.live-item b{color:#fff;font-weight:600}.live-item small{color:var(--muted);font-size:11px}
#live-stamp{color:var(--muted);white-space:nowrap}
'''

JS=r'''
(function(){
var book=JSON.parse(document.getElementById('report-data').textContent);
var RANGES=[['1W',7],['1M',30],['6M',182],['1Y',365],['2Y',730],['3Y',1095],['2030',0]];
var LEFT=12,RIGHT=900,TOP=14,BOTTOM=318,WIDTH=1000,HEIGHT=352,GRID='#1c1c1c',NS='http://www.w3.org/2000/svg';
function iso(d){return new Date(d*864e5).toISOString().slice(0,10)}
function price(v){var a=Math.abs(v);return v.toLocaleString('en-US',a>=1000?{maximumFractionDigits:0}:a>=1?{minimumFractionDigits:2,maximumFractionDigits:2}:{maximumSignificantDigits:4})}
function big(v){var a=Math.abs(v);return a>=1e12?(v/1e12).toFixed(2)+'T':a>=1e9?(v/1e9).toFixed(2)+'B':a>=1e6?(v/1e6).toFixed(2)+'M':a>=1e3?(v/1e3).toFixed(1)+'K':v.toFixed(0)}
function label(v,f,exact){return f==='pct'?(v*100).toFixed(1)+'%':exact?(f==='usd'?'$':'')+v.toFixed(4):f==='usd'?'$'+price(v):f==='big'?big(v):price(v)}
function isExact(low,high){return high>=.1&&high<10&&(high-low)/high<.02}
function cash(v,cur){if(v===null||!isFinite(v))return 'n/a';var a=Math.abs(v),o={style:'currency',currency:cur};if(a>0&&a<1){o.minimumSignificantDigits=2;o.maximumSignificantDigits=4}return v.toLocaleString('en-US',o)}
function el(name,attrs,parent){var n=document.createElementNS(NS,name);for(var k in attrs)n.setAttribute(k,attrs[k]);if(parent)parent.appendChild(n);return n}
function text(parent,x,y,value,anchor,fill){var t=el('text',{x:x,y:y,'text-anchor':anchor||'start'},parent);if(fill)t.style.fill=fill;t.textContent=value;return t}
function halo(t){t.classList.add('halo');return t}
function empty(plot){var e=document.createElement('p');e.className='empty';e.textContent='No data points in this time range.';plot.appendChild(e)}
function visible(spec,days){
  var all=spec.series.reduce(function(m,s){return m.concat([s.points[0][0],s.points[s.points.length-1][0]])},[]);
  var low=Math.min.apply(null,all),high=Math.max.apply(null,all),start,end;
  if(spec.mode==='forward'){start=spec.origin;end=days?spec.origin+days:high}
  else if(days){end=spec.origin;start=end-days}else{start=low;end=high}
  return spec.series.filter(function(s){return !spec.picker||spec.active[s.name]}).map(function(s){
    var pts=s.points.filter(function(p){return p[0]>=start&&p[0]<=end});
    if(spec.rebase&&pts.length){var base=pts[0][1];pts=pts.map(function(p){return [p[0],p[1]/base*100,p[1]]})}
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
    view.forEach(function(v){var p=near(v.pts);if(Math.abs(p[0]-anchor[0])<=Math.max(7,(last-first)/40))lines.push([v.s.name+': '+label(p[1],spec.fmt,exact)+(spec.picker?'  ('+cash(p[2]*book.portfolio.rates[spec.cur],spec.cur)+')':''),v.s.color==='#2962ff'?'#6c93ff':v.s.color])});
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
function setupPicker(spec,box,repaint){
  spec.active={};spec.picker.defaults.forEach(function(n){spec.active[n]=true});spec.cur='USD';
  var chips=document.createElement('span'),wrap=document.createElement('span'),add=document.createElement('button'),menu=document.createElement('div'),cur=document.createElement('label'),select=document.createElement('select');
  chips.className='chips';wrap.className='chip-wrap';menu.className='chip-menu';menu.hidden=true;add.type='button';add.className='chip-add';add.textContent='+ Add coin';add.setAttribute('aria-expanded','false');cur.className='chip-cur';
  function close(){menu.hidden=true;add.setAttribute('aria-expanded','false')}
  function render(){
    chips.textContent='';menu.textContent='';
    spec.series.forEach(function(s){
      if(spec.active[s.name]){
        var chip=document.createElement('span'),dot=document.createElement('i'),x=document.createElement('button');
        chip.className='chip';dot.style.background=s.color;x.type='button';x.textContent='×';x.setAttribute('aria-label','Remove '+s.name);
        x.addEventListener('click',function(){delete spec.active[s.name];render();repaint()});
        chip.appendChild(dot);chip.appendChild(document.createTextNode(s.name));chip.appendChild(x);chips.appendChild(chip)
      }else{
        var item=document.createElement('button');item.type='button';item.textContent=s.name;
        item.addEventListener('click',function(){spec.active[s.name]=true;close();render();repaint()});menu.appendChild(item)
      }
    });
    wrap.hidden=!menu.children.length
  }
  add.addEventListener('click',function(ev){ev.stopPropagation();menu.hidden=!menu.hidden;add.setAttribute('aria-expanded',!menu.hidden)});
  document.addEventListener('click',function(ev){if(!wrap.contains(ev.target))close()});
  wrap.addEventListener('keydown',function(ev){if(ev.key==='Escape'){close();add.focus()}});
  Object.keys(book.portfolio.rates).forEach(function(c){var o=document.createElement('option');o.textContent=c;select.appendChild(o)});
  select.addEventListener('change',function(){spec.cur=this.value;repaint()});
  cur.appendChild(document.createTextNode('Currency '));cur.appendChild(select);wrap.appendChild(add);wrap.appendChild(menu);box.appendChild(chips);box.appendChild(wrap);box.appendChild(cur);render()
}
function setup(box){
  var spec=book.charts[+box.dataset.chart],head=document.createElement('div'),legend=document.createElement('div'),bar=document.createElement('div'),plot=document.createElement('div');
  head.className='chart-head';legend.className='legend';bar.className='ranges';plot.className='plot';bar.setAttribute('role','group');bar.setAttribute('aria-label','Time range');
  spec.days=365;
  if(spec.picker)setupPicker(spec,legend,function(){draw(plot,spec,spec.days)});
  else spec.series.forEach(function(s){var item=document.createElement('span'),mark=document.createElement('i');if(s.dash){mark.style.borderTop='2px dashed '+s.color;mark.style.height='0'}else{mark.style.background=s.color}item.appendChild(mark);item.appendChild(document.createTextNode(s.name));legend.appendChild(item)});
  var paint=spec.kind==='trading'?trading:draw;
  RANGES.forEach(function(r){var b=document.createElement('button');b.type='button';b.textContent=r[0];b.setAttribute('aria-pressed',r[0]==='1Y');
    b.addEventListener('click',function(){bar.querySelectorAll('button').forEach(function(o){o.setAttribute('aria-pressed',o===b)});spec.days=r[1];paint(plot,spec,r[1])});bar.appendChild(b)});
  head.appendChild(legend);head.appendChild(bar);box.appendChild(head);box.appendChild(plot);box.dataset.ready='1';paint(plot,spec,365)
}
function init(){document.querySelectorAll('.chart:not([data-ready])').forEach(function(box){if(!box.closest('[hidden]'))setup(box)})}
document.getElementById('coin').addEventListener('change',function(){var c=this.value;document.querySelectorAll('.coin').forEach(function(s){s.hidden=s.dataset.coin!==c});init()});
init();

var live=book.live,liveItems=document.getElementById('live-items'),liveStamp=document.getElementById('live-stamp');
var liveCoins=Object.keys(live.ids),liveQuotes=null,liveAt='';
function paintLive(data,stamp){
  liveItems.textContent='';
  live.order.forEach(function(c){
    var d=data[c]||live.fallback[c],item=document.createElement('span'),name=document.createElement('b'),now=document.createElement('span');
    item.className='live-item';name.textContent=c;now.textContent=cash(d.price,'USD');item.appendChild(name);item.appendChild(now);
    if(typeof d.change==='number'){var ch=document.createElement('span');ch.className=d.change>0?'up':d.change<0?'down':'';ch.textContent=(d.change>0?'+':'')+d.change.toFixed(2)+'%';item.appendChild(ch)}
    if(d.cap>0){var cap=document.createElement('small');cap.textContent='MC $'+big(d.cap);item.appendChild(cap)}
    liveItems.appendChild(item)
  });
  liveStamp.textContent=stamp
}
function showDownloaded(){paintLive({},'Last close '+live.asOf)}
function pollLive(){
  if(!liveCoins.length)return;
  var control=new AbortController(),timer=setTimeout(function(){control.abort()},15000);
  fetch('https://api.coingecko.com/api/v3/simple/price?ids='+liveCoins.map(function(c){return live.ids[c]}).join(',')+'&vs_currencies=usd&include_24hr_change=true&include_market_cap=true',{signal:control.signal,cache:'no-store'})
    .then(function(r){if(!r.ok)throw new Error('unavailable');return r.json()})
    .then(function(json){
      var data={},found=0;
      liveCoins.forEach(function(c){var q=json[live.ids[c]];if(q&&q.usd>0){data[c]={price:q.usd,change:q.usd_24h_change,cap:q.usd_market_cap||(live.fallback[c]||{}).cap};found++}});
      if(!found)throw new Error('empty');
      liveQuotes=data;liveAt=new Date().toLocaleTimeString([],{hour:'2-digit',minute:'2-digit'});
      paintLive(data,'Live '+liveAt);render();preview();window.dispatchEvent(new CustomEvent('live-quotes',{detail:data}))
    })
    .catch(function(){if(liveQuotes)paintLive(liveQuotes,'Live '+liveAt);else showDownloaded()})
    .then(function(){clearTimeout(timer)})
}
showDownloaded();pollLive();setInterval(pollLive,60000);

var pf=book.portfolio,KEY='crypto-report-positions-v1',SHOW_KEY='crypto-report-show-currency',positions=[],show='USD',$=function(id){return document.getElementById(id)};
function market(c){var q=liveQuotes&&liveQuotes[c];return q?q.price:pf.prices[c]}
function signed(v,cur){return (v>0?'+':'')+cash(v,cur)}
function percent(v){return (v>0?'+':'')+(v*100).toFixed(2)+'%'}
function quantity(v){return v.toLocaleString('en-US',{maximumFractionDigits:8})}
function tone(v){return v>0?'up':v<0?'down':''}
function save(){try{localStorage.setItem(KEY,JSON.stringify(positions));localStorage.setItem(SHOW_KEY,show)}catch(e){}}
function valid(p){return p&&pf.prices[p.coin]&&p.amount>0&&p.buy>0&&pf.rates[p.cur]>0}
// Accepts 75000, 75'000, 75 000, 75,000.50, 75.000,50 and 0,5. A lone separator before exactly
// three digits is either a decimal or a thousands mark: "near" picks the likelier one, otherwise the user is asked.
function readNumber(raw,near){
  var s=raw.trim(),n;
  if(!s)return {};
  if(/^\d{1,3}(?:[\s  '’]\d{3})+(?:[.,]\d+)?$/.test(s))s=s.replace(/[\s  '’]/g,'').replace(',','.');
  else if(/^\d{1,3}(?:,\d{3}){2,}$/.test(s)||/^\d{1,3}(?:,\d{3})+\.\d+$/.test(s))s=s.replace(/,/g,'');
  else if(/^\d{1,3}(?:\.\d{3}){2,}$/.test(s)||/^\d{1,3}(?:\.\d{3})+,\d+$/.test(s))s=s.replace(/\./g,'').replace(',','.');
  else if(/^[1-9]\d{0,2}[.,]\d{3}$/.test(s)){
    var decimal=parseFloat(s.replace(',','.')),whole=parseFloat(s.replace(/[.,]/,''));
    if(!near)return {error:'"'+s+'" is unclear. Type '+whole+' for the whole number, or '+decimal.toFixed(4)+' for the decimal.'};
    return {value:Math.abs(Math.log(decimal/near))<Math.abs(Math.log(whole/near))?decimal:whole}
  }
  else if(/^(?:\d+[.,]?\d*|[.,]\d+)$/.test(s))s=s.replace(',','.');
  else return {error:'"'+s+'" is not a number. Use digits, for example 0.5 or 75000.'};
  n=parseFloat(s);
  return n>0&&isFinite(n)?{value:n}:{error:'Enter a number greater than zero.'}
}
function draft(){
  var coin=$('pf-coin').value,cur=$('pf-cur').value;
  return {coin:coin,cur:cur,amount:readNumber($('pf-amount').value),buy:readNumber($('pf-buy').value,market(coin)*pf.rates[cur])}
}
function preview(){
  var d=draft(),amount=d.amount.value,buy=d.buy.value,text='';
  if(amount&&!d.buy.error){
    var worth=amount*market(d.coin)*pf.rates[d.cur];
    text=quantity(amount)+' '+d.coin+' is worth '+cash(worth,d.cur)+' now.';
    if(buy){var cost=amount*buy,gain=worth-cost;text+=' Bought at '+cash(buy,d.cur)+' each for '+cash(cost,d.cur)+'. Gain/loss '+signed(gain,d.cur)+' ('+percent(gain/cost)+').'}
    else text+=' Add your buy price to see the gain or loss.'
  }
  $('pf-preview').textContent=text
}
try{positions=(JSON.parse(localStorage.getItem(KEY))||[]).filter(valid);if(pf.rates[localStorage.getItem(SHOW_KEY)])show=localStorage.getItem(SHOW_KEY)}catch(e){positions=[]}
function cell(tr,value,cls){var td=document.createElement('td');td.textContent=value;if(cls)td.className=cls;tr.appendChild(td);return td}
function tile(parent,name,value,cls,sub){var t=document.createElement('div'),a=document.createElement('span'),b=document.createElement('strong');t.className='tile';a.textContent=name;b.textContent=value;if(cls)b.className=cls;t.appendChild(a);t.appendChild(b);if(sub){var s=document.createElement('small');s.textContent=sub;t.appendChild(s)}parent.appendChild(t)}
function render(){
  var body=$('pf-body'),tiles=$('pf-tiles'),rate=pf.rates[show],other=show!=='USD'?'USD':pf.rates.CHF?'CHF':null,totalValue=0,totalCost=0;body.textContent='';tiles.textContent='';$('pf-result').hidden=!positions.length;
  function also(v,sign){return other?(sign?signed:cash)(v*pf.rates[other],other):''}
  $('pf-source').textContent=(liveAt?'Live prices':'Last close prices')+' · Your data stays on this device';
  positions.forEach(function(p,i){
    var now=market(p.coin),value=p.amount*now,cost=p.amount*p.buy/pf.rates[p.cur],gain=value-cost,tr=document.createElement('tr'),c=tone(gain);
    totalValue+=value;totalCost+=cost;cell(tr,p.coin);cell(tr,quantity(p.amount));cell(tr,cash(p.buy,p.cur));cell(tr,cash(now*rate,show));cell(tr,cash(value*rate,show));
    cell(tr,signed(gain*rate,show),c);cell(tr,percent(gain/cost),c);
    var act=cell(tr,''),rm=document.createElement('button');rm.type='button';rm.className='link';rm.textContent='Remove';rm.setAttribute('aria-label','Remove '+p.coin+' position');rm.addEventListener('click',function(){positions.splice(i,1);save();render()});act.appendChild(rm);body.appendChild(tr)
  });
  if(positions.length){var gain=totalValue-totalCost,c=tone(gain);
    tile(tiles,'Current value',cash(totalValue*rate,show),'',also(totalValue));
    tile(tiles,'Total cost',cash(totalCost*rate,show),'',also(totalCost));
    tile(tiles,'Unrealised gain/loss',signed(gain*rate,show),c,also(gain,true));
    tile(tiles,'Profit/loss',percent(gain/totalCost),c,'of total cost')}
}
$('pf-form').addEventListener('submit',function(ev){
  ev.preventDefault();var d=draft(),message=d.amount.error||d.buy.error||(!d.amount.value?'Enter the amount you hold.':!d.buy.value?'Enter the average price you paid per coin.':'');
  $('pf-error').textContent=message;if(message)return;
  positions.push({coin:d.coin,amount:d.amount.value,buy:d.buy.value,cur:d.cur});save();render();$('pf-amount').value='';$('pf-buy').value='';preview();$('pf-amount').focus()
});
['pf-coin','pf-amount','pf-buy','pf-cur'].forEach(function(id){$(id).addEventListener('input',function(){$('pf-error').textContent='';preview()})});
$('pf-show').value=show;$('pf-show').addEventListener('change',function(){show=this.value;save();render()});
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
    ema12=ema26=macd_signal=None
    macd_days=0
    output=[]
    def average(i,date,days):
        return st.mean(values[i-days+1:i+1]) if i>=days-1 and (date-dates[i-days+1]).days==days-1 else None
    def ema(previous,value,span):
        return value if previous is None else previous+(value-previous)*2/(span+1)
    for i,(date,close) in enumerate(zip(dates,values)):
        peak=max(peak,close)
        if i and (date-dates[i-1]).days!=1:  # An average must not bridge missing days.
            ema12=ema26=macd_signal=None
            macd_days=0
        ema12,ema26=ema(ema12,close,12),ema(ema26,close,26)
        macd_days+=1
        macd=ema12-ema26 if macd_days>=26 else None
        if macd is not None:
            macd_signal=ema(macd_signal,macd,9)
        signal=macd_signal if macd_days>=34 else None
        sma20=average(i,date,20)
        band=2*st.pstdev(values[i-19:i+1]) if sma20 is not None else None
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
            'macd':macd,'macd_signal':signal,'bollinger_upper':None if band is None else sma20+band,
            'bollinger_lower':None if band is None else sma20-band,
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


def signed_money(value):
    return ('+' if value>=0 else '-')+money(abs(value))


def market_context(market):
    """One short line of sentiment and macro readings; sources that failed are left out."""
    parts=[]
    mood=market.get('fear_greed')
    if mood:
        parts.append(f'Fear & Greed {mood["value"]} ({mood["label"]})')
    for name,reading in market.get('macro',{}).items():
        value=reading['value']
        if name in ('US 10Y','US 3M'):
            parts.append(f'{name} {value:.2f}%')
        else:
            parts.append(f'{name} {value:,.2f} ({value/reading["previous"]-1:+.1%})')
    return '<p>'+esc('  ·  '.join(parts))+'</p>' if parts else ''


def portfolio_form(coin_names,currencies):
    options=''.join(f'<option>{esc(c)}</option>' for c in coin_names)
    money_options=''.join(f'<option>{esc(c)}</option>' for c in currencies)
    return '<section class="panel" id="portfolio"><h2>My portfolio</h2>'\
        '<p><span id="pf-source"></span></p>'\
        '<form class="pf-form" id="pf-form" novalidate autocomplete="off">'\
        f'<label>Coin<select id="pf-coin">{options}</select></label>'\
        '<label>Amount held<input id="pf-amount" type="text" inputmode="decimal" placeholder="0.5"></label>'\
        '<label>Average buy price<input id="pf-buy" type="text" inputmode="decimal" placeholder="75000"></label>'\
        f'<label>Buy price currency<select id="pf-cur">{money_options}</select></label>'\
        '<button class="btn" type="submit">Add position</button></form>'\
        '<p class="pf-preview" id="pf-preview" aria-live="polite"></p><p class="pf-error" id="pf-error" role="alert"></p>'\
        f'<div id="pf-result" hidden><label class="selector">Show values in <select id="pf-show">{money_options}</select></label>'\
        '<div class="tiles" id="pf-tiles"></div><div class="scroll"><table><thead><tr>'+\
        ''.join('<th>'+esc(h)+'</th>' for h in ['Coin','Amount held','Average buy price','Current price','Current value',
                                                 'Unrealised gain/loss','Profit/loss %',''])+\
        '</tr></thead><tbody id="pf-body"></tbody></table></div></div></section>'


def report(prices,gold,m2,holdings,backtests,metrics,paths,long_paths,out,synthetic=False,coin_yearends=None,portfolio_label='Randomized example positions',market=None,volumes=None,coin_forecasts=None,live_ids=None,candles=None,traditional=None,chart_defaults=()):
    out=Path(out)
    market=market or {}
    volumes=volumes or {}
    coin_forecasts=coin_forecasts or {}
    market_coins=market.get('coins',{})
    rates={'USD':1.0,**market.get('fx',{})}
    coin_names=list(prices)  # Keeps the order set in config.json.
    common=sorted(set.intersection(*(set(p) for p in prices.values())))
    if not common:
        raise ValueError('No common dates for chart comparison')
    specs=[]

    def chart(series,fmt='num',mode='history',rebase=False,origin=None,picker=None):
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
        specs.append({'series':clean,'fmt':fmt,'mode':mode,'rebase':rebase,'origin':start,'picker':picker})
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
    body=portfolio_form(coin_names,list(rates))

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
        body+=panel('Forecast — predicted price by time range',table(['Coin','Last close']+labels,rows),
            'Median of 200 scenarios that replay blocks of historical daily returns, shown with the change from the last daily close. Based on past behaviour, so strong past years pull these numbers up. It is not a reliable price target or financial advice.')
    chart_script=''
    if candles:
        body+=workbench.CHART_HTML
        chart_script=workbench.payload_script(workbench.chart_payload(candles,traditional or {},rates,chart_defaults,coin_forecasts))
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
        recent=market.get('stats',{}).get(coin,{})
        def change(field):
            return 'n/a' if recent.get(field) is None else f'{recent[field]:+.1f}%'
        body+=panel(coin+' — technical snapshot',table(['Term','Value'],[
            ['As of',latest['date']],['Close',money(latest['close'])],
            ['Support (30-day low)',stat('prior_30_close_support')],['Resistance (30-day high)',stat('prior_30_close_resistance')],
            ['MA7',stat('sma7')],['MA30',stat('sma30')],['MA200',stat('sma200')],['RSI (14)',rsi],
            ['MACD (12, 26, 9)',stat('macd',signed_money)],['MACD signal',stat('macd_signal',signed_money)],
            ['Bollinger Bands (20, 2)',stat('bollinger_lower')+' to '+stat('bollinger_upper')],
            ['24h low to high',money(recent.get('low_24h'))+' to '+money(recent.get('high_24h'))],
            ['7-day change',change('change_7d')],['30-day change',change('change_30d')],
            ['Volume',big_money(volume_points.get(max(p))) if volume_points else 'n/a'],['24h volume',big_money(recent.get('volume_24h'))],
            ['Market cap',big_money(info.get('market_cap'))],
            ['All-time high (daily close)',f'{money(ath)} on {ath_date}'],['Drawdown from all-time high',stat('drawdown',percent)],
            ['Volatility (30-day, annualized)',stat('annualized_volatility_30d',percent)],
            ['Trend heuristic',latest['trend_label']],['Prior 30-close range',latest['range_status']]]),
            'Heuristic labels describe the chart; they are not validated buy/sell recommendations.')
        forecast=coin_forecasts.get(coin,[])
        body+=panel(coin+' '+money(latest['close']),trading_chart(data,volume_points,forecast,''))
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
            body+=panel(coin+' — forecast by time range',table(['Time range','Date','Low (P05)','Forecast (median)','High (P95)','Change vs last close'],[
                [label,row['date'],money(row['p05']),money(row['median']),money(row['p95']),f'{row["median"]/now-1:+.1%}'] for label,row in by_horizon(coin)]),
                'P05 to P95 is the range of the middle 90% of historical-resampling scenarios, not a calibrated confidence interval.')
            start=(latest['date'],now)
            body+=panel(coin+' — forecast price range',chart([
                ('Forecast median',[start]+[(r['date'],r['median']) for r in forecast],{'color':'#d1d4dc'}),
                ('Forecast P95',[start]+[(r['date'],r['p95']) for r in forecast],{'color':'#22ab94','dash':True}),
                ('Forecast P05',[start]+[(r['date'],r['p05']) for r in forecast],{'color':'#f23645','dash':True})],'usd',mode='forward',origin=latest['date']),
                'Time range buttons look forward from the latest close.')
        body+='</div>'
    shown_first=[c for c in chart_defaults if c in coin_names] or coin_names[:3]
    slots=[*shown_first,*[c for c in coin_names if c not in shown_first]]
    normalized=[(c,[(str(d),prices[c][d]) for d in common],
                 {'color':workbench.HUES[slots.index(c)%len(workbench.HUES)],'dash':slots.index(c)>=len(workbench.HUES)}) for c in coin_names]
    body+=panel('Relative price performance',chart(normalized,'num',rebase=True,picker={'defaults':shown_first}),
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
    if candles:
        body+=workbench.feeds_html(market,list(candles))
    # Only fake-data test previews carry a banner; real reports have none.
    notice='<div class="notice">SYNTHETIC TEST PREVIEW — no real historical performance</div>' if synthetic else ''
    def last_change(p):
        days=sorted(p)
        return (p[days[-1]]/p[days[-2]]-1)*100 if len(days)>1 else None
    fallback={c:{'price':latest_close[c],'change':last_change(prices[c]),'cap':market_coins.get(c,{}).get('market_cap')} for c in coin_names}
    live={'order':coin_names,'ids':live_ids or {},'fallback':fallback,'asOf':as_of}
    payload=json.dumps({'charts':specs,'portfolio':{'prices':latest_close,'rates':rates},'live':live},separators=(',',':')).replace('<','\\u003c')
    doc='<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Crypto Portfolio Forecast</title><style>'+CSS+workbench.CSS+\
        '</style><div id="live-bar" aria-label="Live prices"><div id="live-items"></div><span id="live-stamp"></span></div><main><p class="brand">Crypto Portfolio Forecast</p><h1>Market Structure &amp; Portfolio Scenarios</h1>'+notice+\
        '<p>Dates reflect input files. Technical indicators summarize past closes; future paths are conditional historical-resampling scenarios.</p>'+market_context(market)+body+\
        '</main><script type="application/json" id="report-data">'+payload+'</script>'+chart_script+'<script>'+workbench.INDICATORS+JS+workbench.APP+'</script></html>'
    (out/'report.html').write_text(doc,encoding='utf-8')
