"""Build a self-contained per-run explorer using only the audited summary tables."""

import json

from analyze_checkpoints import OUT, read


def export():
    models = [{k: v if k=="arm" else float(v) for k,v in r.items()} for r in read(OUT/"models.csv")]
    picks = {r["arm"]+r["seed"]:int(r["step"]) for r in read(OUT/"oracle_by_run.csv")
             if r["rule"]=="constrained"}
    assert len(models)==240 and len(picks)==12
    page = HTML.replace("__MODELS__",json.dumps(models)).replace("__PICKS__",json.dumps(picks))
    (OUT/"explore.html").write_text(page, encoding="utf-8")


HTML = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Hopper-v5 · 训练过程与跨扰动泛化</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f5f8fb;color:#17344c;font:16px/1.6 "Microsoft YaHei",sans-serif}
main{max-width:1200px;margin:auto;padding:3vh 4vw}h1{font-size:clamp(22px,3vw,34px);margin:8px 0}p{margin:7px 0 16px}
small,footer,.sub{color:#536a7e;font-size:14px}.kicker{color:#00766b;letter-spacing:.1em;font-weight:700}
.controls,.panels,header{display:flex;gap:15px;flex-wrap:wrap;align-items:center}
header{justify-content:space-between}.controls{margin:22px 0}label{font-size:14px;flex:1}
select{background:white;border:1px solid #c9d7e2;border-radius:6px;padding:9px;color:#183a54;display:block;font:inherit;width:100%;min-width:140px}
section{flex:1;min-width:min(100%,420px);background:white;border:1px solid #dce6ed;padding:18px 16px;border-radius:10px}
h2{font-size:18px;margin:0 0 5px}strong{color:#00766b}svg{display:block;width:100%;font-family:inherit}
.status{padding:14px 17px;border-left:4px solid #00766b;background:#e0f2ee;margin:14px 0}
circle{cursor:pointer}circle:focus{outline:none;stroke:#183a54;stroke-width:3}
footer{margin-top:12px}summary{cursor:pointer}table{width:100%;border-collapse:collapse;text-align:right}
td,th{padding:6px 9px;border-bottom:1px solid #dce6ed;white-space:nowrap}tr.active{background:#dcefeb}
details{overflow:auto;margin:15px 0}summary{text-align:left;color:#264f72}
</style>
<main>
<div class="kicker">HOPPER-V5　/　12 次训练　/　240 个模型</div>
<h1>验证表现能预测模型在未见环境中的表现吗？</h1>
<p class="sub">选择一次训练查看它在不同阶段的表现。每个点代表一个模型，左右两图的橙色点对应同一步数。</p>
<div class="controls">
<label>训练组与种子<select id="run"></select></label>
<label>训练阶段<select id="stage"><option value="50000">全程 5–100 万步</option><option value="500000">后期 50–100 万步</option></select></label>
<label>横轴验证指标<select id="signal"></select></label>
<label>测试回报<select id="target"></select></label>
</div>
<div class="panels">
<section><header><h2>验证与测试的排序</h2><strong id="rho"></strong></header>
<small id="scatterInfo"></small><svg id="scatter" viewBox="0 0 500 305"></svg></section>
<section><header><h2>测试回报随训练步数的变化</h2><strong id="peak"></strong></header>
<small>横轴为训练步数（万），纵轴与左图相同</small><svg id="line" viewBox="0 0 500 305"></svg></section>
</div>
<div class="status" id="focusInfo"></div>
<p class="sub" id="note"></p>
<details><summary>查看当前训练的逐模型数据</summary><table><thead><tr><th>步数（万）</th><th>正常回报</th><th>OBS</th><th>ACT</th><th>正常完成率</th><th>测试回报</th></tr></thead><tbody id="detail"></tbody></table></details>
<footer>A、B 只用观测与动作噪声训练，C、D 混入 20% 正常样本。A、C 等权，B、D 动态加权。<br>
四类平均包含低摩擦、躯干增重、关节阻尼增大及随机推撞。每项测试共 60 回合。物理测试成绩仅用于事后分析。</footer>
</main>
<script>
const data=__MODELS__, picks=__PICKS__, el=id=>document.getElementById(id);
const signals={clean:'正常回报',obs:'观测噪声回报',act:'动作噪声回报',noise:'两类噪声平均回报',average:'综合评分',completion:'正常完成率',constrained:'约束后的排序',step:'训练步数（万）'};
const targets={unseen:'四类平均',FRIC:'低摩擦',MASS:'躯干增重',DAMP:'关节阻尼增大',RANDOM_PUSH:'随机推撞',PUSH:'定时推撞',UPHILL:'上坡',DOWNHILL:'下坡',NONE:'正常环境（对照）'};
for(const k of Object.keys(picks))el('run').add(new Option(k[0]+' 组 · 种子 '+k.slice(1),k));
for(const [k,v] of Object.entries(signals))el('signal').add(new Option(v,k));
for(const [k,v] of Object.entries(targets))el('target').add(new Option(v,k));
const num=x=>Math.round(x).toLocaleString('en-US');
function ranks(v){return v.map(x=>v.filter(z=>z<x).length+(v.filter(z=>z===x).length-v.length)/2)}
function corr(a,b){
 const x=ranks(a),y=ranks(b),dot=(u,v)=>u.reduce((s,w,i)=>s+w*v[i],0);
 const den=Math.sqrt(dot(x,x)*dot(y,y));return den?(dot(x,y)/den).toFixed(3):'无变化，未定义';
}
function show(step){
 for(const node of document.querySelectorAll('circle')){
  const on=+node.dataset.step===step;node.setAttribute('fill',on?'#c9531f':'#007c71');node.setAttribute('r',on?7:5);
 }
 for(const node of document.querySelectorAll('tbody tr'))node.classList.toggle('active',+node.dataset.step===step);
 const r=rows.find(v=>v.step===step);
 el('focusInfo').textContent=step/10000+' 万步　｜　正常验证回报 '+num(r.clean)+'　｜　噪声验证回报 '+num(r.noise)+'　｜　正常完成率 '+num(r.completion*100)+'%　｜　'+targets[target]+'测试回报 '+num(r[target]);
}
let rows,target;
function render(){
 const run=el('run').value, signal=el('signal').value, start=+el('stage').value;
 target=el('target').value;rows=data.filter(r=>r.arm+r.seed===run && r.step>=start);
 const X=rows.map(r=>signal==='step'?r.step/10000:r[signal]),Y=rows.map(r=>r[target]);
 const peak=rows[Y.indexOf(Math.max(...Y))].step;
 el('rho').textContent='ρ = '+corr(X,Y);
 el('peak').textContent='峰值在 '+peak/10000+' 万步';
 el('scatterInfo').textContent='横轴为'+signals[signal]+'，纵轴为'+targets[target]+'测试回报';
 el('note').textContent='鼠标移到点上或用 Tab 键查看模型。按综合评分加完成率约束，全程选中 '+picks[run]/10000+' 万步的模型。'+(picks[run]<start?'该模型在当前窗口之前。':'')+' ρ 按当前窗口内的 '+rows.length+' 个模型计算。';
 const top=Math.ceil(Math.max(...Y)/400)*400, bottom=Math.min(0,Math.floor(Math.min(...Y)/100)*100);
 for(const kind of ['scatter','line']){
  const line=kind==='line', xs=line?rows.map(r=>r.step/10000):X;
  const low=line?start/10000:Math.min(0,...xs);
  const high=line||signal==='step'?100:signal==='completion'?1:signal==='constrained'?20:Math.ceil(Math.max(...xs)/400)*400;
  const xx=x=>56+417*(x-low)/(high-low), yy=y=>260-235*(y-bottom)/(top-bottom);
  let svg='';
  for(let i=0;i<=4;i++){
   const u=line?(start===50000?[5,25,50,75,100]:[50,60,75,90,100])[i]:low+(high-low)*i/4,v=bottom+(top-bottom)*i/4;
   const label=!line&&signal==='completion'?num(100*u)+'%':Number(u.toFixed(1)).toLocaleString('en-US');
   svg+='<path stroke="#dae5ec" d="M56 '+yy(v)+'H473 M'+xx(u)+' 25V260"/><g font-size="12" fill="#47617a"><text x="48" y="'+(yy(v)+4)+'" text-anchor="end">'+num(v)+'</text><text x="'+xx(u)+'" y="282" text-anchor="middle">'+label+'</text></g>';
  }
  if(line)svg+='<polyline fill="none" stroke="#80a8bc" stroke-width="2" points="'+xs.map((v,i)=>xx(v)+','+yy(Y[i])).join(' ')+'"/>';
  svg+=rows.map((r,i)=>'<circle tabindex="0" aria-label="'+r.step/10000+' 万步，回报 '+num(Y[i])+'" data-step="'+r.step+'" cx="'+xx(xs[i])+'" cy="'+yy(Y[i])+'" r="5" stroke="white" fill="#007c71"/>').join('');
  el(kind).innerHTML=svg;
 }
 el('detail').innerHTML=rows.map(r=>'<tr data-step="'+r.step+'"><td>'+r.step/10000+'</td><td>'+num(r.clean)+'</td><td>'+num(r.obs)+'</td><td>'+num(r.act)+'</td><td>'+num(r.completion*100)+'%</td><td>'+num(r[target])+'</td></tr>').join('');
 for(const n of document.querySelectorAll('[data-step]'))for(const type of ['pointerenter','focus','click'])n.addEventListener(type,()=>show(+n.dataset.step));
 show(picks[run]>=start?picks[run]:peak);
}
for(const field of document.querySelectorAll('select'))field.addEventListener('change',render);
render();
</script></html>"""


if __name__=="__main__":
    export()
