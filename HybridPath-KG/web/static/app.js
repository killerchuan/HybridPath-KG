const $ = (s) => document.querySelector(s);
const examples = [];
let health = null;

const methodNames = {
  full: "Full HybridPath", hybrid_fixed_llm: "混合 + LLM + 检索", hybrid_fixed_llm_no_retrieval: "混合 + LLM",
  hybrid_fixed_lexical_retrieval: "混合 + 对比检索", hybrid_fixed_lexical: "混合搜索", mcts_lexical: "MCTS",
  ga_lexical: "GA", astar_lexical: "A*", shortest: "最短跳数"
};
const esc = (v) => String(v ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const pct = (v, digits=2) => `${(100*v).toFixed(digits)}%`;

async function init(){
  try{
    const [h,e] = await Promise.all([fetch("/api/health").then(r=>r.json()),fetch("/api/examples").then(r=>r.json())]);
    health=h; examples.push(...e.examples);
    $("#healthText").textContent = `服务在线 · ${h.graph.entities} 实体 / ${h.graph.triples} 三元组 · 校准已加载`;
    if(h.full_method){
      $("#metricHits").textContent = pct(h.full_method.hits1);
      $("#metricMrr").textContent = h.full_method.mrr.toFixed(4);
    }
    const select=$("#exampleSelect");
    select.innerHTML=examples.map((x,i)=>`<option value="${i}">${esc(x.id)} · ${esc(x.source)} → ${esc(x.target)}</option>`).join("");
    const params=new URLSearchParams(location.search);
    let index=examples.findIndex(x=>x.id===(params.get("id")||""));
    if(index<0)index=0;
    select.value=String(index); fillExample(index);
    if(params.get("run")==="1")setTimeout(runReason,120);
  }catch(err){
    $("#healthText").textContent="服务连接失败："+err.message;
  }
}

function fillExample(i){
  const x=examples[Number(i)]; if(!x)return;
  $("#sourceInput").value=x.source; $("#targetInput").value=x.target; $("#questionInput").value=x.question;
  $("#hopsSelect").value=String(x.hop_count);
}

async function runReason(){
  const payload={
    source:$("#sourceInput").value.trim(), target:$("#targetInput").value.trim(), question:$("#questionInput").value.trim(),
    method:$("#methodSelect").value, max_hops:Number($("#hopsSelect").value), simulations:Number($("#simInput").value||100)
  };
  if(!payload.source||!payload.target||!payload.question){alert("请填写源实体、目标实体和问题");return;}
  $("#emptyState").classList.add("hidden"); $("#resultContent").classList.add("hidden"); $("#loadingState").classList.remove("hidden");
  $("#runButton").disabled=true;
  try{
    const response=await fetch("/api/reason",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(payload)});
    const data=await response.json(); if(!response.ok)throw new Error(data.error||"推理失败");
    renderResult(data);
  }catch(err){
    $("#resultContent").innerHTML=`<div class="warning-box">调用失败：${esc(err.message)}</div>`;
  }finally{
    $("#loadingState").classList.add("hidden"); $("#resultContent").classList.remove("hidden"); $("#runButton").disabled=false;
  }
}

function renderPath(row){
  return `<div class="path-flow">${row.entities.map((name,i)=>{
    const cls=i===0?"start":i===row.entities.length-1?"target":"";
    const label=i===0?"源实体":i===row.entities.length-1?"目标实体":"中间实体";
    let html=`<div class="node ${cls}"><small>${label}</small><strong>${esc(name)}</strong></div>`;
    if(i<row.relations.length)html+=`<div class="edge"><span>${esc(row.relations[i])}</span></div>`;
    return html;
  }).join("")}</div>`;
}

function renderResult(data){
  const rows=data.candidates||[];
  if(!rows.length){$("#resultContent").innerHTML=`<div class="warning-box">当前跳数限制内没有可达路径，请增加跳数或检查实体名称。</div>`;return;}
  const top=rows[0], stats=data.stats||{}, probability=top.probability;
  const abstained=Boolean(stats.abstained);
  const warning=data.warning?`<div class="warning-box">${esc(data.warning)}</div>`:"";
  const confidence=probability===undefined?"—":probability.toFixed(4);
  const confidenceLabel=abstained?"低于阈值 · 建议人工复核":"置信度通过";
  const badges=[
    `<span class="badge ok">逐边图谱校验通过</span>`,
    `<span class="badge info">${esc(methodNames[data.executed_method]||data.executed_method)}</span>`,
    probability===undefined?"":`<span class="badge ${abstained?"warn":"ok"}">${abstained?"需人工复核":"高置信度"}</span>`
  ].join("");
  const candidates=rows.slice(0,6).map((r,i)=>`<div class="candidate"><div class="rank">${i+1}</div><div class="candidate-main"><strong>${esc(r.verbalization)}</strong><small>${esc((r.origins||[]).join(" · "))}${r.probability!==undefined?" · p="+r.probability.toFixed(4):""}</small></div><div class="candidate-score"><b>${r.score.toFixed(4)}</b><br>score</div></div>`).join("");
  const priorEntries=Object.entries(data.prior||{}).sort((a,b)=>b[1]-a[1]).slice(0,6);
  const priorHtml=priorEntries.map(([name,value])=>`<div class="progress-row"><div class="progress-label"><span>${esc(name)}</span><span>${(Number(value)*100).toFixed(1)}</span></div><div class="progress-track"><div class="progress-fill" style="width:${Math.max(2,Math.min(100,Number(value)*100))}%"></div></div></div>`).join("");
  const retrieval=data.retrieval||{};
  const bestSeq=(retrieval.best_sequences||[]).slice(0,2).map(x=>`<div class="progress-row"><div class="progress-label"><span>${esc(x.relations.join(" → "))}</span><span>${(x.posterior*100).toFixed(1)}%</span></div><div class="progress-track"><div class="progress-fill" style="width:${Math.max(2,x.posterior*100)}%;background:linear-gradient(90deg,#a994ff,#ff8db3)"></div></div></div>`).join("");
  const astar=stats.astar||{}, mcts=stats.mcts||{}, ga=stats.ga||{};
  $("#resultContent").innerHTML=`
    <div class="result-head"><div><h2>${esc(data.source_name)} <span style="color:#537087">→</span> ${esc(data.target_name)}</h2><p class="result-question">${esc(data.question)}</p></div><div class="badge-row">${badges}</div></div>
    ${warning}
    ${abstained?`<div class="warning-box">校准置信度 ${confidence} 低于 0.45 的保守阈值。系统仍展示最佳证据链，但建议人工复核，以避免把语义不一致的捷径当成结论。</div>`:""}
    <div class="path-wrap">${renderPath(top)}</div>
    <div class="metric-grid">
      <div class="metric"><span>校准置信度</span><strong>${confidence}</strong><small>${confidenceLabel}</small></div>
      <div class="metric"><span>候选来源</span><strong style="font-size:13px">${esc((top.origins||[]).join(" + "))}</strong><small>${rows.length} 条去重候选路径</small></div>
      <div class="metric"><span>搜索展开量</span><strong>${stats.expanded_total??0}</strong><small>A* 展开 + MCTS 树节点</small></div>
      <div class="metric"><span>本次搜索耗时</span><strong>${Number(stats.total_runtime_ms||0).toFixed(2)}<span style="font-size:10px"> ms</span></strong><small>不含离线 LLM 推理</small></div>
    </div>
    <div class="result-columns">
      <div class="panel"><h3><i></i>候选证据链排序</h3>${candidates}</div>
      <div class="panel"><h3><i></i>语义与检索信号</h3><div style="font-size:10px;color:#829cb0;margin:0 0 9px">融合语义先验（Top 6 关系）</div>${priorHtml}${bestSeq?`<div style="font-size:10px;color:#829cb0;margin:14px 0 9px">对比检索的后验意图序列</div>${bestSeq}`:""}</div>
    </div>
    <div class="panel" style="margin-top:13px"><h3><i></i>三路求解轨迹</h3><div class="trace-grid">
      <div class="trace"><b>A* 启发式搜索</b><span>生成 ${astar.generated??"—"} 个状态，展开 ${astar.expanded??"—"} 次，优先级前沿保留 ${astar.frontier_remaining??"—"}。</span></div>
      <div class="trace"><b>MCTS 树搜索</b><span>${mcts.simulations??"—"} 次模拟，树中 ${mcts.tree_nodes??"—"} 个节点，发现 ${mcts.terminal_paths??"—"} 条终点路径。</span></div>
      <div class="trace"><b>遗传路径优化</b><span>${ga.generations??"—"} 代进化，种群 ${ga.population??"—"}，适应度评估 ${ga.fitness_evaluations??"—"} 次。</span></div>
    </div></div>`;
}

$("#exampleSelect").addEventListener("change",e=>fillExample(e.target.value));
$("#runButton").addEventListener("click",runReason);
$("#questionInput").addEventListener("keydown",e=>{if((e.ctrlKey||e.metaKey)&&e.key==="Enter")runReason();});
init();
