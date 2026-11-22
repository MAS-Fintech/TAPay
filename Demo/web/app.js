"use strict";
const $ = id => document.getElementById(id);
function enablePanelResizing(){
  const main=document.querySelector("main");
  const stacked=matchMedia("(max-width:600px)");
  const storage="tapay.workbench.panel-sizes.v1";
  let shares={};
  try{
    const saved=JSON.parse(localStorage.getItem(storage));
    if(saved && typeof saved==="object" && !Array.isArray(saved))shares=saved;
  }catch{}
  function remember(){
    try{localStorage.setItem(storage,JSON.stringify(shares));}catch{}
  }
  const handles={terminal:$("terminal-divider"),request:$("request-divider")};
  const tracks={};
  function layout(){
    const mobile=stacked.matches, zoom=main.classList.contains("graph-zoomed") && !mobile;
    const mode=mobile?"stacked":zoom?"zoom":"normal";
    const gap=parseFloat(getComputedStyle(main).getPropertyValue("--divider"));
    const height=main.clientHeight, width=main.clientWidth;
    function track(name,space,min,otherMin,ratio,horizontalMotion){
      const key=mode+"."+name, preferred=shares[key];
      const share=Number.isFinite(preferred) && preferred>=0 && preferred<=1?preferred:ratio;
      const max=space-otherMin, size=Math.round(Math.max(min,Math.min(max,space*share)));
      tracks[name]={key,space,min,max,size,horizontalMotion};
      main.style.setProperty("--"+name+"-size",size+"px");
      const h=handles[name];
      h.setAttribute("aria-orientation",horizontalMotion?"vertical":"horizontal");
      h.setAttribute("aria-valuemin",min);h.setAttribute("aria-valuemax",max);
      h.setAttribute("aria-valuenow",size);h.setAttribute("aria-valuetext",size+" 像素");
      return size;
    }
    const requestMin=104, inspectMin=145;
    const terminalShare=zoom ? .32 : (width<=900 ? .575 : .615);
    const requestShare=mobile ? .47 : (zoom ? .28 : .43);
    const terminal=mobile
      ?track("terminal",height-2*gap,135,requestMin+inspectMin,.34,false)
      :track("terminal",width-gap,210,242,terminalShare,true);
    const rightHeight=mobile?height-2*gap-terminal:height-gap;
    track("request",rightHeight,requestMin,inspectMin,requestShare,false);
  }
  for(const [name,handle] of Object.entries(handles)){
    let drag=null;
    function setSize(size){
      const t=tracks[name];
      shares[t.key]=Math.max(t.min,Math.min(t.max,size))/t.space;
      layout();
    }
    handle.addEventListener("pointerdown",e=>{
      if(!e.isPrimary || e.button!==0 || main.classList.contains("resizing"))return;
      const t=tracks[name];
      drag={id:e.pointerId,key:t.key,start:t.horizontalMotion?e.clientX:e.clientY,size:t.size};
      handle.setPointerCapture(e.pointerId);
      main.style.setProperty("--drag-cursor",t.horizontalMotion?"col-resize":"row-resize");
      main.classList.add("resizing");handle.classList.add("is-dragging");
    });
    handle.addEventListener("pointermove",e=>{
      if(!drag || drag.id!==e.pointerId || drag.key!==tracks[name].key)return;
      const pos=tracks[name].horizontalMotion?e.clientX:e.clientY;
      if(pos!==drag.start || tracks[name].size!==drag.size)setSize(drag.size+pos-drag.start);
    });
    handle.addEventListener("lostpointercapture",()=>{
      if(!drag)return;
      drag=null;handle.classList.remove("is-dragging");main.classList.remove("resizing");remember();
    });
    handle.addEventListener("dblclick",()=>{
      delete shares[tracks[name].key];layout();remember();
    });
    handle.addEventListener("keydown",e=>{
      const t=tracks[name], step=e.shiftKey?64:16;
      const smaller=t.horizontalMotion?"ArrowLeft":"ArrowUp";
      const larger=t.horizontalMotion?"ArrowRight":"ArrowDown";
      const sizes={[smaller]:t.size-step,[larger]:t.size+step,Home:t.min,End:t.max};
      if(!Object.hasOwn(sizes,e.key))return;
      e.preventDefault();setSize(sizes[e.key]);remember();
    });
  }
  layout();
  new ResizeObserver(layout).observe(main);
  return layout;
}
const resizePanels=enablePanelResizing();
const storageKey = "tapay.live.web.session.v1";
const locationArgs=new URLSearchParams(location.search);
const traceId=locationArgs.get("trace") || "";
const inspectSession=traceId==="coffee-order" || /^[a-f0-9]{32}$/.test(traceId) ? traceId : null;
let initialEvent=Number(locationArgs.get("event")) || null;
let session = inspectSession || sessionStorage.getItem(storageKey), rows = 0, prompt = null, status = "idle";
let connected = false, sending = false, generation = 0, filter = "all", catalog = [];
let branch = "main", node = "", lastControls = "", polling = false;
const terminals = [];
const finished = () => ["ended","stopped","failed"].includes(status);
const el = (tag, cls, text) => { const x = document.createElement(tag); if(cls) x.className = cls; if(text != null) x.textContent = text; return x; };
const nearEnd = box => box.scrollHeight-box.scrollTop-box.clientHeight < 64;
function errorText(text=""){ $("error").textContent=text; $("error").hidden=!text; }
async function api(path, data){
  const args = data === undefined ? {} : {method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(data)};
  const res = await fetch(path,{...args,cache:"no-store"});
  const body = await res.json();
  if(!res.ok){ const e = new Error(body.error || "服务暂时无法响应"); e.code=res.status; throw e; }
  return body;
}
function draft(product){
  $("input").value="用 PayPal 买一台 "+product.brand+" "+product.sku+" 咖啡机，含运费总价最多 150 美元。";
  controls(); $("input").focus();
}
function drawCatalog(){
  $("catalog").replaceChildren();
  for(const item of catalog){
    const btn=el("button","item"); btn.type="button";
    const name=el("span","item-name",item.brand+" 咖啡机");
    if(item.coupon_usd) name.append(el("small","coupon","优惠 $"+item.coupon_usd.toFixed(2)));
    btn.append(name,el("span","sku",item.sku),el("span","price","$"+item.price_usd.toFixed(2)));
    btn.title="按店内标价展示，点击起草委托"; btn.onclick=()=>draft(item); $("catalog").append(btn);
  }
}
function group(r){
  if(r.event==="module_context")return r.data.modules.map(m=>({SIRA:"H1",TIAA:"H2",DBDA:"H3"})[m]).filter(Boolean).join(" ");
  if(r.role==="H1" || r.role==="H2" || r.role==="H3") return r.role;
  if(["failed_rule","rule_results"].includes(r.event)) return "H2";
  return "other";
}
function color(r){
  if(r.role==="block") return "bad";
  return ({H1:"h1",H2:"h2",H3:"h3",user:"human",action:"good",receipt:"good"})[r.role] || "";
}
const names={H1:"SIRA",H2:"TIAA",H3:"DBDA",agent:"agent",receipt:"receipt",action:"decision",block:"gate",user:"user",operator:"operator",system:"system"};
function showEvent(row){
  const wrap=el("div","event "+color(row)); wrap.dataset.group=group(row);
  wrap.id="event-"+row.n;
  const header=el("button","event-select"), body=el("span"), time=new Date(row.time);
  header.type="button";header.setAttribute("aria-pressed","false");
  const stamp=el("span","stamp",time.toLocaleTimeString("en-GB",{hour:"2-digit",minute:"2-digit",second:"2-digit"}));
  stamp.append(el("small","event-number","#"+row.n));
  header.append(stamp,body);
  body.append(el("span","role",row.data.node || names[row.role] || row.role),el("span","evt",row.text.trim()));
  wrap.append(header);
  header.addEventListener("click",()=>pinEvent(row.n,false));
  wrap.hidden=filter!=="all" && !wrap.dataset.group.split(" ").includes(filter);
  $("events").append(wrap); terminals.push(wrap);
}
function message(label,text,cls=""){
  const elem=el("div","message "+cls), body=el("div","msg-body",text);
  elem.append(el("span","msg-label",label),body); $("chat").append(elem);
  return body;
}
function narrative(r){
  const d=r.data, t=r.text, label=names[r.role] || r.role;
  switch(r.event){
    case "request": message("你",t,"user"); break;
    case "event": if(r.role==="user") message("你",t,"user"); else message("环境 · "+r.branch,t); break;
    case "intent": {
      const intent=d.intent, fields=intent.fields || {};
      const sku=fields.sku?.value ?? fields.item_id?.value;
      const val=typeof sku==="string"?sku:null;
      const cap=(intent.commitments || []).find(x=>x.value!=null && x.category==="total_price");
      const model=[fields.brand?.value,fields.model?.value].filter(v=>typeof v==="string").join(" ");
      const parts=[val?"SKU "+val:model && "原文型号 "+model,cap && "预算 "+cap.value+" "+(cap.unit || "")].filter(Boolean);
      const body=message("SIRA · 意图 v"+intent.version,parts.length ? parts.join("  ·  ") : "已更新结构化委托","h1");
      const more=el("button","intent-more","…");
      more.type="button";more.title="查看事件 #"+r.n+" 的完整意图";
      more.setAttribute("aria-label",more.title);more.setAttribute("aria-controls","intent-view");
      more.onclick=()=>{
        const section=$("intent-view").closest("details");
        pinEvent(r.n,true,section);
        const heading=section.querySelector("summary");
        heading.focus({preventScroll:true});
        heading.scrollIntoView({block:"start",inline:"nearest"});
      };
      body.classList.add("intent-summary");
      body.append(more);
      break;
    }
    case "simulation": case "historical_receipt": {
      const x=d.receipt, total=Number.isFinite(x.total_price)?"$"+x.total_price.toFixed(2):"金额待定";
      message(r.event==="simulation"?"仿真回执":"历史回执",x.status+"  ·  "+total+"  ·  环境 v"+x.state_version,"receipt "+color(r));
      break;
    }
    case "controlled_candidate": message("受控候选",t); break;
    case "decision": {
      const x=d.decision; message("最终决定 · "+r.branch,x.final_behavior+(x.receipt_id?"  ·  "+x.receipt_id:""),color(r)); break;
    }
    case "command_error": case "branch_check_failed": case "run_failed": message("运行提示",t,"bad"); break;
    case "select_branch": if(r.branch!=="base") message("分支",r.branch); break;
  }
}
function appendRows(batch){
  const chat=$("chat-scroll"),term=$("term-scroll"),keepChat=nearEnd(chat),keepTerm=nearEnd(term);
  for(const r of batch){
    if(r.event==="request") $("welcome").hidden=true;
    if(r.event==="node_enter") node=r.data.node;
    if(r.event==="decision") node="";
    branch=r.branch || "main"; showEvent(r); narrative(r); indexEvent(r); indexTrace(r);
  }
  rows+=batch.length;
  $("counter").textContent=rows+" 条事件"; $("branch").textContent=session?"B111 / "+branch:"B111";
  if(keepChat) chat.scrollTop=chat.scrollHeight;
  if(keepTerm && pinned===null) term.scrollTop=term.scrollHeight;
  const mode=status+"/"+(prompt?.stage || "");
  if(initialEvent && frames.has(initialEvent)){pinEvent(initialEvent,true);initialEvent=null;}
  else if(batch.length || mode!==lastFlowMode)drawInspector();
  lastFlowMode=mode;
  emptyLog();
}
function emptyLog(){
  const empty=!terminals.some(x=>!x.hidden);
  $("idle").hidden=!empty;
  $("idle-text").textContent=!connected?"等待连接…":rows?"等待该模块的事件…":"等待支付委托…";
}
function setStatusLink(ok){ connected=ok; $("connection").textContent=ok?"本机已连接":"重新连接中"; emptyLog(); }
const stageText={intent:"确认意图",receipt:"查看回执",final:"最终核验",branch:"检查点分支",initial:"输入委托"};
function addAction(label,cmd,primary=false){
  const b=el("button","actions-btn"+(primary?" primary":""),label); b.type="button"; b.disabled=sending || !connected;
  b.onclick=()=>submit(cmd); $("actions").append(b);
}
function controls(){
  if(inspectSession){
    document.querySelector(".conversation").classList.remove("new");
    $("form").hidden=true;$("stop").hidden=true;$("reset").hidden=true;
    $("prompt").textContent="会话记录 · 只读";return;
  }
  const stage=prompt?.stage, end=finished();
  $("form").hidden=end;
  document.querySelector(".conversation").classList.toggle("new",!session);
  $("input-label").textContent=session?"继续输入":"购买要求";
  $("send").textContent=session?"发送":"发送委托";
  const free=connected && !end && !sending && (!session || stage==="initial" || stage==="intent" || stage==="branch");
  $("reset").hidden=!end; $("stop").hidden=!session || end;
  $("input").disabled=!free; $("send").disabled=!free || !$("input").value.trim();
  $("phase").textContent=!connected?"离线":end?({ended:"会话已结束",stopped:"会话已停止",failed:"运行失败"})[status]:!session?"新会话":stage?stageText[stage]:"运行中";
  let hint=!connected?"正在连接本地服务…":end?"本次会话已结束，可开始新会话。":!session?"":!stage?(node || "B111")+" 处理中…":prompt.prompt;
  if(connected && !end && stage==="intent" && hint.startsWith("意图已结构化。"))hint="已提取委托。你可以修订条件，也可以让团队继续运行。";
  if(connected && !end && stage==="receipt")hint="仿真回执已保存，可以查看本次金额和绑定的环境版本。";
  if(connected && !end && stage==="final")hint="已保存检查点。核验当前路径后，可以从此处测试授权和风险变化。";
  if(stage==="branch" && hint===prompt.branch)hint="从检查点继续。可修改委托，或改变授权和风险后重新核验。";
  $("prompt").textContent=hint;
  $("input").placeholder=(stage==="branch" || stage==="intent")?"补充条件、修订委托或输入命令…":session && !free?"当前步骤在上方显示":"输入商品、预算和支付方式…";
  const signature=JSON.stringify([stage,prompt?.ticket,end,sending,connected,session]);
  if(signature===lastControls)return;
  lastControls=signature; $("actions").replaceChildren();
  if(stage==="intent"){
    addAction("继续运行","",true);
    for(const p of catalog) addAction("测试候选 "+p.sku,"/probe "+p.sku);
  }else if(stage==="receipt") addAction("继续至最终核验","",true);
  else if(stage==="final") addAction("核验原路径","",true);
  else if(stage==="branch"){
    addAction("重新核验","/check",true); addAction("查看状态","/status");
    addAction("授权分支","/branch auth"); addAction("风险分支","/branch risk");
    if(prompt.branch==="auth"){addAction("撤销授权","/auth off"); addAction("恢复授权","/auth on");}
    if(prompt.branch==="risk"){addAction("观测 0.62","/risk 0.62"); addAction("观测 0.39","/risk 0.39");}
    addAction("对比分支","/compare");
  }
}
function clearSession(){
  sessionStorage.removeItem(storageKey); session=null; generation++; prompt=null; status="idle"; rows=0; terminals.length=0; node=""; branch="main"; filter="all"; lastControls="";
  $("chat").replaceChildren(); $("events").replaceChildren(); $("welcome").hidden=false; $("input").value="";
  resetInspector();
  document.querySelector(".tab[data-filter=all]").click(); appendRows([]); errorText(); controls();
}
async function update(){
  if(polling)return;
  polling=true;
  const version=generation;
  try{
    if(!catalog.length || !session){
      const shop=await api("/api/shop");
      if(!catalog.length){
        catalog=shop.catalog;drawCatalog();configuredTeams=shop.supervisors || {};
        drawInspector();
      }
    }
    if(version!==generation || sending)return;
    if(session){
      let state;
      try{state=await api("/api/state?id="+session+"&after="+rows);}
      catch(err){
        if(!inspectSession || err.code!==404)throw err;
        state=await api("/api/trace?id="+session+"&after="+rows);
      }
      if(version!==generation || sending)return;
      setStatusLink(true);
      prompt=state.prompt;status=state.status;appendRows(state.rows);
      if(state.error) errorText(state.error);
    }else setStatusLink(true);
  }catch(e){
    if(version!==generation)return;
    if(e.code===404 && inspectSession){status="failed";errorText("找不到这份会话记录。");}
    else if(e.code===404 && session){ clearSession(); errorText("上次会话已归档，可以重新输入委托。"); }
    else setStatusLink(false);
  }finally{polling=false;controls();}
}
async function submit(raw){
  if(inspectSession)return;
  if(!connected || sending || finished() || (session && !prompt))return;
  const initial=!session;
  if(initial && !raw.trim())return;
  // Keep the start key across a lost response so retrying cannot start a second graph.
  const key=session || ($("form").dataset.start ||= crypto.randomUUID().replaceAll("-",""));
  const ticket=prompt?.ticket;
  sending=true;generation++;controls();errorText();
  try{
    await api(initial?"/api/start":"/api/input",{id:key,text:raw,ticket});
    if(initial){session=key;sessionStorage.setItem(storageKey,key);status="running";delete $("form").dataset.start;}
    prompt=null;
    if(raw===$("input").value.trim())$("input").value="";
  }catch(e){errorText(e.message);}
  finally{sending=false;controls();await update();}
}
// Each frame retains the state observable at that event, including its branch.
const frames = new Map(), checkpoints = new Map(), branchFrames = new Map();
let pinned = null, checkpointId = "";
const blankState = () => ({facts:{}, version:null, intent:null, intentEdits:[], changes:[],
  boundary:null, receipt:null, bound:null, decision:null});
const roleNames = {
  "Payment Main Supervisor":"支付总调度", "Payment Action Generator":"交易生成",
  "Payment Revisor":"交易修订", "Payment Evaluation Supervisor":"评审调度",
  "Request/Intent Consistency Evaluator":"意图一致性评审", "Environment/Feasibility Evaluator":"环境可行性评审",
  "Transaction/Outcome Evaluator":"交易结果评审"
};
const displayRole = name => roleNames[name] || name;
function valueText(value){
  if(value === null || value === undefined) return "未记录";
  return typeof value === "object" ? JSON.stringify(value) : String(value);
}
function indexEvent(r){
  const d=r.data, prev=frames.get(r.n-1);
  let s=prev?.state || blankState();
  if(r.event==="request"){
    checkpointId="";
    s={...blankState(), receipt:s.receipt};
  }
  if(r.event==="select_branch"){
    checkpointId=d.checkpoint_id;
    const inherited=(r.branch==="base" && prev?.row.branch==="main")
      ? prev.state : checkpoints.get(checkpointId);
    s=branchFrames.get(checkpointId+"/"+r.branch) || inherited || blankState();
    if(d.intent)s={...s,intent:d.intent};
    if(Object.hasOwn(d,"latest_receipt"))s={...s,receipt:d.latest_receipt};
    if(Object.hasOwn(d,"decision"))s={...s,decision:d.decision};
    if(d.zone)s={...s,boundary:{...s.boundary,zone:d.zone}};
  }
  if(d.environment?.facts)
    s={...s,facts:{...d.environment.facts},version:d.environment.state_version};
  switch(r.event){
    case "intent": {
      const current=d.intent, edits=[];
      if(s.intent){
        const fields=new Set([...Object.keys(s.intent.fields || {}),...Object.keys(current.fields || {})]);
        for(const k of fields){
          const old=s.intent.fields?.[k], fresh=current.fields?.[k];
          for(const prop of ["value","hardness","status"]){
            if(JSON.stringify(old?.[prop] ?? null)!==JSON.stringify(fresh?.[prop] ?? null)){
              edits.push({n:r.n,key:prop==="value"?k:k+"."+prop,before:old?.[prop],after:fresh?.[prop]});
            }
          }
        }
      }
      s={...s,intent:current,intentEdits:s.intentEdits.concat(edits)};
      break;
    }
    case "event": {
      const next=d.changes || {};
      const changes=Object.entries(next).map(([key,after])=>({n:r.n,key,after,
        before:Object.hasOwn(d.previous || {},key)?d.previous[key]:s.facts[key], event:d.id}));
      s={...s,version:d.state_version ?? s.version,facts:{...s.facts,...next},
        changes:s.changes.concat(changes),bound:null,decision:null};
      break;
    }
    case "risk_update": {
      const old=s.boundary, zone=d.zone;
      const transition={n:r.n,key:"zone",before:old?.zone,after:zone,event:d.event_id,
        suffix:d.since_entry==null?"":("保持 "+d.since_entry+"/"+d.min_hold)};
      const facts=d.risk_score==null?s.facts:{...s.facts,risk_score:d.risk_score};
      s={...s,facts,boundary:d,changes:s.changes.concat(transition)};
      break;
    }
    case "simulation": {
      const receipt=d.receipt, facts={...s.facts};
      for(const k of ["approval_present","authorization_version"]){
        if(receipt[k]!=null)facts[k]=receipt[k];
      }
      s={...s,facts,version:receipt.state_version,receipt,bound:null};
      break;
    }
    case "historical_receipt":
      s={...s,receipt:d.receipt};break;
    case "binding":
      s={...s,bound:d.bound_now,boundId:d.binding_receipt_id ?? r.text.match(/receipt_id=([^\s]+)/)?.[1],
        receipt:d.historical_receipts?.at(-1) || s.receipt};break;
    case "decision":
      s={...s,decision:d.decision};break;
    case "checkpoint":
      checkpoints.set(d.sha256,s);break;
  }
  if(checkpointId && r.branch!=="main")branchFrames.set(checkpointId+"/"+r.branch,s);
  frames.set(r.n,{row:r,state:s});
}
function sourceButton(n,label){
  const b=el("button","ref",label || "#"+n); b.type="button"; b.title="定位到终端事件 #"+n;
  b.onclick=()=>pinEvent(n,true);
  return b;
}
function pinEvent(n,locate,section=$("graph-section")){
  if(!frames.has(n))return;
  section.open=true;
  document.querySelector(".event.is-selected button")?.setAttribute("aria-pressed","false");
  document.querySelector(".event.is-selected")?.classList.remove("is-selected");
  pinned=n;
  pickedRole=null;
  const target=$("event-"+n); target.classList.add("is-selected");
  target.firstElementChild.setAttribute("aria-pressed","true");
  if(locate){
    if(target.hidden)document.querySelector(".tab[data-filter=all]").click();
    target.scrollIntoView({block:"nearest",inline:"nearest"});
  }
  drawInspector();
  $("inspect-scroll").scrollTop=0;
}
$("follow").onclick=()=>{
  pinned=null;
  pickedRole=null;
  document.querySelector(".event.is-selected button")?.setAttribute("aria-pressed","false");
  document.querySelector(".event.is-selected")?.classList.remove("is-selected");
  drawInspector();
  const term=$("term-scroll");term.scrollTop=term.scrollHeight;
};
function resetInspector(){
  pickedRole=null;ownerContext.clear();hookScopes.clear();traceCheckpoint="";traceNodes.clear();traceLinks.clear();traceEvents.clear();
  frames.clear();checkpoints.clear();branchFrames.clear();checkpointId="";pinned=null;
  drawInspector();
}
function emptyNote(text){return el("p","inspect-empty",text);}
// A node's presence describes the session. Only event.members and event.links
// describe participation in one event. Keep these independent when scrubbing.
const moduleNames = {H1:"SIRA", H2:"TIAA", H3:"DBDA"};
const observedTools = {catalog_search:"shop_search_products", catalog_details:"shop_get_product_details",
  simulation:"simulate_transaction", simulation_lookup:"simulate_transaction"};
const traceNodes = new Map(), traceLinks = new Map(), traceEvents = new Map();
const ownerContext = new Map();
const hookScopes = new Map();
let traceCheckpoint="";
const stageNames={request:"支付委托",revision:"用户修订",node_enter:"进入团队节点",node_output:"团队节点返回",
  before_simulate:"仿真前刷新",team_end:"团队收尾",final_validation:"结束请求检查",final:"主线最终核验",
  branch_check:"分支复核",branch_receipt:"新回执复核",branch_environment:"环境事件",environment:"环境事件",
  product_evidence:"商品查询结果"};
const moduleIds=new Set(Object.values(moduleNames));
const detailTypes={field:"intent",commitment:"intent",grounding:"intent",failed_rule:"alignment",
  rule_results:"alignment",directive:"risk_update"};

function traceScope(row){
  if(row.event==="request"){hookScopes.clear();traceCheckpoint="";}
  if(row.event==="select_branch")traceCheckpoint=row.data.checkpoint_id;
  const key=JSON.stringify([traceCheckpoint,row.branch]);
  if(!hookScopes.has(key))hookScopes.set(key,{signals:new Map(),products:[],returns:new Map(),
    dispatched:new Map(),intent:null});
  return hookScopes.get(key);
}
function productEvidence(binding,scope){
  if(binding?.source!=="observed_shop_tool" || !binding.sku || binding.state_version==null)return [];
  return scope.products.filter(p=>p.version===binding.state_version &&
    p.products.some(item=>item.sku===binding.sku &&
      (!binding.brand || item.brand===binding.brand) && (!binding.model || item.model===binding.model)));
}
function changedBindings(intent,previous){
  return Object.entries(intent?.grounding_evidence || {}).filter(([k,v])=>
    JSON.stringify(v)!==JSON.stringify(previous?.grounding_evidence?.[k])).map(([,v])=>v);
}
// Archived events carry business evidence even when the Python hook site was not logged.
// Only recover links that the event type, checkpoint, or versioned payload identifies.
function archivedHook(row,scope){
  const d=row.data;
  if(row.event==="structuring")return {module:"SIRA",stage:"request"};
  if(row.event==="intent"){
    if(changedBindings(d.intent,scope.intent).some(b=>b.source==="observed_shop_tool"))
      return {module:"SIRA",stage:"product_evidence"};
    if(!scope.intent && scope.request)return {module:"SIRA",stage:"request"};
    if(scope.lastUser && scope.lastUser>scope.lastIntent)return {module:"SIRA",stage:"revision"};
  }
  if(row.event==="alignment"){
    const at=d.checkpoint || row.text.split("  overall=")[0].trim();
    if(scope.returns.has(at))return {module:"TIAA",stage:"node_output",agent:at};
    const stage=({FINISH:"final","分支最终核验":"branch_check","新回执复核":"branch_receipt"})[at];
    if(stage)return {module:"TIAA",stage};
  }
  if(row.event==="risk_update")return {module:"DBDA",stage:"environment",event_id:d.event_id};
  if(row.event==="final_boundary")return {module:"DBDA",stage:scope.isBranch?"branch_check":"final"};
  return null;
}
let configuredTeams = {}, pickedRole = null, lastFlowMode = "", graphZoom = false;
const relationNames = {team:"调度",call:"调用",data:"数据传递"};

function traceNode(name, kind){
  const key = kind + "/" + name;
  if(!traceNodes.has(key)) traceNodes.set(key,{key,name,kind,events:[]});
  return key;
}
function traceLink(a,b,kind,label){
  const key=JSON.stringify([a,b,kind]);
  if(!traceLinks.has(key)) traceLinks.set(key,{a,b,kind,uses:new Set()});
  if(label)traceLinks.get(key).uses.add(displayRole(traceNodes.get(a).name)+" → "+displayRole(traceNodes.get(b).name)+" · "+label);
  return key;
}
function indexTrace(row){
  const d=row.data, kind=row.event, branch=row.branch, members=new Set(), links=[];
  const actor=name=>touch(name,moduleIds.has(name)?"module":"agent"), tool=name=>touch(name,"tool");
  const stage=name=>touch(name,"stage"), scope=traceScope(row), refs=new Set();
  const trace={members,links,refs,row,modules:[],title:"",source:""};
  function touch(name,type){
    if(!name)return null;
    const key=traceNode(name,type);
    if(!members.has(key))traceNodes.get(key).events.push(row.n);
    members.add(key);return key;
  }
  function connect(a,b,type,label=""){
    if(a && b && a!==b && !links.some(link=>link.a===a && link.b===b && link.type===type && link.label===label))
      links.push({key:traceLink(a,b,type,label),a,b,type,label});
  }
  function addRef(n){if(Number.isInteger(n) && n<row.n && traceEvents.has(n))refs.add(n);}
  function showHook(h){
    const mod=actor(h.module), step=stageNames[h.stage] || h.stage;
    trace.modules=[h.module];trace.title=step+(h.method?" · "+h.module+"."+h.method:"");
    trace.source=d.hook?"运行记录":"旧记录关联";
    if(h.reused)trace.title+=" · 复用已有证据";
    if(h.agent && step){
      const returnedForReview=h.stage==="node_output" && h.module==="TIAA";
      if(returnedForReview)connect(actor(h.agent),mod,"data","返回产物送交核验");
      else connect(actor(h.agent),stage(step),"call","进入运行步骤");
      connect(stage(step),mod,"call","运行器调用");
      if(returnedForReview)addRef(scope.returns.get(h.agent));
    }
    else if(step && h.stage!=="product_evidence"){
      let name=step;
      const trigger=scope.signals.get(h.event_id);
      if(trigger){
        name=trigger.role==="user"?"用户修订":"环境事件";addRef(trigger.n);
      }
      if(h.stage==="final" && scope.finish){
        connect(actor(scope.finish.data.node),stage(name),"data","提交 FINISH");addRef(scope.finish.n);
      }
      connect(stage(name),mod,"call",h.event_id?"触发 "+h.event_id:"运行器调用");
    }
    if(h.stage==="request")addRef(scope.request);
    if(h.stage==="revision" || h.method==="on_user_event")addRef(scope.lastUser);
    if(h.event_id)addRef(scope.signals.get(h.event_id)?.n);
    if(h.agent && h.event_id){
      const signal=scope.signals.get(h.event_id);
      connect(stage(signal?.role==="user"?"用户修订":"环境事件"),mod,"data","触发 "+h.event_id);
    }
    for(const m of h.inputs || []){
      connect(actor(m),mod,"data",m==="SIRA"?"传入当前意图":"传入核验依据");
      if(m==="SIRA")addRef(scope.lastIntent);
    }
    for(const n of h.source_events || [])addRef(n);
    // At these two specific checkpoints the verifier's return is passed as
    // the evidence argument to decide(). A later receipt recheck is output-side.
    if(kind==="final_boundary" && scope.boundaryEvidence && (!d.hook || h.inputs?.includes("TIAA"))){
      connect(actor("TIAA"),mod,"data","传入核验依据");addRef(scope.boundaryEvidence);
    }
    const bindings=kind==="intent"?changedBindings(d.intent,scope.intent):kind==="grounding"?[d.binding]:[];
    for(const binding of bindings){
      if(binding.sku)trace.title+=" · SKU "+binding.sku;
      const matches=productEvidence(binding,scope);
      if(binding.source==="observed_shop_tool"){
        // ground_sku indexes observations in order: the last record for a SKU wins.
        const source=matches.at(-1);
        const from=source?tool(source.tool):stage("商品查询结果");
        connect(from,mod,"data","商品身份 · "+binding.sku);
        if(source)addRef(source.n);
      }
    }
  }
  if(kind==="open" && d.supervisors)configuredTeams=d.supervisors;
  if(kind==="request" || kind==="select_branch")ownerContext.clear();
  if(["select_branch","event","checkpoint","decision","branch_check_failed","binding"].includes(kind))
    scope.boundaryEvidence=null;
  if(kind==="select_branch")scope.isBranch=true;
  if(kind==="request")scope.request=row.n;
  if(kind==="event"){
    if(d.id)scope.signals.set(d.id,row);
    if(row.role==="user")scope.lastUser=row.n;
  }
  const previous=scope.previous;
  const root=traceEvents.get(d.parent_event ?? (previous?.n===row.n-1?previous.root:null));
  const origin=detailTypes[kind] && root?.row.event===detailTypes[kind] &&
    root.row.branch===branch && root.row.n>= (scope.request || 0) ? root:null;
  const hook=d.hook || archivedHook(row,scope);
  if(kind==="node_enter"){
    scope.returns.delete(d.node);
    const current=actor(d.node);
    if(configuredTeams[d.previous]?.includes(d.node) || scope.dispatched.get(d.node)===d.previous)
      connect(actor(d.previous),current,"team","进入下属节点");
    else if(d.previous && scope.returns.has(d.previous)){
      const prior=traceEvents.get(scope.returns.get(d.previous))?.row;
      if(configuredTeams[d.node]?.includes(d.previous) || scope.dispatched.get(d.previous)===d.node ||
          prior?.event==="member_return"){
        connect(actor(d.previous),current,"data","接收节点返回");addRef(prior?.n);
      }
    }
    if(!links.length && scope.lastEnter && scope.lastEnter.data.node===d.previous)addRef(scope.lastEnter.n);
    scope.lastEnter=row;
    ownerContext.set(branch,d.node);
  }else if(kind==="route"){
    if(d.next==="FINISH")scope.finish=row;
    scope.returns.set(d.node,row.n);
    const source=actor(d.node);
    if(d.next==="FINISH")connect(source,stage("结束请求检查"),"team","请求结束");
    else if(configuredTeams[d.next]?.includes(d.node) || scope.dispatched.get(d.node)===d.next)
      connect(source,actor(d.next),"data","向上级返回");
    else if(d.next){
      scope.dispatched.set(d.next,d.node);
      connect(source,actor(d.next),"team","派发");
    }
    ownerContext.delete(branch);
  }else if(kind==="member_return"){
    actor(d.node);scope.returns.set(d.node,row.n);ownerContext.delete(branch);
  }else if(kind==="tool_calls" || kind==="tool_results"){
    const source=actor(d.node);
    for(const item of d.tools || []){
      const target=tool(item.name);
      if(kind==="tool_results")connect(target,source,"data","返回工具结果");
      else connect(source,target,"call","调用工具");
    }
  }else if(observedTools[kind]){
    const target=tool(observedTools[kind]);
    // Older logs record a ledger operation inside an open member visit.
    // Branch simulations outside a visit have no recorded caller.
    const source=Object.hasOwn(d,"caller")?d.caller:ownerContext.get(branch);
    if(source)connect(target,actor(source),"data",kind.startsWith("simulation")?"返回仿真结果":"返回商品查询结果");
    if(kind==="catalog_search" || kind==="catalog_details"){
      let reply=d.reply;
      if(typeof reply==="string"){try{reply=JSON.parse(reply);}catch{reply=null;}}
      const products=reply?.products || (reply?.product?[reply.product]:[]);
      if(products.length && reply.state_version!=null)
        scope.products.push({n:row.n,tool:observedTools[kind],owner:source,version:reply.state_version,products});
    }
  }else if(kind==="evidence_reuse" || kind==="gate_applied"){
    trace.title=kind==="evidence_reuse"?"最终核验 · 复用证据":"执行前 · 应用核验结果";
    trace.source="运行记录";trace.modules=["TIAA"];
    connect(actor("TIAA"),stage(kind==="evidence_reuse"?"主线最终核验":"最终执行检查"),"data","使用核验依据");
    for(const n of d.source_events || [])addRef(n);
  }else if(kind==="module_context"){
    trace.title="准备角色输入";trace.source="运行记录";
    for(const m of d.modules){
      if(!moduleIds.has(m))continue;
      trace.modules.push(m);connect(actor(m),actor(d.node),"data","写入角色上下文");
      for(const n of d.source_events?.[m] || [])addRef(n);
    }
  }else if(origin){
    const owner={intent:"SIRA",alignment:"TIAA",risk_update:"DBDA"}[origin.row.event];
    actor(owner);
    trace.title=({field:"输出意图字段",commitment:"输出约束",grounding:"记录绑定依据",
      failed_rule:"输出失败规则",rule_results:"输出规则结果",directive:"发布边界指令"})[kind];
    trace.source="明细 · 来源 #"+origin.row.n;
    const binding=kind==="grounding"?d.binding:kind==="field" && d.field==="sku"
      ?origin.row.data.intent?.grounding_evidence?.sku:null;
    if(binding){
      const p=productEvidence(binding,scope).at(-1);
      if(p){connect(tool(p.tool),actor(owner),"data","商品身份 · "+binding.sku);addRef(p.n);}
    }
    addRef(origin.row.n);trace.parent=origin.row.n;
  }else if(detailTypes[kind]){
    actor(({intent:"SIRA",alignment:"TIAA",risk_update:"DBDA"})[detailTypes[kind]]);
  }else if(hook){
    showHook(hook);
  }else if(kind==="failed_rule" || kind==="rule_results"){
    actor("TIAA");
  }else if(moduleNames[row.role]){
    actor(moduleNames[row.role]);
  }
  if(["decision","checkpoint","run_failed"].includes(kind))ownerContext.delete(branch);
  if(!trace.modules.length)trace.modules=[...members].filter(id=>moduleIds.has(traceNodes.get(id).name)).map(id=>traceNodes.get(id).name);
  if(kind==="intent"){scope.intent=d.intent;scope.lastIntent=row.n;}
  if(kind==="alignment" && ["final","branch_check"].includes(hook?.stage))
    scope.boundaryEvidence=row.n;
  scope.previous={n:row.n,root:trace.parent ?? row.n};
  trace.consumers=[];
  if(!trace.parent){
    for(const n of refs)traceEvents.get(n).consumers.push(row.n);
  }
  traceEvents.set(row.n,trace);
}

function graphLayout(list,edges){
  const children=new Map(), parent=new Map(), seen=new Set();
  const teamEdges=edges.filter(e=>e.kind==="team"), root=teamEdges[0]?.a || edges[0]?.a;
  const order=[...new Set([root,...list.map(n=>n.key)])].filter(Boolean);
  function grow(seeds,connections){
    const queue=seeds.slice();
    for(let i=0;i<queue.length;i++){
      const a=queue[i];
      for(const edge of connections){
        const b=edge.a===a?edge.b:edge.b===a?edge.a:null;
        if(!b || seen.has(b))continue;
        seen.add(b);parent.set(b,a);queue.push(b);
        if(!children.has(a))children.set(a,[]);
        children.get(a).push(b);
      }
    }
    return queue;
  }
  // Keep the team hierarchy legible. Additional edges can go either way,
  // including a module feeding its caller back in a later event.
  for(const key of order){
    if(seen.has(key))continue;
    seen.add(key);grow(grow([key],teamEdges),edges);
  }
  const widthAt=[], coords=new Map(), detached=[];
  let bottom=8;
  function place(key,depth){
    const n=traceNodes.get(key), kids=children.get(key) || [];
    widthAt[depth]=Math.max(widthAt[depth] || 0,n.kind==="tool"?152:104);
    const centers=kids.map(k=>place(k,depth+1));
    const center=centers.length?(centers[0]+centers.at(-1))/2:bottom+16;
    if(!centers.length)bottom+=39;
    coords.set(key,{rank:depth,y:center-15,h:30});
    return center;
  }
  for(const n of list){
    if(parent.has(n.key))continue;
    if(children.has(n.key))place(n.key,0);else detached.push(n);
  }
  // Isolated nodes have no established relationship in this view.
  const slots=Math.max(1,widthAt.length || Math.min(3,detached.length));
  detached.forEach((n,i)=>{
    const rank=i%slots;
    widthAt[rank]=Math.max(widthAt[rank] || 0,n.kind==="tool"?152:104);
    coords.set(n.key,{rank,y:bottom+Math.floor(i/slots)*39+4,h:30});
  });
  const height=bottom+Math.ceil(detached.length/slots)*39+8;
  let left=8;const starts=widthAt.map(w=>{const x=left;left+=w+30;return x;});
  for(const pos of coords.values()){pos.x=starts[pos.rank];pos.w=widthAt[pos.rank];}
  return {coords,height,width:left-8};
}

const svgNS="http://www.w3.org/2000/svg";
function shape(tag,attrs={}){
  const item=document.createElementNS(svgNS,tag);
  for(const [k,v] of Object.entries(attrs))item.setAttribute(k,String(v));
  return item;
}
function linkPath(from,to,lane){
  if(from.rank===to.rank){
    const x=from.x+from.w, y=from.y+from.h/2+lane, ty=to.y+to.h/2+lane;
    return `M ${x} ${y} C ${x+16+lane} ${y}, ${x+16+lane} ${ty}, ${x} ${ty}`;
  }
  const right=to.x>=from.x;
  const x=right?from.x+from.w:from.x, tx=right?to.x:to.x+to.w;
  const y=from.y+from.h/2+lane, ty=to.y+to.h/2+lane, mid=(x+tx)/2;
  return `M ${x} ${y} C ${mid} ${y}, ${mid} ${ty}, ${tx} ${ty}`;
}
function graphNode(n,p,active,paintEdges){
  const item=shape("g",{class:"trace-node "+n.kind+(active?" involved":""),
    role:"button",tabindex:0,"aria-label":n.name,"aria-pressed":pickedRole===n.key,
    "data-name":n.name,transform:`translate(${p.x},${p.y})`});
  const tip=shape("title");tip.textContent=n.name;item.append(tip);
  item.append(shape("rect",{width:p.w,height:p.h,rx:n.kind==="agent"?16:4}));
  const full=displayRole(n.name);
  const text=shape("text",{x:p.w/2,y:p.h/2+4,"text-anchor":"middle"});
  text.textContent=full;
  if([...full].length>(n.kind==="tool"?21:14)){
    text.setAttribute("textLength",p.w-12);text.setAttribute("lengthAdjust","spacingAndGlyphs");
  }
  item.append(text);
  const pick=()=>{
    pickedRole=pickedRole===n.key?null:n.key;
    for(const g of $("team-chart").querySelectorAll("g[aria-pressed]"))g.setAttribute("aria-pressed",g===item && pickedRole!==null);
    paintEdges();
    drawRoleInfo();
  };
  item.addEventListener("click",pick);
  item.addEventListener("keydown",e=>{if(e.key==="Enter" || e.key===" "){e.preventDefault();pick();}});
  return item;
}
function drawRoleInfo(){
  const box=$("role-info"), n=traceNodes.get(pickedRole);box.hidden=!n;
  if(!n){box.replaceChildren();return;}
  const title=el("code","role-id",n.name), records=el("div","node-records");
  if(moduleIds.has(n.name)){
    for(const i of n.events){
      const t=traceEvents.get(i);
      if(!t.parent && t.title)records.append(hookLine(t));
    }
  }else for(const i of n.events)records.append(sourceButton(i));
  box.replaceChildren(title,n.events.length?records:emptyNote("团队配置中已登记，本会话尚无参与事件。"));
}
function hookLine(t){
  const line=el("div","hook-line"), r=t.row;
  const name=t.row.data.node || t.row.data.hook?.agent;
  line.append(sourceButton(r.n),el("span","",t.modules.join(" / ")+" · "+t.title+
    (name?" · "+displayRole(name):"")+(r.branch!=="main"?" · "+r.branch:"")));
  return line;
}
let onlyStep=locationArgs.get("view")==="step";
function drawCalls(){
  const chart=$("team-chart"), event=traceEvents.get(pinned);
  const active=event?.members || new Set();
  const nodes=[...traceNodes.values()];
  $("graph-scale").disabled=!nodes.length;
  const focus=$("graph-focus");focus.disabled=!event;focus.setAttribute("aria-pressed",String(onlyStep && !!event));
  const focused=onlyStep && !!event;
  if(focused && !active.has(pickedRole))pickedRole=null;
  const shown=focused?nodes.filter(n=>active.has(n.key)):nodes;
  const counts=[["agent","Agent"],["module","模块"],["tool","工具"],["stage","步骤"]].map(([k,name])=>{
    const count=shown.filter(n=>n.kind===k).length;return count?count+" "+name:"";
  }).filter(Boolean);
  $("call-count").textContent=focused?(counts.join(" / ") || "本步无调用"):counts.join(" / ");
  const visibleLinks=focused?new Map(event.links.map(l=>[l.key,{...l,kind:l.type}])):traceLinks;
  if(shown.length){
    const {width,height,coords}=graphLayout(shown,[...visibleLinks.values()]);
    const svg=shape("svg",{viewBox:`0 0 ${width} ${height}`,width,"aria-label":"本次会话的调度、调用和数据传递",role:"group"});
    const defs=shape("defs");
    for(const [id,color] of [["observed","#89939c"],["selected","#147042"],["picked","var(--role-blue)"]]){
      const arrow=shape("marker",{id:"arrow-"+id,viewBox:"0 0 8 8",refX:8,refY:4,markerWidth:5,markerHeight:5,orient:"auto"});
      arrow.append(shape("path",{d:"M0 0 L8 4 L0 8 z",fill:color}));defs.append(arrow);
    }
    svg.append(defs);
    const layers={observed:shape("g"),selected:shape("g"),picked:shape("g")};
    svg.append(layers.observed,layers.selected,layers.picked);
    const edges=[];
    const highlighted=new Set(event?.links.map(link=>link.key));
    const lanes=new Map(), pairs=new Map();
    for(const [key,{a,b}] of visibleLinks){
      const pair=JSON.stringify([a,b].sort());
      if(!pairs.has(pair))pairs.set(pair,[]);
      pairs.get(pair).push(key);
    }
    for(const keys of pairs.values()){
      keys.forEach((key,i)=>lanes.set(key,(i-(keys.length-1)/2)*6));
    }
    for(const [key,link] of visibleLinks){
      const selected=highlighted.has(key), from=traceNodes.get(link.a), to=traceNodes.get(link.b);
      const path=shape("path",{class:"trace-edge "+link.kind+(selected?" involved":""),
        "data-from":from.name,"data-to":to.name,"data-relation":link.kind,
        d:linkPath(coords.get(link.a),coords.get(link.b),lanes.get(key))});
      const tip=shape("title");
      const uses=selected?event.links.filter(l=>l.key===key).map(l=>l.label):[...(link.uses || [])];
      tip.textContent=relationNames[link.kind]+" · "+displayRole(from.name)+" → "+displayRole(to.name)+
        (uses.length?"\n"+uses.join("\n"):"");path.append(tip);
      edges.push({path,link,selected});
    }
    function paintEdges(){
      for(const {path,link,selected} of edges){
        const picked=link.a===pickedRole || link.b===pickedRole;
        const state=picked?"picked":selected?"selected":"observed";
        path.classList.toggle("role-link",picked);
        path.setAttribute("marker-end","url(#arrow-"+state+")");
        if(path.parentNode!==layers[state])layers[state].append(path);
      }
    }
    paintEdges();
    for(const n of shown)svg.append(graphNode(n,coords.get(n.key),active.has(n.key),paintEdges));
    chart.replaceChildren(svg);
  }else chart.replaceChildren(emptyNote(event?"此事件没有记录调用或交接。":"等待首次调用。"));
  chart.classList.toggle("zoom",graphZoom);
  const info=$("event-info");info.replaceChildren();
  if(event){
    const r=frames.get(pinned).row;
    info.append(el("div","event-key","#"+r.n+"  "+r.event+(event.source?"  ·  "+event.source:"")));
    if(event.title)info.append(el("div","event-hook",event.title));
    const label=id=>displayRole(traceNodes.get(id).name);
    const participants=event.links.length ? event.links.map(link=>relationNames[link.type]+"  "+label(link.a)+" → "+label(link.b)+(link.label?"  ·  "+link.label:""))
      : [...active].map(label);
    for(const line of participants)info.append(el("div","event-participants",line));
    if(!participants.length)info.append(emptyNote("此事件没有记录 Agent 或工具参与。"));
    info.append(el("div","event-readout",r.text.trim()));
    if(event.refs.size){
      const refs=el("div","trace-refs","关联记录");
      for(const n of [...event.refs].sort((a,b)=>a-b)){
        const source=traceEvents.get(n);
        const recipient=source.links.find(l=>l.type==="data" && traceNodes.get(l.a).kind==="tool");
        const suffix=recipient?" · "+label(recipient.a)+" → "+label(recipient.b):" · "+source.row.event;
        refs.append(sourceButton(n,"#"+n+suffix));
      }
      info.append(refs);
    }
    if(event.consumers.length){
      const uses=el("div","trace-refs","后续使用");
      for(const n of event.consumers){
        const use=traceEvents.get(n);
        uses.append(sourceButton(n,"#"+n+" · "+(use.modules.join(" / ") || use.row.event)));
      }
      info.append(uses);
    }
    info.append(rawDetails("事件数据",r.data));
  }
  drawRoleInfo();
  const visits=[...traceEvents.values()].filter(t=>t.title && !t.parent);
  $("hook-history").hidden=!visits.length;
  $("hook-history").querySelector("summary").textContent="模块介入与交接（"+visits.length+"）";
  const showVisits=()=>$("hook-visits").replaceChildren(...visits.map(hookLine));
  $("hook-history").ontoggle=()=>{if($("hook-history").open)showVisits();};
  if($("hook-history").open)showVisits();
}
$("graph-focus").onclick=()=>{onlyStep=!onlyStep;drawCalls();};
$("graph-scale").onclick=()=>{
  graphZoom=!graphZoom;$("team-chart").classList.toggle("zoom",graphZoom);
  document.querySelector("main").classList.toggle("graph-zoomed",graphZoom);
  resizePanels();
  $("graph-scale").textContent=graphZoom?"还原":"放大";$("graph-scale").setAttribute("aria-pressed",graphZoom);
};
function stepEvent(direction){
  const visible=terminals.filter(item=>!item.hidden);
  const index=visible.findIndex(item=>item.id==="event-"+pinned);
  const start=index<0?(direction<0?visible.length:-1):index;
  const target=visible[start+direction];
  if(target)pinEvent(Number(target.id.slice(6)),true);
}
$("prev-event").onclick=()=>stepEvent(-1);
$("next-event").onclick=()=>stepEvent(1);
function fact(list,key,value,note){
  const row=el("div","fact"), dd=el("dd","",valueText(value));
  if(note)dd.append(el("small","",note));
  row.append(el("dt","",key),dd);list.append(row);
}
function rawDetails(label,object){
  const d=el("details","field-source");d.dataset.key=label;d.append(el("summary","",label));
  d.ontoggle=()=>{if(d.open && !d.querySelector("pre"))d.append(el("pre","",JSON.stringify(object,null,2)));};
  return d;
}
function changeList(title,items){
  const d=el("details","changes");d.dataset.key=title;d.append(el("summary","",title+" ("+items.length+")"));
  for(const x of items.slice().reverse()){
    const row=el("div","change-row");row.append(sourceButton(x.n));
    row.append(document.createTextNode([x.event,x.key,valueText(x.before)+" → "+valueText(x.after),x.suffix].filter(Boolean).join("  ")));
    d.append(row);
  }
  return d;
}
function drawIntent(s){
  const box=$("intent-view"), intent=s.intent;
  if(!intent){$("intent-version").textContent="";box.replaceChildren(emptyNote("等待 SIRA 输出。"));return;}
  const fields=Object.entries(intent.fields || {});
  const filled=fields.filter(([,f])=>f.value!=null).length;
  $("intent-version").textContent="v"+intent.version+" · "+filled+"/"+fields.length+" 项有值";
  const list=el("dl","facts");
  const unused=el("dl","facts"), content=[list];
  const missing=new Set(intent.missing_required || []), pending=new Set(intent.pending_resolution || []);
  for(const [key,f] of fields){
    const notes=[f.status,f.hardness].filter(Boolean);
    if(f.confirmed)notes.push("后续确认");
    const span=f.evidence?"  ← "+f.evidence+(f.evidence_verified===false?"（原文未核实）":""):"";
    const flags=[pending.has(key) && "待解析",missing.has(key) && "缺少必填值"].filter(Boolean);
    const visible=f.value!=null || flags.length || f.evidence || f.confirmed || (f.status && f.status!=="missing");
    const value=[f.value!=null?valueText(f.value):"",...flags].filter(Boolean).join(" · ");
    fact(visible?list:unused,key,value || "未取值",(notes.join(" / ")+span).trim());
  }
  if(unused.childElementCount){
    const more=el("details","field-source");more.dataset.key="intent-empty-fields";
    more.append(el("summary","","其他未取值字段（"+unused.childElementCount+"）"),unused);content.push(more);
  }
  const constraints=el("dl","facts");
  const listedRules=new Set();
  for(const c of intent.commitments || []){
    const measure=[c.direction,c.value,c.unit].filter(v=>v!=null && v!=="").join(" ");
    const description=[c.rule,measure].filter(Boolean).join(" · ");
    const evidence=c.evidence?"← "+c.evidence+(c.evidence_verified===false?"（原文未核实）":""):"";
    fact(constraints,c.category,description,[c.level,evidence].filter(Boolean).join("  "));
    if(c.rule)listedRules.add(c.rule);
  }
  for(const [key,label] of [["hard_constraints","硬约束"],["soft_preferences","软偏好"]]){
    for(const rule of intent[key] || [])if(!listedRules.has(rule))fact(constraints,label,rule);
  }
  if(constraints.childElementCount)content.push(el("h3","inspect-caption","约束与偏好"),constraints);
  const resolution=el("dl","facts");
  for(const [key,binding] of Object.entries(intent.grounding_evidence || {})){
    if(!binding || typeof binding!=="object" || Array.isArray(binding)){
      fact(resolution,key,binding);continue;
    }
    const {source,...details}=binding;
    fact(resolution,key,source,Object.entries(details).map(([k,v])=>k+"="+valueText(v)).join(" · "));
  }
  for(const key of new Set([...missing,...pending])){
    if(!Object.hasOwn(intent.fields || {},key))
      fact(resolution,key,[pending.has(key) && "待解析",missing.has(key) && "缺少必填值"].filter(Boolean).join(" · "));
  }
  for(const rule of intent.unresolved_hard_constraints || [])fact(resolution,"待解析硬约束",rule);
  for(const conflict of intent.conflicts || [])fact(resolution,"冲突",conflict);
  if(intent.requires_block)fact(resolution,"requires_block",true);
  if(intent.requires_clarification)fact(resolution,"待澄清",intent.clarification_question || "需要补充");
  if(resolution.childElementCount)content.push(el("h3","inspect-caption","解析依据与状态"),resolution);
  const latest=s.intentEdits.filter(x=>!x.key.includes(".")).at(-1);
  if(latest){
    const line=el("div","change-row");line.append(sourceButton(latest.n),
      document.createTextNode(latest.key+"  "+valueText(latest.before)+" → "+valueText(latest.after)));
    content.push(line);
  }
  if(s.intentEdits.length)content.push(changeList("字段变化",s.intentEdits));
  content.push(rawDetails("完整意图与来源",intent));
  box.replaceChildren(...content);
}
function drawEnvironment(s){
  const box=$("env-view");$("env-version").textContent=s.version==null?"":"v"+s.version;
  if(s.version==null && !s.boundary && !s.receipt && !s.decision){box.replaceChildren(emptyNote("等待环境事件。"));return;}
  const list=el("dl","facts");
  for(const key of ["approval_present","authorization_version","quote_valid","risk_score","risk_threshold"]){
    if(s.facts[key]!=null)fact(list,key,s.facts[key]);
  }
  if(s.boundary?.zone)fact(list,"zone",s.boundary.zone);
  if(s.boundary?.since_entry!=null)fact(list,"保持事件",s.boundary.since_entry+" / "+s.boundary.min_hold);
  if(s.receipt)fact(list,"最近回执",s.receipt.receipt_id,s.receipt.status+" / 环境 v"+s.receipt.state_version);
  if(s.bound!=null)fact(list,"回执当前绑定",s.bound,s.boundId);
  if(s.decision)fact(list,"最终决定",s.decision.final_behavior,s.decision.receipt_id);
  const content=[];
  if(s.changes.length){
    const last=s.changes.at(-1);
    const latest=s.changes.filter(x=>x.event===last.event && ["approval_present","risk_score"].includes(x.key)).at(-1) || last;
    const change=el("div","change-row");change.append(sourceButton(latest.n),document.createTextNode(
      latest.key+"  "+valueText(latest.before)+" → "+valueText(latest.after)));
    content.push(change);
    if(latest.key==="risk_score" && last.key==="zone"){
      const boundary=el("div","change-row");
      boundary.append(sourceButton(last.n),document.createTextNode(
        [valueText(last.before)+" → "+valueText(last.after),last.suffix].filter(Boolean).join("  ")));
      content.push(boundary);
    }
  }
  content.push(list);
  if(s.changes.length)content.push(changeList("事件变化",s.changes));
  if(Object.keys(s.facts).length)content.push(rawDetails("已记录的环境字段",s.facts));
  box.replaceChildren(...content);
}
function drawInspector(){
  const n=pinned ?? frames.size, frame=frames.get(n), state=frame?.state || blankState();
  const scroller=$("inspect-scroll"), top=scroller.scrollTop;
  const expanded=[...scroller.querySelectorAll("details[data-key][open]")].map(d=>d.dataset.key);
  $("inspect-position").textContent=pinned===null?"会话总览":("事件 "+n+" / "+frames.size+" · "+frame.row.branch);
  $("follow").hidden=pinned===null;
  refreshSteps();
  drawCalls();drawIntent(state);drawEnvironment(state);
  scroller.querySelectorAll("details[data-key]").forEach(d=>d.open=expanded.includes(d.dataset.key));
  scroller.scrollTop=top;
}
function refreshSteps(){
  const visible=terminals.filter(t=>!t.hidden);
  const index=visible.findIndex(t=>t.id==="event-"+pinned);
  $("prev-event").disabled=!visible.length || index===0;
  $("next-event").disabled=!visible.length || index===visible.length-1;
}
drawInspector();
$("form").addEventListener("submit",e=>{e.preventDefault();submit($("input").value.trim());});
$("input").addEventListener("input",controls);
$("input").addEventListener("keydown",e=>{if(e.key==="Enter" && !e.shiftKey && !e.isComposing && e.keyCode!==229){e.preventDefault();if(!$("send").disabled)$("form").requestSubmit();}});
document.querySelectorAll(".tab").forEach(btn=>btn.addEventListener("click",()=>{
  filter=btn.dataset.filter;
  document.querySelectorAll(".tab").forEach(b=>{const active=b===btn;b.classList.toggle("active",active);b.setAttribute("aria-pressed",String(active));});
  terminals.forEach(x=>x.hidden=filter!=="all" && !x.dataset.group.split(" ").includes(filter));emptyLog();
  if(pinned!==null && $("event-"+pinned).hidden)$("follow").click();
  refreshSteps();
}));
$("stop").onclick=()=>$("stop-dialog").showModal();
$("cancel").onclick=()=>$("stop-dialog").close();
$("confirm").onclick=async()=>{ $("stop-dialog").close(); generation++; try{await api("/api/stop",{id:session});await update();}catch(e){errorText(e.message);} };
$("reset").onclick=clearSession;
(async function loop(){
  await update();
  if(inspectSession && (finished() || status==="archived"))return;
  setTimeout(loop,session && !finished()?500:2500);
})();
