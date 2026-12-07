const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
let meta, run, flows=[], selected=null, filter='all', running=false, busy=false, cursor=0, dirty=false;
const drafts=new Map();
async function request(path, body) {
  const res=await fetch(path, body===undefined?{}:{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
  const data=await res.json(); if(!res.ok)throw new Error(data.error||res.status); return data;
}
function error(e){$('error').hidden=false;$('error').textContent=e.message;}
function label(f){return !f.prediction?'관측 중':f.prediction.review?'검토 후보':'거리 기준 이내';}
function pending(f){return f.prediction?.review && ['pending','investigating'].includes(f.decision);}
function updateButtons(){ $('play').textContent=running?'일시정지':flows.every(f=>f.stage==='finished')?'재생 완료':flows.some(f=>f.count)?'계속 재생':'재생 시작';$('play').disabled=!meta||(!running&&flows.every(f=>f.stage==='finished'));$('reset').disabled=!meta||running||busy; }
function render(){
  const observed=flows.filter(f=>f.count), flagged=flows.filter(f=>f.prediction?.review), waiting=flows.filter(pending);
  $('observed').innerHTML=`${observed.length} <small>/ ${flows.length}</small>`;$('flagged').textContent=flagged.length;$('pending').textContent=waiting.length;$('resolved').textContent=flagged.length-waiting.length;$('queue-count').textContent=flagged.length;$('progress').textContent=`${flows.filter(f=>f.stage==='finished').length} / ${flows.length} 완료`;
  const visible=observed.filter(f=>filter==='all'||(filter==='review'?f.prediction?.review:pending(f)));
  $('flow-rows').innerHTML=visible.map(f=>`<tr data-id="${f.id}" class="${selected===f.id?'selected':''}"><td><button class="flow-select" data-id="${f.id}">Q-${String(f.id+1).padStart(3,'0')}</button></td><td>${f.count}/${f.length}</td><td class="service" title="${esc(f.prediction?.service||'')}">${esc(f.prediction?.service||'분류 대기')}</td><td><span class="pill small ${f.prediction?.review?'amber':f.prediction?'teal':''}">${label(f)}</span></td><td>${f.prediction?.review?esc(meta.decisions[f.decision]):'—'}</td></tr>`).join('');
  $('empty').hidden=visible.length>0;
  if(!visible.length){$('empty').querySelector('b').textContent=observed.length?'해당하는 연결이 없습니다':'새 연결을 기다리고 있습니다';$('empty').querySelector('p').textContent=observed.length?'다른 필터를 선택하거나 재생을 계속하세요.':'재생을 시작하면 관측과 분류가 진행됩니다.';}
  renderDetail();updateButtons();
}
function renderDetail(){
  const f=flows.find(f=>f.id===selected);$('detail-empty').hidden=!!f;$('detail').hidden=!f;if(!f)return;
  $('detail-id').textContent=`Q-${String(f.id+1).padStart(3,'0')}`;
  const p=f.prediction;$('detail-badge').textContent=label(f);$('detail-badge').className=`pill ${p?.review?'amber':p?'teal':''}`;
  $('reason').textContent=!p?'패킷 메타데이터를 관측하고 있습니다. 최대 30개가 모이거나 짧은 흐름의 관측이 끝나면 판별합니다.':p.review?'학습 표본과의 특징 거리가 기준을 넘었습니다. 등록 여부와 악성 여부는 추가 확인이 필요합니다.':'학습 표본과의 특징 거리가 기준 이내입니다. 미등록 통신도 이 기준을 통과할 수 있습니다.';
  $('candidate').textContent=p?.service||'분류 대기';$('alternatives').textContent=p?`다른 후보: ${p.candidates.slice(1).join(' · ')}`:'정답은 모델 입력으로 전달하지 않습니다.';
  $('distance-value').textContent=p?p.distance.toFixed(4):'—';$('distance-fill').style.width=p?`${Math.min(100,p.distance/p.threshold*50)}%`:'0%';$('distance-fill').style.background=p?.review?'#c39451':'#5caeac';$('distance-caption').textContent=p?`기준 ${p.threshold.toFixed(4)} · 점선보다 크면 검토 후보 · 정답 확률이 아닙니다`:'판별이 끝나면 기준과 비교한 거리가 표시됩니다.';
  $('packet-counter').textContent=`${f.count} / ${f.length}`;
  $('packet-chart').innerHTML=`<line x1="8" y1="65" x2="352" y2="65" stroke="#d9e4e7"/><text x="8" y="12" fill="#8da5ad" font-size="8">+ 방향</text><text x="8" y="124" fill="#8da5ad" font-size="8">− 방향</text>`+f.packets.map((p,i)=>{let h=Math.max(1,p[2]/1500*47);return `<rect x="${9+i*11.5}" y="${p[1]>0?65-h:65}" width="7" height="${h}" rx="1.2" fill="${p[1]>0?'#3d9d9b':'#9fb7c8'}"/>`;}).join('');
  $('review-form').hidden=!p?.review;
  if(!dirty){$('decision').value=f.decision;$('note').value=f.note;}
  $('truth').textContent=!f.truth?'관측 완료 후 기록된 서비스 정답을 공개합니다.':`${f.truth.service} · ${f.truth.registered?'등록 20종에 포함':'등록 20종 밖의 서비스'}\n${f.truth.registered?(p.review?'등록 연결에도 검토 알림이 발생한 사례입니다.':'등록 연결이 거리 기준을 통과한 사례입니다.'):(p.review?'미등록 연결을 검토 대상으로 올린 사례입니다.':'미등록 연결을 검토 대상으로 올리지 못한 사례입니다.')}\n서비스 정답은 정상·악성 정답이 아닙니다.`;
}
function choose(id){if(selected!==null&&dirty)drafts.set(selected,{decision:$('decision').value,note:$('note').value});selected=id;dirty=false;$('saved').textContent='';$('truth-panel').open=false;render();if(drafts.has(id)){Object.assign($('decision'),{value:drafts.get(id).decision});$('note').value=drafts.get(id).note;dirty=true;}}
async function loop(){
  busy=true;updateButtons();
  try{
    while(running){
      const remaining=flows.filter(f=>f.stage!=='finished');if(!remaining.length)break;
      const f=remaining[cursor++%remaining.length];
      const next=await request('/api/step',{run_id:run,id:f.id,seq:f.count});flows[f.id]=next;
      if(selected===null&&next.prediction?.review)selected=next.id;
      render();await new Promise(r=>setTimeout(r,180/Number($('speed').value)));
    }
    $('connection').textContent=flows.every(f=>f.stage==='finished')?'재생 완료 · 연결을 선택해 결과를 확인하세요':'일시정지 · 검토 후 계속할 수 있습니다';
  }catch(e){error(e);$('connection').textContent='재생 오류';}
  finally{running=false;busy=false;updateButtons();}
}
$('play').onclick=()=>{if(running){running=false;updateButtons();return;}if(busy)return;running=true;$('connection').textContent='실제 모델로 판별 중';$('error').hidden=true;loop();};
$('reset').onclick=async()=>{try{const d=await request('/api/reset',{});run=d.run_id;flows=d.flows;selected=null;cursor=0;dirty=false;drafts.clear();$('saved').textContent='';$('connection').textContent='초기화 완료 · 저장한 검토 로그는 유지됩니다';render();}catch(e){error(e);}};
$('flow-rows').onclick=e=>{const row=e.target.closest('[data-id]');if(row)choose(Number(row.dataset.id));};
document.querySelectorAll('[data-filter]').forEach(b=>b.onclick=()=>{filter=b.dataset.filter;document.querySelectorAll('[data-filter]').forEach(x=>x.classList.toggle('active',x===b));render();});
for(const id of ['decision','note'])$(id).addEventListener('input',()=>{dirty=true;$('saved').textContent='저장 전';});
$('save-review').onclick=async()=>{const id=selected;$('save-review').disabled=true;try{const f=await request('/api/review',{run_id:run,id,decision:$('decision').value,note:$('note').value});flows[id]=f;drafts.delete(id);if(selected===id){dirty=false;$('saved').textContent='저장했습니다';}render();}catch(e){error(e);}finally{$('save-review').disabled=false;}};
$('toggle-eval').onclick=()=>{const open=$('evaluation').hidden;$('evaluation').hidden=!open;$('toggle-eval').setAttribute('aria-expanded',String(open));$('toggle-eval').textContent=open?'평가 근거 닫기 ↑':'평가 근거 보기 ↗';};
$('export').onclick=async()=>{try{const data=await request('/api/state');const blob=new Blob([JSON.stringify({source:meta.source,mode:meta.mode,selection:meta.selection,...data},null,2)],{type:'application/json'});const url=URL.createObjectURL(blob);const a=document.createElement('a');a.href=url;a.download='quic-review.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}catch(e){error(e);}};
(async()=>{try{[meta,{run_id:run,flows}]=await Promise.all([request('/api/meta'),request('/api/state')]);const k=meta.results.methods.knn;$('research-title').textContent=meta.results.pilot_gate_passed?'작은 표본의 사용 기준 통과 · 추가 검증 필요':'미등록 연결을 충분히 골라내지 못했습니다';$('research-text').textContent=`등록 1,000개당 ${k.known_alerts_per_1000.toFixed(1)}개에 알림 · 미등록 흐름 ${(k.unknown_miss_rate*100).toFixed(1)}% 누락. 이 화면은 실제 점수를 보여주는 연구용 검토 시제품입니다.`;$('eval-rows').innerHTML=Object.entries(meta.results.methods).map(([name,r])=>`<tr><td>${name==='knn'?'특징 거리 (현재 시연)':'최고 분류 점수'}</td><td>${r.known_alerts_per_1000.toFixed(1)}개</td><td>${(r.unknown_miss_rate*100).toFixed(1)}%</td><td>${(r.unknown_named_miss_rate*100).toFixed(1)}%</td></tr>`).join('');$('connection').textContent='로컬 모델 준비 완료';render();}catch(e){error(e);$('connection').textContent='연결 실패';}})();
