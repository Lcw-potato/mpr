'use strict';

// Recorded results. The reader sees the same two replies at both turns.
// Qwen and MPR were evaluated over a menu of 91, with a different shortlist at each turn.
const raceScores = {
  base: [-0.075982666, -1.464506594],
  initial: [1.165291999, -0.966983111],
  winners: [0,1],
  finalists: [[0, 1], [1, 2]]
};
const activity = {
  race: {index:'turn', picks:[null,null], reveal:[false,false], chart:0},
  food: {index:'thread', picks:[null,null], reveal:[false,false], chart:0},
  frame:0
};
const exIcon = key=>`<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${{
  next:'<path d="M4 12h15m-6-6 6 6-6 6"/>',
  tick:'<path d="m5 12 4.5 4.5L19 7"/>',
  user:'<circle cx="12" cy="7.5" r="3.5"/><path d="M5 20v-1a7 5.2 0 0 1 14 0v1"/>',
  eye:'<path d="M2 12Q12-3 22 12 12 27 2 12Z"/><circle cx="12" cy="12" r="3"/>',
  chat:'<path d="M19 4H5a2 2 0 0 0-2 2v10a2 2 0 0 0 2 2h2v4l5-4h7a2 2 0 0 0 2-2V6a2 2 0 0 0-2-2Z"/><path d="M8 9h8M8 13h5"/>',
  compare:'<path d="M3 6h17l-4-4M21 18H4l4 4M6 10v4m6-4v4m6-4v4"/>',
  layers:'<path d="M2 7l10-5 10 5-10 5Z M2 12l10 5 10-5 M2 17l10 5 10-5"/>',
  expand:'<path d="M3 9V3h6m6 0h6v6m0 6v6h-6m-6 0H3v-6"/>',
  play:'<path fill="currentColor" stroke="none" d="M6 3v18l15-9z"/>',
  pause:'<path stroke-width="4" stroke-linecap="butt" d="M8 4v16M16 4v16"/>'
}[key]}</svg>`;

function linesFor(id){
  if(id==='race')return state.language ? {
    intro:'车手过弯时跑宽了。有人说，车手赛后解释自己在做测试。',
    quotes:['展示容错 [doge]','“我装的”'],
    replies:['这容错率确实高，高到差点把冠军都容错了 [doge]','装得挺像那么回事儿 [doge]','奥斯卡欠你一座小金人']
  } : {
    intro:'A rider runs wide on a bend. A viewer says the rider called it a test.',
    quotes:['“Showing the margin for error” [doge]','“I was pretending.”'],
    replies:['Some margin for error. It nearly cost him the title.','That was pretty convincing.','The Academy owes you an Oscar.']
  };
  return {
    intro:tr(['What food truck is charging $20 for 2 tacos?','In what universe is America known for fine dining?'],['什么餐车两个塔可就要收 20 美元？','在哪个世界里，美国以精致餐饮闻名？']),
    quotes:tr(study.example.excerpts,['这价钱，里面得是龙虾吧。','在那里，有刀叉就算是高级餐厅了。']),
    replies:tr(study.example.replies,['是啊，这价格我还指望天使亲手给我编张玉米饼呢。','别忘了还有纸餐巾，那才叫奢华。'])
  };
}

function activityLayout(id){
  const race=id==='race';
  const tabs=race?tr(['Turn 13','Turn 14'],['第 13 轮','第 14 轮']):tr(['Thread 1','Thread 2'],['讨论一','讨论二']);
  return `<article id="${race?'demo':'food'}" class="experiment" data-scene="${id}">
    <header class="xp-head">
      <h3>${race?tr('Same Video, Different Comments. Which Reply Fits?', '同一段视频，不同的评论。哪句回复更合适？'):tr('Two threads about one food truck','一辆餐车，两段讨论')}</h3>
      ${chips(activity[id].index,[...tabs,exIcon('compare')+tr('Compare','对照')],'xp-tabs')}
    </header>
    <div class="xp-main">
      <div class="xp-scene">
        ${race?racePlayer():foodPlayer()}
        <div class="xp-discussion">
          <div class="xp-contextbar"><b>${exIcon('chat')}${race?tr('Race discussion','赛车讨论'):tr('Food truck discussion','餐车讨论')}</b>
          ${race?chips('language',['EN','中文'],'compact'):'<span>'+tr('Goal · Agreement','目标 · 赞同')+'</span>'}</div>
          <div class="xp-thread"></div>
        </div>
      </div>
      <div class="xp-decision" id="${race?'raceout':'choice'}"></div>
    </div>
    <div class="xp-compare" hidden></div>
  </article>`;
}

function racePlayer(){
  return `<div class="xp-media xp-player">
    <video id="loop" src="assets/corner.mp4" poster="assets/corner.jpg" preload="metadata" muted playsinline loop aria-label="${tr('Animated illustration of two riders taking a bend','两位车手过弯的示意动画')}"></video>
    <span class="xp-overlay">${tr('Race illustration','赛车示意动画')}</span>
    <div class="xp-controls">
      <button id="pause" data-action="toggleclip" aria-label="${tr('Play','播放')}">${exIcon('play')}</button>
      <input id="race-seek" type="range" min="0" max="6" value="0" step="0.01" aria-label="${tr('Playback position','播放位置')}">
      <span id="race-time">0:00 / 0:06</span>
      <button data-action="movie">${exIcon('expand')} ${tr('25 s demo','25 秒演示')}</button>
    </div></div>`;
}
function initPlayer(){
  const video=$('#loop'), range=$('#race-seek'), stamp=$('#race-time'), play=$('#pause');
  const stampOf=t=>'0:'+Math.floor(t).toString().padStart(2,'0');
  function sync(){
    const length=video.duration||6;
    range.max=length;
    range.value=video.currentTime;
    range.style.setProperty('--at',100*video.currentTime/length+'%');
    stamp.textContent=stampOf(video.currentTime)+' / '+stampOf(Math.round(length));
    range.setAttribute('aria-valuetext',stamp.textContent);
  }
  function playing(){
    const paused=video.paused;
    play.innerHTML=exIcon(paused?'play':'pause');
    play.setAttribute('aria-label',paused?tr('Play','播放'):tr('Pause','暂停'));
  }
  video.onplay=video.onpause=playing;
  video.ontimeupdate=video.onloadedmetadata=sync;
  range.oninput=()=>{video.currentTime=Number(range.value);sync()};
  video.onclick=()=>play.click();
  playing();sync();
  if(!matchMedia('(prefers-reduced-motion: reduce)').matches&&state.turn!==2)video.play().catch(playing);
}

function foodPlayer(){
  const fs=study.example.shown_frames;
  return `<div class="xp-media xp-film">
    <button class="xp-still" data-scene-action="enlarge"><img src="assets/frame_${fs[activity.frame]}.png" loading="lazy" alt="${tr('Food truck frame','餐车视频画面')}">
      <span class="xp-overlay"></span><span class="xp-large">${exIcon('expand')}</span></button>
    <div class="xp-reel">${fs.map((num,i)=>`<button data-frame="${i}" aria-pressed="${activity.frame===i}" aria-label="${tr('Show frame ','显示第 ')+num+tr('',' 帧')}"><img src="assets/frame_${num}.png" alt="" loading="lazy"><span>${num}</span></button>`).join('')}</div>
  </div>`;
}
function selectFrame(i){
  activity.frame=i;
  const f=study.example.shown_frames[i], main=$('.xp-still img');
  const label=tr(`Frame ${f} of 8`,`第 ${f} 帧 / 共 8 帧`);
  main.src=`assets/frame_${f}.png`;
  main.alt=tr('Food truck · ','餐车 · ')+label;
  $('.xp-still .xp-overlay').textContent=label;
  $$('.xp-reel button').forEach((b,j)=>b.setAttribute('aria-pressed',i===j));
}

function threadPanel(id,t){
  const race=id==='race',q=linesFor(id);
  const first=race?q.intro:q.intro[t], answer=q.quotes[t];
  return `<div class="xp-earlier"><span>${exIcon('user')}</span><p>${first}</p></div>
    ${race&&t?`<div class="xp-earlier xp-parent"><span>13</span><p>${q.quotes[0]}</p></div>`:''}
    <div class="xp-current"><span class="xp-avatar">${race?13+t:exIcon('user')}</span>
      <div><small>${race?tr('Viewer ','观众 ')+(t?'B':'A'):tr('Latest comment','当前评论')}</small>
      <blockquote>${race?answer:`“${answer}”`}</blockquote></div>
    </div>`;
}

function noteFor(id,t){
  if(id==='race')return t?tr('The viewer imitates the rider. “Convincing” picks up the joke about acting.','这位观众模仿车手的口吻。“装得挺像”正好接住了演技这个梗。'):tr('“Margin for error” makes light of a close call. The title joke spells out what was at stake.','“展示容错”把惊险失误说得很轻松，回一句“差点丢掉冠军”正好点破了风险。');
  return t?tr('The viewer mocks the idea that cutlery makes a meal fancy. The napkin joke extends that thought.','观众调侃有刀叉就算高级餐饮，纸餐巾的笑话延续了这个意思。'):tr('The lobster joke is about the price. A hand-woven tortilla would help explain the bill.','说塔可里一定有龙虾，是在调侃价格。“天使手编”顺着这个思路继续夸张。');
}

function decision(id,t){
  const s=activity[id],race=id==='race',pick=s.picks[t],shown=s.reveal[t],q=linesFor(id);
  const next=s.reveal[1-t]?2:1-t;
  const cta=next===2?tr('Compare both','对照两次选择'):race?tr('Go to turn ','查看第 ')+(13+next)+tr('',' 轮'):tr('Try thread ','查看讨论 ')+(1+next);
  const matched=pick===t;
  const instruction=race?tr('Which joke fits this comment?','哪句调侃更贴切？'):tr('Which reply agrees with the viewer?','哪句更能表达赞同？');
  const models=race?[['Qwen3-VL-8B',1],['MPR',raceScores.winners[t]]]:[[tr('PRL native','PRL 原生'),0],[tr('CDM readout','CDM 读出'),t]];
  return `<div class="xp-prompt"><h4>${instruction}</h4><button data-scene-action="${shown?'reset':'reveal'}">${shown?icon('reset')+tr('Start over','重新选择'):exIcon('eye')+tr('Show model choices','直接看模型选择')}</button></div>
    <div class="xp-answers">${q.replies.slice(0,2).map((a,i)=>`<button class="xp-card ${shown&&i===t?'is-ref':''} ${shown&&i===pick?'is-pick':''}" data-pick="${i}" aria-pressed="${i===pick}">
      <span class="xp-letter">${i?'B':'A'}</span>
      <span class="xp-reply">${a}</span>
      <span class="xp-tick" aria-hidden="true">${shown&&i===t?exIcon('tick'):''}</span>
      ${shown?`<span class="xp-badges">${i===pick?`<b class="person">${exIcon('user')} ${tr('You','你的选择')}</b>`:''}${models.map(([name,x],j)=>x===i?`<b class="model${j}">${name}</b>`:'').join('')}${i===t?`<b class="ref">${tr('Reference','参考回复')}</b>`:''}</span>`:''}
    </button>`).join('')}</div>
    ${shown?`<div class="xp-after"><p aria-live="polite"><b>${pick===null?tr('Reference','参考回复')+' '+(t?'B':'A'):matched?tr('You matched the reference','与参考一致'):tr('Reference','参考回复')+' '+(t?'B':'A')}</b><span>${noteFor(id,t)}</span></p>
    <button class="xp-go" data-go="${next}">${cta} ${exIcon('next')}</button></div>`:''}
    <div class="xp-foot"><span>${exIcon('layers')} ${race?tr('You see two replies. Recorded model choices use 91 replies and the same eight frames.','你从两句回复中选答。模型选择来自同一组 91 条候选和八帧画面的实验记录。'):tr('Four of eight frames shown. Both threads share the same reply options.','展示八帧中的四帧。两段讨论的候选回复完全相同。')}</span>
      ${!shown?`<button data-go="${1-t}">${race?(t?tr('Previous turn','上一轮'):tr('Next turn','下一轮')):tr('Other thread','切换讨论')} ${exIcon('next')}</button>`:''}
    </div>`;
}

function comparison(id){
  const race=id==='race',s=activity[id],q=linesFor(id);
  const stages=race?tr(['Qwen3-VL-8B','VDI initial ranker','MPR'],['Qwen3-VL-8B','VDI 初始排序','MPR']):tr(['PRL native','CDM readout'],['PRL 原生','CDM 读出']);
  const a=race?tr('A · Title','A · 冠军'):tr('A · Tortilla','A · 玉米饼');
  const b=race?tr('B · Acting','B · 演技'):tr('B · Napkins','B · 纸餐巾');
  const both=s.picks.every(x=>x!==null);
  if(both)stages.push(tr('You','你的选择'));
  const name=t=>race?tr('Turn ','第 ')+(13+t)+tr('',' 轮'):tr('Thread ','讨论 ')+(1+t);
  return `<div class="xp-chartbar">
      <h4>${tr('Comment–reply matches','评论与回复的对应关系')}</h4>
      <div class="xp-tabs">${stages.map((label,j)=>`<button aria-pressed="${s.chart===j}" data-phase="${j}">${label}</button>`).join('')}</div>
    </div>
    <div class="xp-map">
      <div class="xp-from">${[0,1].map(t=>`<button class="xp-turn" data-go="${t}">
        <span class="xp-back">${name(t)} ${exIcon('next')}</span><span class="xp-remark">${q.quotes[t]}</span>
      </button>`).join('')}</div>
      <svg class="xp-links" aria-hidden="true" viewBox="0 0 160 200" preserveAspectRatio="none">
        <path/><path/>
      </svg>
      <div class="xp-to">${[a,b].map((label,t)=>`<div class="xp-end">
        <b>${label}</b><span>${q.replies[t]}</span>
      </div>`).join('')}</div>
    </div>
    <div class="xp-readings" aria-live="polite" aria-atomic="true"></div>
    <div class="xp-inspect">
      <div class="xp-chartbar"><h4></h4><span></span></div>
      <div class="xp-plot">
        <div></div><div class="xp-scale"><b>${b}</b><span>0</span><b>${a}</b></div><div class="xp-unit">A − B</div>
        ${[0,1].map(t=>`<b>${name(t)}</b>
          <div class="xp-axis"><span></span><i></i></div><output></output>`).join('')}
      </div>
      <p class="xp-chartnote" aria-live="polite"></p>
    </div>
    ${race?`<details class="xp-roster"><summary>${tr('Which two replies did MPR actually compare?','MPR 最终比较的是哪两条回复？')}</summary>
       <p>${tr('The shortlist changed on turn 14. Below are the VDI finalists in rank order. The check marks the final MPR choice.','第 14 轮的入围名单换了一条。下列顺序为 VDI 排名，勾选项是 MPR 的最终选择。')}</p>
       <div>${raceScores.finalists.map((row,j)=>`<div><b>${name(j)}</b>${row.map(idx=>`<p>${idx===raceScores.winners[j]?exIcon('tick'):''}${q.replies[idx]}</p>`).join('')}</div>`).join('')}</div>
    </details>`:''}
    <div class="xp-footer"><button data-scene-action="reset">${icon('reset')} ${tr('Start over','重新选择')}</button>
     <a class="xp-go" href="${race?'#example':'#analysis'}">${race?tr('Try the food truck','试试餐车案例'):tr('Swap video frames','试试换帧')} ${exIcon('next')}</a>
    </div>`;
}

function updateChart(root){
  const id=root.dataset.scene, race=id==='race',phase=activity[id].chart;
  const personal=phase===(race?3:2), final=race&&phase===2;
  const data=race?(phase?raceScores.initial:raceScores.base):(phase?study.example.margin_A_minus_B.map(x=>x[1]):study.example.rescaled);
  const choices=personal?activity[id].picks:final?raceScores.winners:data.map(x=>x>0?0:1);
  const max=race?1.65:11.3;
  root.querySelectorAll('[data-phase]').forEach((b,i)=>b.setAttribute('aria-pressed',i===phase));
  const from=root.querySelectorAll('.xp-turn'), to=root.querySelectorAll('.xp-end');
  const same=choices[0]===choices[1];
  const paths=root.querySelectorAll('.xp-links path');
  const readings=choices.map((target,i)=>{
    const y=i?153:47;
    const end=(target?153:47)+(same?(i?10:-10):0);
    paths[i].setAttribute('d',`M0 ${y} C74 ${y} 86 ${end} 160 ${end}`);
    to[i].classList.toggle('xp-used',choices.includes(i));
    const name=from[i].querySelector('.xp-back').textContent.trim();
    const outcome=i===target?tr('match','与参考一致'):tr('miss','与参考不同');
    return `<span class="xp-route">${name} → ${'AB'[target]} <small>${outcome}</small></span>`;
  });
  const hits=choices.reduce((sum,x,j)=>sum+(x===j),0);
  root.querySelector('.xp-readings').innerHTML=`${readings.join('')}<b>${tr(`${hits} of 2 references matched`,`与参考一致 ${hits} / 2`)}</b>`;
  const box=root.querySelector('.xp-inspect');
  box.hidden=personal;
  const roster=root.querySelector('.xp-roster');
  if(roster){roster.hidden=personal;roster.open=final}
  if(personal)return;
  box.querySelector('.xp-plot').hidden=final;
  box.querySelector('h4').textContent=final?tr('From 91 replies to two finalists','从 91 条回复中选出两条'):tr('Reply preference','回复偏好');
  box.querySelector('.xp-chartbar span').textContent=final?'':race?(phase?tr('Initial ranking score','初始排序分数'):tr('Mean log probability · nats per token','平均对数概率 · 纳特 / 词元')):(phase?tr('CDM margin before fusion','融合前的 CDM 分差'):tr('Rescaled PRL margin','缩放后的 PRL 分差'));
  if(final){
    box.querySelector('.xp-chartnote').textContent=tr('The reference moves from third under Qwen to first under VDI on turn 13. On turn 14 it ranks first under both. MPR picks the first finalist each time.','第 13 轮的参考回复从 Qwen 的第 3 名升至 VDI 的第 1 名。第 14 轮的参考回复在两者中都排第 1。MPR 两次都选中了各自的第一名。');
    return;
  }
  root.querySelectorAll('.xp-axis').forEach((axis,j)=>{
    const v=data[j], x=v/max*50;
    axis.style.setProperty('--at',50+x+'%');
    axis.style.setProperty('--start',Math.min(50,50+x)+'%');
    axis.style.setProperty('--extent',Math.abs(x)+'%');
    const o=axis.nextElementSibling;
    axis.classList.toggle('xp-left',v<0);
    o.textContent=signed(v);
  });
  const detail=race?(phase?
    tr('VDI gives the title joke a lead on turn 13. The acting joke takes the lead on turn 14. These initial ranking scores compare the same two replies, before the shortlist changes.','VDI 初始排序让冠军梗在第 13 轮领先，第 14 轮改为演技梗领先。这里比较相同的两条回复，此后入围名单会变化。'):
    tr('Qwen scores the acting joke higher twice. Its lead grows from 0.08 to 1.46 nats per token. Switch to VDI to see which turn changes sides.','Qwen 两次都给演技梗更高的平均对数概率，优势从每词元 0.08 增至 1.46 纳特。切换到 VDI，看看哪一轮改变了偏好。')):
    (phase?
    tr('Only the cutlery thread crosses zero. The margins move closer together, yet the readout now picks both references. This comparison precedes score fusion.','只有谈餐具时，分差才从正变负。两组分差虽然更接近了，读出层却能在融合前就选对两条回复。'):
    tr('Both rescaled native margins favor the tortilla joke. Switch to the CDM readout to see what happens near zero.','缩放后的原生分差都偏向玉米饼。切换到 CDM 读出，看看零点附近发生了什么。'));
  root.querySelector('.xp-chartnote').textContent=detail;
}

function showActivity(id){
  const s=activity[id], t=state[s.index], compare=t===2;
  const root=$(id==='race'?'#demo':'#food');
  const main=root.querySelector('.xp-main'), report=root.querySelector('.xp-compare');
  const leaving=main.hidden;
  main.hidden=compare;report.hidden=!compare;
  if(id==='race'){
    const v=$('#loop');
    if(compare&&!leaving){s.resume=!v.paused;v.pause()}
    if(leaving&&!compare&&s.resume)v.play().catch(()=>{});
  }
  if(compare){report.innerHTML=comparison(id);updateChart(root)}
  else{
    root.querySelector('.xp-thread').innerHTML=threadPanel(id,t);
    root.querySelector('.xp-decision').innerHTML=decision(id,t);
    if(id==='food')selectFrame(activity.frame);
  }
}
function renderRace(){showActivity('race')}
function quiz(){showActivity('food')}

document.addEventListener('click',e=>{
  const b=e.target.closest('.experiment button');
  if(!b)return;
  const root=b.closest('.experiment'),id=root.dataset.scene,s=activity[id],t=state[s.index],d=b.dataset;
  if('frame' in d){selectFrame(Number(d.frame));return}
  if('phase' in d){s.chart=Number(d.phase);updateChart(root);return}
  if(d.sceneAction==='enlarge'){
    const img=$('.xp-still img');
    $('#zoom img').src=img.src;$('#zoom img').alt=img.alt;$('#zoom b').textContent=img.alt;
    $('#zoom').showModal();$('#zoom .pan').scrollTo(0,0);return;
  }
  if('go' in d||d.sceneAction==='reset'){
    if(d.sceneAction==='reset'){s.picks=[null,null];s.reveal=[false,false];s.chart=0}
    const next=Number(d.go||0);
    choose(s.index,next);
    root.querySelector('.xp-head button[aria-pressed=true]').focus({preventScroll:true});
    if(root.getBoundingClientRect().top<60||root.getBoundingClientRect().bottom>innerHeight-10)root.scrollIntoView({block:'start'});
    return;
  }
  if('pick' in d||d.sceneAction==='reveal'){
    if('pick' in d)s.picks[t]=Number(d.pick);
    s.reveal[t]=true;
    const area=root.querySelector('.xp-decision');
    area.innerHTML=decision(id,t);
    const target=area.querySelector('button[aria-pressed=true]')||area.querySelector('[data-go]');
    target.focus({preventScroll:true});
    if(area.querySelector('.xp-after').getBoundingClientRect().bottom>innerHeight-12)
      (root.offsetHeight<=innerHeight-85?root:area).scrollIntoView({block:'center'});
  }
});

document.addEventListener('keydown', e=>{
  if(!['ArrowLeft','ArrowRight','Home','End'].includes(e.key)||e.ctrlKey||e.altKey||e.metaKey)return;
  const choices=e.target.closest('.xp-tabs,.xp-reel,#windows,.sw-controls .chips');
  if(!choices||!e.target.matches('button'))return;
  const buttons=[...choices.querySelectorAll('button')];
  const step=e.key==='ArrowLeft'?-1:1;
  const i=e.key==='Home'?0:e.key==='End'?buttons.length-1:(buttons.indexOf(e.target)+step+buttons.length)%buttons.length;
  e.preventDefault();
  buttons[i].focus({preventScroll:true});
  if(buttons[i].getAttribute('aria-pressed')!=='true')buttons[i].click();
});
