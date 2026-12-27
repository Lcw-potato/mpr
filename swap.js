'use strict';

function swapLayout(){
 const strip=(key,first)=>`<span class="sw-strip sw-${key}">${[0,1].map(j=>`<img loading="lazy" alt="" src="assets/${key}_${first+j}.jpg">`).join('')}</span>`;
 const pairs=[1,3,5,7].map((first,i)=>{
  const range=first+'–'+(first+1);

  return `<button type="button" data-pair="${i+1}" aria-label="${tr('Swap frames ','交换帧 ')}${range}" aria-pressed="false">
   ${strip('live',first)}
   <span class="sw-range"><svg viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M6 17V3L2 7m4-4 4 4m4-4v14l-4-4m4 4 4-4"/></svg>${range}</span>
   ${strip('photo',first)}
  </button>`;
 }).join('');
 const names=tr(['Live dog','Photograph'],['小狗片段','照片片段']);
 return `<h3>${tr('“What would you tell a friend who wants to say hello to this pup?”','“朋友想跟这只小狗打招呼，你会怎么说？”')}</h3>
 <div class="sw-options">
  <div><strong class="blue">L</strong> ${tr('Hold out your hand and you might get a lick.','伸出手，它说不定会舔一下。')}</div>
  <div><strong class="orange">P</strong> ${tr('That one will fit nicely in your photo album.','把它放进你的相册正合适。')}</div>
 </div>
 <div class="between sw-controls">
  <div role="group" aria-labelledby="sw-goal"><b class="tiny" id="sw-goal">${tr('Goal','交流目标')}</b>${chips('tone',[tr('Literal','按字面回答'),tr('Friendly deadpan','善意冷幽默')])}</div>
  <button type="button" id="sw-reset" class="textbtn">${icon('reset')} ${tr('Reset frames','还原画面')}</button>
 </div>
 <div id="windows" role="group" aria-label="${tr('Exchange two frames between the live dog and photograph windows','在小狗和照片片段之间交换两帧画面')}">
  <div class="sw-labels"><b>${names[0]}</b><span class="tiny">${tr('Swap','交换')}</span><b>${names[1]}</b></div>
  ${pairs}
 </div>
 <div class="sw-results" aria-live="polite" aria-atomic="true">
  <div class="sw-row sw-head">
   <b>${tr('L − P margin','L − P 分差')}</b>
   <div class="sw-scale"><span class="orange">−20 · P</span><span>0</span><span class="blue">L · +20</span></div>
   <span><i></i>${tr('Original','原始')}</span><span><i></i>${tr('Now','当前')}</span><span>${tr('Favors','偏好')}</span>
  </div>
  ${names.map((name,i)=>`<div class="sw-row" data-window="${i?'photo':'live'}">
   <b>${name}</b>
   <div class="sw-axis" aria-hidden="true"><span></span><i></i><em></em></div>
   <span class="sw-was"></span><strong class="sw-value"></strong><strong class="sw-choice"></strong>
  </div>`).join('')}
  <p class="takeaway"></p>
 </div>`;
}

function probe(){
 const s=state.swap, deadpan=state.tone===1;
 const grid=$('#windows'), reset=$('#sw-reset');
 grid.onclick=event=>{
  const pair=event.target.closest('button[data-pair]');
  if(pair)choose('swap',s===+pair.dataset.pair?0:+pair.dataset.pair);
 };
 reset.onclick=()=>{if(s)choose('swap',0)};
 reset.setAttribute('aria-disabled',!s);
 for(const button of grid.querySelectorAll('button')){
  button.setAttribute('aria-pressed',+button.dataset.pair===s);
 }
 for(const row of $$('.sw-row[data-window]')){
  const data=study.swap[row.dataset.window+'/'+(deadpan?'Deadpan':'Literal')];
  const value=s?data.swaps[s-1]:data.intact;
  row.style.setProperty('--orig',50+data.intact*2.5+'%');
  row.style.setProperty('--now',50+value*2.5+'%');
  row.style.setProperty('--ratio',value/20);
  row.style.setProperty('--preference',value>0?'var(--blue)':'var(--orange)');
  row.querySelector('.sw-was').textContent=signed(data.intact);
  row.querySelector('.sw-value').textContent=signed(value);
  row.querySelector('.sw-choice').textContent=value>0?tr('L · lick','L · 舔手'):tr('P · photo','P · 照片');
 }
 $('.sw-results .takeaway').textContent=s?
  (deadpan?tr('After the swap, the model favors P more strongly in both windows. Switch to Literal to compare the same frames.','交换后，两个片段对 P 的偏好都更强了。切换为按字面回答，对比同一组画面。'):
   tr('The model switches from P to L for the photograph and keeps L for the live dog. Try Friendly deadpan with these frames.','照片片段的分差由负转正，偏好从 P 转向 L。小狗片段仍偏好 L。保留这些画面，试试善意冷幽默。')):
  (deadpan?tr('The model favors P in both windows. Select a pair of frames to see how the margins change.','两个片段都偏好 P。选一组帧交换，观察模型对照片回复的偏好如何变化。'):
   tr('The model favors L for the live dog and P for the photograph. Select a pair to see which preference changes.','小狗片段偏好 L，照片片段偏好 P。选一组帧交换，看看哪个片段的偏好会改变。'));
}
