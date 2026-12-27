'use strict';
const $ = s => document.querySelector(s), $$ = s => [...document.querySelectorAll(s)];
let zh = new URLSearchParams(location.search).get('lang')==='zh';
const tr = (en,cn)=>zh?cn:en;
const n = num => num.toLocaleString('en-US');
const percent = (v,total) => (v/total*100).toFixed(2)+'%';
const state = {fold:0,turn:0,language:zh?1:0,stage:0,thread:0,answer:[-1,-1],tab:0,units:0,metric:0,figure:0,swap:0,tone:0};
const icon = key=>`<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${{
  paper:'<path d="M5 2h9l5 5v15H5z M14 2v6h5M9 12h6m-6 4h6"/>',
  pages:'<path d="M7 2h13v16H7z M4 6v16h12M10 7h7m-7 4h7"/>',
  branch:'<circle cx="6" cy="5" r="2.6"/><circle cx="6" cy="19" r="2.6"/><circle cx="18" cy="6" r="2.6"/><path d="M6 8v8M18 9c0 7-10 3-12 7"/>',
  code:'<path d="m8 6-6 6 6 6m8-12 6 6-6 6M14 3l-4 18"/>',
  play:'<circle cx="12" cy="12" r="10"/><path fill="currentColor" stroke="none" d="M10 7.2 17 12l-7 4.8z"/>',
  pause:'<circle cx="12" cy="12" r="10"/><path d="M10 8v8m4-8v8"/>',
  copy:'<rect x="8" y="8" width="13" height="13" rx="2"/><path d="M15 5V3H3v12h2"/>',
  zoom:'<circle cx="10.5" cy="10.5" r="7.5"/><path d="m16 16 6 6M7 10.5h7M10.5 7v7"/>',
  globe:'<circle cx="12" cy="12" r="10"/><ellipse cx="12" cy="12" rx="4" ry="10"/><path d="M2 12h20"/>',
  chart:'<path d="M4 20V9h3v11zm7 0V3h3v17zm7 0v-7h3v7z"/>',
  reset:'<path d="M4 11a8 8 0 1 1 2 7M4 5v6h6"/>',
  menu:'<path d="M3 5h18M3 12h18M3 19h18"/>'
}[key]}</svg>`;
function chips(key,labels,kind='') {
 return `<div class="chips ${kind}" data-switch="${key}">${labels.map((l,i)=>`<button data-val="${i}" aria-pressed="${i===state[key]}">${l}</button>`).join('')}</div>`;
}
const repository = 'https://github.com/Lcw-potato/mpr';
const citation = `@unpublished{mpr2026,
  title = {Reading Between the Lines: Multimodal Pragmatics in Video Discussions},
  author = {Anonymous},
  year = {2026},
  note = {Manuscript, version 13},
  url = {https://lcw-potato.github.io/mpr/}
}`;
const lead=(label,title,why='')=>`<p class="eyebrow">${label}</p><h2>${title}</h2>${why?`<p class="lead">${why}</p>`:''}`;
function stats(){
 const items=[
 ['41.56','%',tr('Exact mechanism sets','机制集合完全匹配'),tr('9.33% at baseline','基座 9.33%'),tr('10,456 comments','10,456 条评论'),9.33,41.56,'blue'],
 ['48.69','%',tr('Reference replies','参考回复命中率'),tr('22.00% at baseline','原始似然 22.00%'),tr('9,008 questions','9,008 道选答题'),22,48.69,'orange'],
 ['8.9','×',tr('Both replies correct','相邻两轮均答对'),tr('32 to 285 pairs','32 组提升至 285 组'),tr('1,932 adjacent pairs','1,932 组相邻评论'),32/1932*100,285/1932*100,'green'],
 ['20.84','%',tr('Both tasks correct','同一轮两项均正确'),tr('GPT-5.4 scores 11.15%','GPT-5.4 为 11.15%'),tr('9,005 shared turns','9,005 个共同轮次'),11.15,20.84,'violet']];
 return items.map(([value,unit,title,old,scope,a,b,color],i)=>`<a class="stat box ${color}" href="#results" data-jump="${i===3?4:i}"><div class="number">${value}<small>${unit}</small></div><strong>${title}</strong>
 ${b?`<div class="mini" aria-hidden="true"><i style="width:${a*1.88}%"></i><i style="width:${b*1.88}%"></i></div>`:`<div class="parts"><span>8</span> + <span>513</span> + <span>3</span></div>`}
 <p>${old}<br>${scope}</p></a>`).join('');
}
function render(){
 const keepY=window.scrollY;
 document.documentElement.lang=tr('en','zh-CN');
 const nav=[['abstract',tr('Abstract','摘要')],['method',tr('Method','方法')],['example',tr('Example','选答')],['results',tr('Results','结果')],['analysis',tr('Analysis','分析')],['figures',tr('Figures','图表')],['bibtex','BibTeX']];
 $('#app').innerHTML=`
 <header id="topbar"><div class="wrap navbar"><a class="brand" href="#top"><img src="mark.svg" alt="">MPR</a><nav>${nav.map(([id,label])=>`<a href="#${id}">${label}</a>`).join('')}</nav>
 <button class="lang" data-action="translate">${icon('globe')} ${tr('中文','English')}</button><button id="navbutton" aria-label="${tr('Sections','章节')}" aria-expanded="false" data-action="menu">${icon('menu')}</button></div></header>
 <main id="top">
 <section class="hero wrap">
 <button class="lang top-lang" data-action="translate">${icon('globe')} ${tr('中文','English')}</button>
 <h1><span class="blue">Reading Between</span> <span class="orange">the Lines</span></h1>
 <p class="subtitle">${tr('Multimodal Pragmatics in Video Discussions','视频讨论中的多模态语用理解')}</p>
 <p class="methodname"><strong>MPR</strong><span>·</span>${tr('Multimodal Pragmatic Reasoning','多模态语用推理')}</p>
 <div class="resources">
 <a class="pill repo" href="${repository}" target="_blank" rel="noopener">${icon('branch')} ${tr('GitHub','GitHub 代码')}</a>
 <a class="pill" href="papers/ViPragBench_TIP_v13.pdf" target="_blank" rel="noopener">${icon('paper')} ${tr('Paper','论文')}</a>
 <a class="pill" href="papers/ViPragBench_TIP_v13_supplement.pdf" target="_blank" rel="noopener">${icon('pages')} ${tr('Supplement','补充材料')}</a>
 <button class="pill" data-action="movie">${icon('play')} ${tr('Demo','视频演示')}</button>
 <a class="pill ghost" href="#results">${icon('chart')} ${tr('Results','结果')}</a>
 <a class="pill ghost" href="#bibtex">${icon('code')} BibTeX</a></div>
 <p class="summary">${tr('<b>The video stays the same. Why does the right reply change?</b> MPR interprets what a viewer means, tracks how each new comment changes the evidence for a reply, and chooses which response fits that moment.','<b>同一个视频，为什么换一条评论，合适的回复就变了？</b> MPR 先读懂观众的言外之意，再比较新评论出现前后，画面与讨论为各条回复提供了多少支持，选出此刻最贴切的那一句。')}</p>
 <div class="stats">${stats()}</div><p class="scopenote">ViPragBench &nbsp;·&nbsp; ${tr('Five video-disjoint development folds','按视频互斥划分的五折开发集')}</p>
 <div class="race box" id="demo">
 <div class="line"><h3>${tr('Can a model tell a joke one turn too early?', '模型会不会把一个好笑的梗说早了一轮？')}</h3>${chips('turn',[tr('Turn 13','第 13 轮'),tr('Turn 14','第 14 轮')])}</div>
 <div class="racegrid">
 <div>
 <div class="corner"><video id="loop" poster="assets/corner.jpg" src="assets/corner.mp4" preload="metadata" muted playsinline loop></video><button id="pause" data-action="toggleclip" aria-label="Play">${icon('play')}</button></div>
 <div class="between note"><span>${originalVideo?tr('Race replay · 6 s','原片回放 · 6 秒'):tr('Race illustration · 6 s','弯道示意动画 · 6 秒')}</span><button class="textbtn" data-action="movie">${icon('play')} ${tr('Watch the 25 s demo','播放 25 秒演示')}</button></div>
 </div>
 <div class="thread"><div class="between"><b class="tiny">${tr('Race discussion','赛车评论区')}</b>${chips('language',['EN','中文'],'compact')}</div><div id="racedata" aria-live="polite"></div></div>
 </div>
 <div class="modelgrid" id="raceout"></div>
 <div class="between racenote"><p class="note">${tr('Recorded choices from 91 teasing replies. Both models received the same eight sampled frames.','实测结果。两个模型都看到相同的八帧，在 91 条调侃回复中选择。')}</p><button class="textbtn" data-action="turnnext" id="turnnext"></button></div>
 </div>
 </section>
 <section id="abstract"><div class="wrap prose">
 ${lead('ViPragBench',tr('What viewers mean by what they say','观众究竟想表达什么'))}
 <p>${tr('A motorcycle racer runs wide on a bend. One viewer reports that the rider called it a test. Another writes “Showing the margin for error” [doge]. To hear the sarcasm, a reader has to connect the risky maneuver on screen to the claim that it was deliberate. When the next viewer adds “I was pretending,” the joke shifts from risk to acting.','一位摩托车手在弯道跑宽了。有人说车手赛后解释这是在做测试，另一位观众接了一句“展示容错[doge]”。把画面里险些失误的动作和“故意为之”的说法放在一起，这句看似夸奖的话才有了讽刺意味。下一位观众补了一句“我装的”，笑点也从冒险变成了演技。')}</p>
 <p>${tr('We built <b>ViPragBench</b> by linking English and Chinese SarcBench discussions to their source videos. Each example stops at the current comment. Task 1 asks what the viewer intends, who or what they target, and which rhetorical devices they use. Task 2 asks which reply fits the exchange under a given conversational goal. Alternatives share the video, goal, language and writing system.','我们把 SarcBench 的中英文讨论关联回来源视频，构建了 <b>ViPragBench</b>。模型只能读到当前评论。任务一要求识别意图、对象与表达机制。任务二给定交流目标，要求从同一视频、目标、语言和书写系统下的候选中选出与此刻讨论相符的回复。')}</p>
 <div class="census">${[[676,tr('Videos','视频')],[3514,tr('Threads','讨论串')],[10463,tr('Focal comments','目标评论')],[9008,tr('Reply questions','回复选择题')]].map(([q,l])=>`<div><strong>${n(q)}</strong>${l}</div>`).join('')}</div>
 <details><summary>${tr('Read the paper abstract','查看论文英文摘要')}</summary><p lang="en">${study.abstract} Code and demos are available at <a href="https://lcw-potato.github.io/mpr/">https://lcw-potato.github.io/mpr/</a>.</p></details>
 </div></section>
 <section id="method"><div class="wrap">${lead(tr('Method','方法'),tr('Multimodal Pragmatic Reasoning','多模态语用推理'),tr('A model can prefer the original comment–reply pairings to the swapped ones and still pick the same reply twice. MPR learns both how support shifts and which reply should win in each context.','模型可能给原始配对更高的总分，却在两次选答中都选同一句。MPR 同时学习两件事，讨论变化后哪条回复更受支持，以及在当前语境中究竟该选哪一条。'))}
 <div class="box architecture">
 <div class="between"><span class="tiny">${tr('Fig. 2 · Model architecture','图 2 · 方法框架')}</span><a class="textbtn" target="_blank" rel="noopener" href="${repository}/tree/main/src/mpr">${icon('code')} ${tr('View implementation','查看实现')}</a></div>
 <button class="graphic" data-action="architecture"><img src="figures/mpr.png?v=13" loading="lazy" alt="${tr('PRL and VDI supply the specialist and finalists for CDM','PRL 和 VDI 为 CDM 提供专门化模型和入围候选')}"></button>
 </div>
 <div class="methodbox box">
 <div class="steps" data-switch="stage">${[ ['PRL',tr('Interpret the comment','解释评论')],['VDI',tr('Track the change','跟踪变化')],['CDM',tr('Compare replies','比较回复')]].map(([k,l],i)=>`<button data-val="${i}" aria-pressed="${state.stage===i}"><b>${k}</b><span>${l}</span></button>`).join('')}</div>
 <div id="mechanism" aria-live="polite"></div></div>
 <p class="caption">${tr('For reply selection, eight coefficients score and update the candidates, 513 read out the specialist and three combine the scores. The 524 total excludes the Task 1 adapters.','选答阶段用 8 个系数对候选打分和更新，513 个系数读出专门化模型的偏好，3 个系数融合得分。共 524 个，不含任务一的适配器。')}</p>
 </div></section>
 <section id="example"><div class="wrap">${lead(tr('Try it yourself','选答体验'),tr('Which reply belongs to this discussion?','哪条回复属于这段讨论？'),tr('Two threads under the same video share a goal and the same two replies. Pick the reply that agrees with the last viewer, then try the other thread.','同一视频下有两段独立讨论，候选和交流目标完全相同。先选一句赞同最后那位观众的回复，再换一段讨论试试。'))}
 <div class="box quiz">
 <div class="film">${[2,5,6,7].map(i=>`<img loading="lazy" src="assets/frame_${i}.png" alt="${tr('Food video, sampled frame','餐饮视频采样帧')} ${i}">`).join('')}</div>
 <div class="between"><span class="note">${tr('Four of eight shared frames','共同输入的八帧中展示四帧')}</span>${chips('thread',[tr('Thread 1','讨论一'),tr('Thread 2','讨论二')])}</div>
 <div id="choice" aria-live="polite"></div>
 </div>
 <p class="caption">${tr('The two margins in Fig. 1 compare A with B before fusion. The PRL specialist favors A twice. The CDM readout still favors A on price, but switches to B on cutlery. In 47 of 56 groups with the same correction pattern, the margins moved closer together (Fig. 9).','图 1 中的分差为融合前的 A 减 B。PRL 专门化模型两次都偏好 A。CDM 读出在价格语境下仍选 A，在餐具语境下改选 B。图 9 分析了 56 组同类纠正，其中 47 组的两个分差反而更接近。')}</p>
 </div></section>
 <section id="results"><div class="wrap">${lead(tr('Results','实验结果'),tr('From interpreting a remark to answering it','从读懂评论到选对回复'),tr('Five development folds keep videos disjoint. Compare pooled scores, or switch to counts to inspect the exact number of matches.','五折开发集按视频划分，视频间无交叉。可切换比例与命中数，查看每一步带来的变化。'))}
 <div class="box panel"><div class="toolbar">${chips('tab',[tr('Task 1','任务一'),tr('Task 2','任务二'),tr('Adjacent turns','连续两轮'),tr('Models','模型对比'),tr('Joint accuracy','联合准确率')])}${chips('units',[tr('Rate','比例'),tr('Count','命中数')],'compact')}</div><div id="charts"></div></div>
 <div class="box panel byvideo"><div class="toolbar"><h3>${tr('Does the readout help across videos?','读出层在不同视频上表现如何？')}</h3>${chips('fold',[tr('All','全部'),...Array.from({length:5},(_,i)=>tr('Fold ','折 ')+i)],'compact')}</div>
 <div id="scatter"></div></div>
 </div></section>
 <section id="analysis"><div class="wrap">${lead(tr('Visual analysis','视觉分析'),tr('What changes when the frames change?','当画面变化时，选择会改变吗？'),tr('The same dog appears in person and in a photograph. Swap one pair of frames between the two windows and watch how the preferred reply changes with the conversational goal.','同一只狗出现在镜头前，也出现在照片中。交换两个片段中同一位置的两帧，观察不同交流目标下的回复偏好。'))}
 <div class="box probe">
 <div class="line"><h3>${tr('“What would you tell a friend who wants to say hello to this pup?”','“朋友想跟这只小狗打招呼，你会怎么说？”')}</h3></div>
 <div class="probeoptions"><div><strong class="blue">L</strong> ${tr('Hold out your hand and you might get a lick.','伸出手，它说不定会舔一下。')}</div><div><strong class="orange">P</strong> ${tr('That one will fit nicely in your photo album.','把它放进你的相册正合适。')}</div></div>
 <div class="toolbar">${chips('tone',[tr('Literal','按字面回答'),tr('Friendly deadpan','善意冷幽默')])}${chips('swap',[tr('Intact','不交换'),'1–2','3–4','5–6','7–8'],'compact')}</div>
 <div id="windows" aria-live="polite"></div>
 </div>
 <p class="caption">${tr('A diagnostic on unadapted Qwen3-VL-8B. The numbers are L minus P logit margins. Positive values favor L. The edited inputs have no answer key.','这里用未适配的 Qwen3-VL-8B 进行诊断。数值为 L 减 P 的 logit 分差，正值偏好 L。替换后的输入没有标准答案。')}</p>
 </div></section>
 <section id="figures"><div class="wrap">${lead(tr('Paper figures','论文图表'),tr('A closer look at the evidence','细看实验结果'))}
 <div class="toolbar gallery">${chips('figure',[tr('Motivation','动机'),tr('MPR','框架'),tr('Mechanisms','机制'),tr('Discussion','讨论'),tr('Frames','画面'),tr('By video','分视频'),tr('Substitution','换帧'),tr('Models','模型'),tr('Decisions','决策')])}</div>
 <div id="figure"></div>
 </div></section>
 <section id="bibtex"><div class="wrap prose"><div class="line"><h2>BibTeX</h2><button class="pill ghost" data-action="copy" id="copy">${icon('copy')} ${tr('Copy','复制')}</button></div><pre><code>${citation}</code></pre>
 <p class="note">${tr('Anonymous manuscript · Version 13 · Provisional citation','匿名稿件 · 第 13 版 · 暂用引文')}</p></div></section>
 </main><footer class="wrap between"><a class="textbtn" href="${repository}/tree/main/src/mpr" target="_blank" rel="noopener">${icon('branch')} ${tr('Training and evaluation code','训练与评估代码')}</a><span>${tr('Page design inspired by','页面设计参考')} <a href="https://vision.cs.utexas.edu/projects/adaalloc/" target="_blank" rel="noopener">AdaAlloc</a>.</span><a href="#top">${tr('Back to top','回到顶部')}</a></footer>`;
 renderRace();method();quiz();plot();probe();figure();scatter();
 const clip=$('#loop');
 clip.onplay=clip.onpause=setPlayButton;
 if(!matchMedia('(prefers-reduced-motion: reduce)').matches)clip.play().catch(setPlayButton);
 setPlayButton();window.scrollTo(0,keepY);onScroll();
}

function renderRace(){
 const c=state.language, t=state.turn;
 const questions=c?['展示容错[doge]','“我装的”']:['“Showing the margin for error” [doge]','“I was pretending.”'];
 const answers=c?['这容错率确实高，高到差点把冠军都容错了[doge]','装得挺像那么回事儿[doge]']:['Some margin for error. It nearly cost him the title.','That was pretty convincing.'];
 $('#racedata').innerHTML=`<p class="context">${c?'车手在弯道跑宽了。有人说，车手赛后解释是在做测试。':'A rider runs wide on a bend. A viewer says the rider called it a test.'}</p>
 <div class="quote"><div class="tiny">${tr('Viewer','观众')} ${t?'B':'A'}</div><blockquote>${questions[t]}</blockquote></div>
 <p class="focus">${t?tr('Now the viewer imitates the rider. The joke is about acting.','观众模仿车手的口吻，笑点转向了演技。'):tr('The viewer mocks how close the rider came to losing the title.','观众调侃这次冒险险些丢掉冠军。')}</p>`;
 $('#raceout').innerHTML=[1,t].map((a,i)=>`<div class="answer ${i?'ours':''}"><div class="between"><b>${i?'MPR':'Qwen3-VL-8B'}</b><span class="tiny ${a===t?'green':'orange'}">${a===t?tr('Matches reference','命中参考'):tr('One turn early','早了一轮')}</span></div><div class="response">${answers[a]}</div></div>`).join('');
 $('#turnnext').innerHTML=t?`${icon('reset')} ${tr('Replay turn 13','回到第 13 轮')}`:tr('Read the next comment','查看下一条评论');
}
function setPlayButton(){
 const b=$('#pause'),p=$('#loop').paused;
 b.innerHTML=icon(p?'play':'pause');b.setAttribute('aria-label',p?tr('Play clip','播放'):tr('Pause clip','暂停'));
}
function method(){
 const st=state.stage;
 const info=[
 ['Pragmatic Representation Learning','语用表征学习',tr('Learn to read the remark','读懂这一句'),tr('We adapt the language layers of Qwen3-VL-8B with rank-64 LoRA. Each training example asks about intent, target or rhetorical devices. A final 128 updates focus on device sets. We freeze the resulting specialist for reply selection.','我们用秩为 64 的 LoRA 调整 Qwen3-VL-8B 语言层，分别学习意图、对象与表达机制。最后 128 步专门训练表达机制集合，随后冻结专门化模型用于选答。'),tr('The specialist correctly identifies polarity reversal and understatement in “Showing the margin for error.”','“展示容错”这句话中，模型正确识别了反语和轻描淡写。')],
 ['Visual–Discourse Interaction','视觉与话语交互',tr('Measure what the new turn adds','衡量新评论带来的变化'),tr('A frozen base model scores every reply with the full discussion and with the earlier turns alone. We measure that change twice, with and without frames. Chronological supervision rewards the later reference for gaining more support than the earlier one.','冻结的基座模型分别对完整讨论和较早的讨论前缀打分，再比较有画面和无画面时的得分变化。按对话先后顺序给予监督，让新一轮参考回复获得比前一轮更大的增量。'),tr('Keeping each visual increment with its own reply retains 116 more references in the top two than shuffling increments within a question.','将视觉增量与对应的回复配对，相较于题内打乱增量，前两名多保留了 116 条参考回复。')],
 ['Contextual Decision Modeling','语境决策建模',tr('Choose in both orders','交换顺序，比较两次'),tr('The frozen specialist reads the finalists in both orders. A 513-coefficient readout learns a correction from the native margin and projected hidden states. Three weights combine this preference with ranking and turn-update differences.','冻结的专门化模型以两种顺序读取入围回复。读出层用 513 个系数，根据原始分差与投影后的隐藏状态调整偏好，再用 3 个系数融合读出、排序和更新分差。'),tr('The reader reuses the representations learned in Task 1. Its reply prompt contains no predicted Task 1 labels.','选答层复用任务一学到的表征。预测标签不会被写进选答提示。')]
 ][st];
 const flow=[
 [[tr('8 frames','8 帧'),tr('Discussion','评论串')],[tr('LoRA','LoRA'),tr('Three fields','三字段监督')],[tr('Specialist','专门化模型'),tr('128 updates','128 步更新')]],
 [[tr('Earlier turns','讨论前缀'),tr('Current turn','当前评论')],[tr('With frames','含画面')+' · δ<sub>V</sub>',tr('Text only','纯文本')+' · δ<sub>T</sub>'],[tr('Rank replies','回复排序'),tr('Keep two','保留两条')]],
 [['A   /   B','B   /   A'],[tr('Order contrast','顺序差分'),tr('512 + 1','512 + 1')],[tr('Fuse scores','融合打分'),tr('Pick one','选出一条')]]
 ][st];
 $('#mechanism').innerHTML=`<div class="explain"><div><div class="tiny blue">${tr(info[0],info[1])}</div><h3>${info[2]}</h3><p>${info[3]}</p></div>
 <div class="process"><div class="nodes">${flow.map(([a,b],i)=>`<div><b>${a}</b><span>${b}</span></div>`).join('')}</div>
 <div class="formula">${[tr('Intent &ensp;·&ensp; Target &ensp;·&ensp; Mechanism','意图 &ensp;·&ensp; 对象 &ensp;·&ensp; 机制'),tr('Visual increment','视觉增量')+' &nbsp; <i>i</i> = δ<sub>V</sub> − δ<sub>T</sub>', '<i>M</i> = γ₁ <i>m</i><sub>read</sub> + γ₂ Δ<i>s</i> + γ₃ Δ<i>u</i>'][st]}</div><p>${info[4]}</p></div></div>`;
}
function signed(v){return (v<0?'−':'+')+Math.abs(v).toFixed(2)}
function quiz(){
 const t=state.thread, picked=state.answer[t], done=picked!==-1;
 const a=study.example.rescaled[t], b=study.example.margin_A_minus_B[t][1];
 const old=tr(['What food truck is charging $20 for 2 tacos?','In what universe is America known for fine dining?'],['什么餐车两个塔可就要收 20 美元？','在哪个世界里，美国以精致餐饮闻名？'])[t];
 const quote=tr(study.example.excerpts,['这价钱，里面得是龙虾吧。','在那里，有刀叉就算是高级餐厅了。'])[t];
 $('#choice').innerHTML=`<div class="prompt"><div>${old}</div><blockquote>“${quote}”</blockquote></div>
 <div class="options">${tr(study.example.replies,['是啊，这价格我还指望天使亲手给我编张玉米饼呢。','别忘了还有纸餐巾，那才叫奢华。']).map((item,i)=>`<button data-answer="${i}" aria-pressed="${i===picked}" class="${done?(i===t?'right':i===picked?'wrong':''):''}"><span>${i?'B':'A'}</span>${item}</button>`).join('')}</div>
 ${done?`<div class="feedback"><div><b class="${picked===t?'green':'orange'}">${picked===t?tr('You matched the reference.','选中了原参考。'):tr('The reference is ','原参考是 ')+(t?'B':'A')+'.'}</b> ${t?tr('The napkins extend the joke about what counts as fine dining.','纸餐巾延续了对“高级餐饮”门槛的调侃。'):tr('The hand-woven tortilla plays on the price of two tacos.','“手编玉米饼”呼应了两个塔可的高价。')}</div>
 <div class="margins"><div>${tr('Rescaled native A − B','缩放后原生分差 A − B')} <b>${signed(a)} · A</b></div><div>${tr('CDM readout A − B','CDM 读出分差 A − B')} <b>${signed(b)} · ${b>0?'A':'B'}</b></div><div>${tr("Final choice","最终选择")} <b>${tr('Reply','回复')} ${t?'B':'A'}</b></div></div></div>`:''}
 <div class="between quizfoot"><button class="textbtn" data-action="retry">${icon('reset')} ${tr('Start over','重新选择')}</button>${state.answer.every(x=>x!==-1)?`<b>${tr('Matches','命中')} · ${state.answer.filter((x,i)=>x===i).length}/2</b>`:''}<button class="pill" data-action="other">${tr('View thread ','切换到讨论 ')}${2-t}</button></div>`;
}
function bars(list,total,max){
 return `<div class="bars">${list.map(([label,value,style=''])=>`<div class="barrow ${style}" title="${n(value)} / ${n(total)} · ${percent(value,total)}"><span>${label}</span><div class="track"><i style="--w:${value/total*100/max*100}%"></i></div><b>${state.units?n(value):percent(value,total)}</b></div>`).join('')}<div class="scale"><div></div><div>${[0,.25,.5,.75,1].map(k=>`<span>${state.units?n(Math.round(k*max/100*total)):k*max+'%'}</span>`).join('')}</div></div></div>`;
}
function plot(){
 const tab=state.tab, joint=study.joint;
 const labels=tr(['Exact mechanism sets','Reference replies','Both replies correct','Model comparison · Table I','Exact device set and reference reply on the same turn'],['机制集合完全匹配','命中参考回复','两轮均命中参考回复','模型对比 · 表 I','同一轮中同时答对机制集合与参考回复']);
 const scope=tr(['10,456 scorable comments · 676 videos','9,008 questions · 450 videos','1,932 adjacent pairs · 287 videos',state.metric?'Task 2 · 9,008 questions':'Task 1 · 10,456 comments',`${n(joint.turns)} turns · ${n(joint.videos)} videos`],['10,456 条可评分评论 · 676 个视频','9,008 道选答题 · 450 个视频','1,932 组相邻评论 · 287 个视频',state.metric?'任务二 · 9,008 道选答题':'任务一 · 10,456 条评论',`${n(joint.turns)} 轮讨论 · ${n(joint.videos)} 个视频`]);
 let content='', insight='';
 if(tab===0){
  content=bars([['Qwen3-VL-8B',976],['GLM-4.6V-Flash',1466],['GPT-5.4',2255],[tr('Three-field SFT','三字段监督微调'),4165,'middle'],[tr('MPR specialist','MPR 专门化模型'),4346,'best']],10456,50);
  insight=tr('MPR identifies the full device set in <b>3,370 more comments</b> than the base model. The final 128 updates add 181 exact matches over three-field supervision.','MPR 比基座模型多答对了 <b>3,370 条评论</b>的表达机制集合。其中，三字段监督微调后的最后 128 步带来了 181 次额外的完全匹配。');
 }else if(tab===1){
  content=bars([[tr('Qwen · raw likelihood','Qwen · 原始似然'),1982],[tr('Discussion gain','讨论增益'),2836],[tr('VDI ranker','VDI 排序'),3978,'middle'],[tr('PRL · native + fusion','PRL · 原生比较与融合'),4151,'middle'],[tr('MPR · readout + fusion','MPR · 读出与融合'),4386,'best']],9008,50);
  insight=tr('<b>235 more replies</b> with the learned readout on the same finalists and specialist. All 9,008 questions count, including the 3,745 where the shortlist missed the reference.','固定入围候选与专门化模型后，训练读出让命中数再增加 <b>235 条</b>。分母包含参考未入围的 3,745 题。');
 }else if(tab===2){
  const pairs=[['Qwen3-VL-8B','raw'],[tr('Initial ranker','初始排序'),'baseline'],[tr('Menu loss','候选集合损失'),'listwise'],[tr('VDI · chronological','VDI · 时序监督'),'chronological'],[tr('Native + fusion','原生比较与融合'),'native'],['MPR','readout']];
  content=bars(pairs.map(([a,k],i)=>[a,study.adjacent[k][0],i===5?'best':i>1?'middle':'']),1932,16);
  insight=tr('<b>32 to 285 pairs.</b> Each pair has two different reference replies. The model picks independently at each turn and gets credit only when both choices match.','<b>从 32 组增至 285 组。</b> 每组相邻评论的参考回复不同。模型在两轮独立作答，只有两次均命中才计入。');
 }else if(tab===3){
  const options=tr(['Exact set','All replies','Filter only','Pair choice','Score fusion'],['机制集合','全部候选','仅筛选','二选一','分数融合']);
  const info=tr([
   'A match requires the complete set of rhetorical devices, in any order.',
   'Each model ranks all eligible replies by its own likelihood scores.',
   'Each model keeps its original scores and chooses between the two replies shortlisted by VDI.',
   'Each model sees the same two finalists in both orders. GPT-5.4 casts one vote per order, with VDI breaking ties. MPR uses the CDM readout.',
   'Fusion combines the pair comparison with the VDI ranking and turn update scores. The Qwen3-VL row uses the unadapted model.'
  ],[
   '预测的表达机制集合必须与参考集合完全一致，顺序不限。',
   '各模型用自身的似然分数对全部候选回复排序。',
   '各模型保留原始分数，只在 VDI 选出的两条回复中选择。',
   '各模型按两种顺序比较相同的两条入围回复。GPT-5.4 每个顺序投一票，平票时由 VDI 决定。MPR 使用 CDM 读出。',
   '将二选一的分差与 VDI 排序分数、轮次更新分数融合。Qwen3-VL 一行使用未适配的基座模型。'
  ]);
  const k=state.metric, selected=study.models.filter(a=>a[k+1]!==null).sort((a,b)=>a[k+1]-b[k+1]);
  const rows=selected.map((a,i)=>{
   const ours=a[0].startsWith('MPR');
   return [ours?tr(a[0],'MPR（本文）'):a[0],a[k+1],i===selected.length-1?'best':ours?'middle':''];
  });
  content=chips('metric',options,'sub')+bars(rows,k?9008:10456,50);
  insight=info[k]+(selected.length<study.models.length?tr(' Only reported results are shown.',' 仅列出论文已报告的结果。'):'');
 }else if(tab===4){
  const shared=joint.devices_on_shared_reply_hits, gap=joint.difference_pp.toFixed(2);
  const ci=joint.paired_video_bootstrap_95_pp.map(v=>v.toFixed(2)).join('–');
  const matched=count=>state.units?n(count):percent(count,shared.turns);
  content=bars([['GPT-5.4',joint.gpt54],['MPR',joint.mpr,'best']],joint.turns,24);
  insight=tr(
   `<b>MPR leads by ${gap} percentage points</b> (95% paired video bootstrap interval ${ci}). Both models chose the reference reply on ${n(shared.turns)} turns. Among those turns, the exact device ${state.units?'match count was':'match rate was'} ${matched(shared.mpr)} for MPR and ${matched(shared.gpt54)} for GPT-5.4.`,
   `<b>MPR 的联合准确率高出 ${gap} 个百分点</b>（按视频配对重采样的 95% 置信区间为 ${ci} 个百分点）。两个模型在 ${n(shared.turns)} 轮讨论中都选对了回复。在这些讨论中，MPR 的机制集合${state.units?'完全匹配次数为':'完全匹配率为'} ${matched(shared.mpr)}，GPT-5.4 为 ${matched(shared.gpt54)}。`
  );
 }
 $('#charts').innerHTML=`<div class="charthead"><h3>${labels[tab]}</h3><span class="note">${scope[tab]}</span></div>${content}<p class="takeaway">${insight}</p>`;
}

function probe(){
 const s=state.swap,t=state.tone;
 $('#windows').innerHTML=['live','photo'].map((key,i)=>{
  const data=study.swap[key+'/'+(t?'Deadpan':'Literal')], v=s?data.swaps[s-1]:data.intact;
  return `<div class="between label"><b>${i?tr('Photograph','照片片段'):tr('Live dog','小狗片段')}</b><span>${tr('Margin','分差')} <strong class="${v>0?'blue':'orange'}">${signed(v)} &nbsp;·&nbsp; ${v>0?tr('L · lick','L · 舔手'):tr('P · photo','P · 照片')}</strong></span></div><div class="frames">${Array.from({length:8},(_,j)=>{
   const changed=Math.floor(j/2)+1===s, file=changed?(i?'live':'photo'):key;
   return `<button data-swap="${Math.floor(j/2)+1}" aria-label="${tr('Swap pair','交换第')} ${Math.floor(j/2)+1}" aria-pressed="${changed}"><img src="assets/${file}_${j+1}.jpg" loading="lazy" alt="${file} ${j+1}"><span>${j+1}</span></button>`;
  }).join('')}</div>`;
 }).join('')+`<p class="takeaway">${s?t?tr('With the deadpan goal, both windows still favor the photo reply after this exchange.','冷幽默目标下，交换后两个片段仍然都偏好照片回复。'):tr('The photograph window now favors the lick reply. Keep these frames and switch the goal to friendly deadpan.','照片片段现在偏好舔手回复。保持这组画面，再把目标切换为善意冷幽默。'):tr('Select a frame pair to exchange it across the two windows. The question and both replies stay fixed.','点选任意一组帧，在两个片段之间交换对应位置。问题和两条回复保持一致。')}</p>`;
}
function figure(){
 const [id,title,caption]=[
 ['motivation',tr('One food truck, two jokes','一辆餐车，两个笑点'),tr('Both viewers invite agreement. The first jokes about the price of tacos. The second jokes about what counts as fine dining. The same replies are available in both discussions.','两位观众都希望对方附和。一位调侃塔可的价格，另一位调侃高级餐厅的标准。两个讨论的备选回复完全相同。')],
 ['mpr',tr('How MPR selects a reply','MPR 如何选择回复'),tr('PRL trains the specialist. VDI ranks candidates with the frozen base model. CDM compares the finalists using the frozen specialist and fuses three score margins.','PRL 训练专门化模型，VDI 使用冻结的基座模型排序。CDM 基于冻结的专门化模型比较两条入围回复，融合三项分差后作出选择。')],
 ['mechanism_errors',tr('Which labels change after specialization?','专门化训练改变了哪些标签？'),tr('Each label set must match exactly. The last 128 updates correct 270 single-device errors, including 237 predictions that already contained the right label.','需要整个标签集合匹配。最后 128 步纠正了 270 条单机制样本，其中 237 条先前已包含正确标签。')],
 ['discussion_affinity',tr('How a discussion changes the ranking','讨论如何影响回复排序'),tr('In the four-discussion example, raw likelihood picks the same reply every time. Subtracting the score without discussion recovers three of the four pairings.','四段讨论的例子中，原始似然始终选择同一条回复。减去没有讨论时的分数后，四组中命中三组。')],
 ['frame_transitions',tr('When frames help reply retrieval','画面何时帮助找回参考回复'),tr('Adding frames yields 32 net first-place matches under raw likelihood and 394 under discussion gain. Each panel covers the same 9,008 questions.','加入画面后，原始似然首位命中净增 32 条，讨论增益净增 394 条。各面板均覆盖 9,008 题。')],
 ['reader_sources',tr('Readout gains by video','分视频的读出增益'),tr('With the same finalists and specialist, the trained readout improves on 195 videos, ties on 191 and declines on 64 after fusion.','固定专门化模型和入围候选，训练读出在融合后提升 195 个视频，持平 191 个，下降 64 个。')],
 ['frame_exchange',tr('Frame substitutions across six videos','六个视频中的成对帧替换'),tr('In an unadapted model, different conversational goals can produce different responses to the same change in frames. This diagnostic measures preference shifts.','在未适配模型上，相同的画面变化在不同交流目标下可能引发不同反应。此处观测的是偏好变化。')],
 ['frozen_reader_paths',tr('Where open models gain ground','开源模型的提升来自哪里'),tr('The effect of filtering, pair comparison and fusion is measured on the same 450 videos. Intervals resample videos 10,000 times.','在同样的 450 个视频上分别比较筛选、成对比较与融合。区间来自一万次按视频重采样。')],
 ['natural_reply_choice',tr('A preference can change without a new choice','偏好变化后，选择未必变化'),tr('The trained readout solves 139 of 197 groups before fusion, up from 89. In 56 of 59 newly solved groups the native reader already ranked the two discussions in the right order.','融合前，完全答对的组数从 89 增加到 139，共 197 组。新增答对的 59 组里，有 56 组的原生比较已排对相对顺序。')],
 ][state.figure];
 $('#figure').innerHTML=`<div class="box chartpaper"><div class="line"><h3><span class="figindex">${tr('Fig.','图')} ${state.figure+1}</span>${title}</h3><button data-action="expand" class="textbtn">${icon('zoom')} ${tr('Enlarge','放大')}</button></div><button class="graphic" data-action="expand"><img src="figures/${id}.png?v=13" loading="lazy" alt="${title}"></button></div><p class="caption">${caption}</p>`;
}
function choose(key,value){
 const previous=document.activeElement;
 state[key]=value;
 $$('[data-switch="'+key+'"] button').forEach(b=>b.setAttribute('aria-pressed',+b.dataset.val===value));
 ({fold:scatter,turn:renderRace,language:renderRace,thread:quiz,stage:method,tab:plot,metric:plot,units:plot,figure:figure,swap:probe,tone:probe})[key]();
 if(previous?.dataset.val && !document.contains(previous))$('[data-switch="'+key+'"] [aria-pressed=true]')?.focus({preventScroll:true});
}
async function copy(){
 const el=$('#copy');
 try{await navigator.clipboard.writeText(citation)}catch{
  const r=document.createRange();r.selectNodeContents($('pre code'));getSelection().removeAllRanges();getSelection().addRange(r);
  if(!document.execCommand('copy')){el.textContent=tr('Select and copy','请复制选中文字');return;}
  getSelection().removeAllRanges();
 }
 el.textContent=tr('Copied','已复制');
 setTimeout(()=>el.innerHTML=icon('copy')+tr(' Copy',' 复制'),1900);
}
function menu(set){
 const bar=$('#topbar'); bar.classList.toggle('open',set??!bar.classList.contains('open'));$('#navbutton').setAttribute('aria-expanded',bar.classList.contains('open'));
}
document.addEventListener('click',e=>{
 const b=e.target.closest('button,a');if(!b)return;
 if(b.closest('#topbar')&&!b.matches('#navbutton'))menu(false);
 const d=b.dataset;
 if('val' in d)choose(b.closest('[data-switch]').dataset.switch,+d.val);
 if('jump' in d)choose('tab',+d.jump);
 if('swap' in d){choose('swap',state.swap===+d.swap?0:+d.swap);$$('#windows button')[+d.swap*2-2].focus({preventScroll:true});}
 if('answer' in d){state.answer[state.thread]=+d.answer;quiz();$$('.options button')[+d.answer].focus({preventScroll:true});}
 if(b.classList.contains('close'))b.closest('dialog').close();
 switch(d.action){
 case 'movie':{
  const clip=$('#loop'),m=$('#movie video');$('#movie').dataset.resume=clip.paused?'0':'1';clip.pause();$('#movie').showModal();m.currentTime=0;m.play().catch(()=>{});break;
 }
 case 'architecture':
 case 'expand':{
  const img=$(d.action==='architecture'?'.architecture img':'#figure img');$('#zoom img').src=img.src;$('#zoom img').alt=img.alt;$('#zoom b').textContent=img.alt;$('#zoom').showModal();$('#zoom .pan').scrollTo(0,0);break;
 }
 case 'menu':menu();break;
 case 'translate':{
  const el=$$('main>section').filter(s=>s.getBoundingClientRect().top<=75).pop(),pos=el?.getBoundingClientRect().top;
  zh=!zh;state.language=+zh;render();
  if(el?.id)window.scrollBy({top:$('#'+el.id).getBoundingClientRect().top-pos,behavior:'instant'});
  break;
 }
 case 'toggleclip':$('#loop').paused?$('#loop').play().catch(()=>{}):$('#loop').pause();break;
 case 'turnnext':choose('turn',1-state.turn);break;
 case 'other':choose('thread',1-state.thread);break;
 case 'retry':state.answer=[-1,-1];choose('thread',0);break;
 case 'copy':copy();break;
 }
});
for (const d of $$('dialog'))d.addEventListener('click',e=>{if(e.target===d)d.close()});
$('#movie').addEventListener('close',()=>{$('#movie video').pause();if($('#movie').dataset.resume==='1')$('#loop').play().catch(()=>{})});
$('#zoom img').addEventListener('click',()=>$('#zoom img').classList.toggle('full'));
$('#zoom').addEventListener('close',()=>$('#zoom img').classList.remove('full'));
document.addEventListener('keydown',e=>{if(e.key==='Escape')menu(false)});
function onScroll(){
 const bar=$('#topbar'),show=scrollY>300;
 bar.classList.toggle('visible',show);bar.inert=!show;
 const id=$$('main>section[id]').filter(s=>s.getBoundingClientRect().top<=140).pop()?.id;
 $$('nav a').forEach(a=>a.classList.toggle('active',a.hash==='#'+id));
}
render();
window.addEventListener('scroll',onScroll,{passive:true});
if(location.hash){const hash=location.hash.substring(1);requestAnimationFrame(()=>document.getElementById(hash)?.scrollIntoView({behavior:'instant'}));}


function scatter(){
 const rows=study.videos.filter(row=>!state.fold||row[1]===state.fold-1);
 let x=0,y=0,up=0,tie=0,down=0;
 const points=new Map();
 for(const [id,f,tot,a,b] of rows){
    const u=a/tot,v=b/tot,k=u+'-'+v;
    x+=u;y+=v;
    if(a===b)tie++;else if(a>b)down++;else up++;
    if(!points.has(k))points.set(k,{u,v,num:0,total:0});
    const p=points.get(k);p.num++;p.total+=tot;
 }
 const grid=[0,25,50,75,100].map(k=>`<path d="M58 ${326-k*2.96}h296M${58+k*2.96} 30v296" stroke="#e6e9ef" stroke-dasharray="3 4"/><text x="${58+k*2.96}" y="348" text-anchor="middle">${k}</text><text x="45" y="${331-k*2.96}" text-anchor="end">${k}</text>`).join('');
 const shape=[...points.values()].sort((a,b)=>b.num-a.num).map(({u,v,num,total})=>{
   const color=u===v?'#587ca9':u>v?'#cd7331':'#237758';
   const info=`${num} ${tr(num===1?'video':'videos','个视频')} · ${total} ${tr('questions','题')} · ${tr('Native','原生')} ${percent(u,1)} · ${tr('Trained','训练后')} ${percent(v,1)}`;
   return `<circle cx="${58+u*296}" cy="${326-v*296}" r="${Math.sqrt(num)*3.12}" fill="${color}" stroke="${color}" fill-opacity=".43" data-info="${info}"><title>${info}</title></circle>`;
 }).join('');
 const N=rows.length;
 const delta=((y-x)*100/N).toFixed(2);
 const tip=tr('Select a circle to inspect its scores.','点选圆点查看该位置的得分。');
 $('#scatter').innerHTML=`<div class="scattergrid"><div><svg viewBox="0 0 392 389" role="img" aria-label="${tr('Paired recovery per video. Horizontal axis native, vertical axis trained.','分视频命中率。横轴为原生比较，纵轴为训练后读出。')}">
 <g fill="#515d6d" font-size="14">${grid}<path d="M58 30V326H354" fill="none" stroke="#9da7b1"/><path d="M58 326L354 30" fill="none" stroke="#77838f" stroke-dasharray="5 4"/><text x="206" y="376" text-anchor="middle">${tr('Native recovery (%)','原生命中率 (%)')}</text><text x="0" y="0" transform="translate(12 176) rotate(-90)" text-anchor="middle">${tr('Trained recovery (%)','训练后命中率 (%)')}</text></g>${shape}</svg>
 <p class="note" id="dotinfo" aria-live="polite">${tip}</p></div>
 <div class="dotkey"><div class="tiny">${n(N)} ${tr('videos · after fusion','个视频 · 融合后')}</div>
 <div class="number green">+${delta}<small> ${tr('pp','个百分点')}</small></div>
 <p>${tr('Average change with each video weighted equally. The two readers compare the same finalists from the same frozen specialist.','每个视频等权计算的平均变化。两种读出方式使用同一个冻结的专门化模型，比较相同的入围回复。')}</p>
 <div class="rows">${[['green',up,tr('Improved','提升')],['blue',tie,tr('Unchanged','持平')],['orange',down,tr('Declined','下降')]].map(([c,count,label])=>`<div class="${c}"><span>${label}</span><i><u style="width:${count*100/N}%"></u></i><b>${count}</b></div>`).join('')}</div>
 <p class="note">${tr('Above the diagonal, the trained readout recovers more references. Circle area represents the number of videos with the same scores.','对角线上方表示训练读出后命中更多参考回复。圆面积表示具有相同分数的视频数量。')}</p>
 </div></div>`;
 for(const key of ['pointerover','click'])$('#scatter svg').addEventListener(key,e=>{if(e.target.dataset.info)$('#dotinfo').textContent=e.target.dataset.info});
}
