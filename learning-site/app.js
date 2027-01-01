
const $=s=>document.querySelector(s),$$=s=>[...document.querySelectorAll(s)],app=$('main'),modal=$('dialog')
const icon=(n,w=19)=>`<svg width="${w}" height="${w}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${ICONS[n]}</svg>`
const pad=n=>String(n).padStart(2,'0'),esc=s=>s.replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;')
const pages=['home','lab','code','defense'],nav=['学习路线','互动实验','源码导读','答辩训练']
let state={done:[],marks:[],last:0,notes:{}}
try{Object.assign(state,JSON.parse(localStorage.getItem('z1-course:v1')))}catch{}
function save(){try{localStorage.setItem('z1-course:v1',JSON.stringify(state))}catch{toast('浏览器未允许本地存储，进度仅本次有效')}}
let timer
function toast(msg){$('#toast').textContent=msg;clearTimeout(timer);timer=setTimeout(()=>$('#toast').textContent='',2400)}
function header(p){
$('header').innerHTML=`<div class="wrap top"><a class="logo" href="#home" aria-label="Z1 Lab 首页"><svg viewBox="0 0 45 36" width="42" height="36" fill="currentColor"><path d="M1 10 7 1H39L32 10H1ZM6 25 16 12H29L19 25H6ZM0 35 6 27H37L31 35H0ZM33 25 44 10V25Z"/></svg>Z1 Lab</a><nav>${nav.map((x,i)=>`<a href="#${pages[i]}" ${+p===i?'aria-current="page"':''}>${x}</a>`).join('')}</nav><div class="tools"><button data-act="search" class="search" aria-label="搜索课程">${icon('Search',18)}<span>搜索课程</span><kbd>/</kbd></button><button data-act="book" aria-label="我的收藏" title="我的收藏">${icon(state.marks.length?'BookmarkCheck':'Bookmark',21)}</button></div></div>`
}
function draw(i){
let more='',line=(x,y,u,v,a='')=>`<path d="M${x} ${y}L${u} ${v}" ${a}/>`,dot=(x,y,r,a='')=>`<circle cx="${x}" cy="${y}" r="${r}" ${a}/>`,orange='stroke="#f45520"',fill='fill="#fe6026" stroke="#fe6026"',paper='fill="#fff"'
if(!i){
more=`<g stroke="#b4babd" stroke-dasharray="3 3"><path d="M35 102V12M11 86H163M35 102L137 52M16 54A80 80 0 0 1 149 71"/></g>
<path d="M22 86l36-16 35 14-36 17z" fill="#e4e6e7"/><path d="M22 86v5l35 15 36-17v-5M57 101v5"/>
<path d="M41 83v-9h33v9q-17 10-33 0Z" fill="#eef0f0"/><ellipse cx="57.5" cy="74" rx="16.5" ry="4.8" fill="white"/>
<path d="M48 74V61l23-37 14 9-19 34v7Z" fill="#fff"/><path d="M70 34l7-14 48 15-3 13Z" fill="white"/><path d="M116 42l8-6 16 20-9 7Z" fill="#f2f4f4"/><path d="M129 62l11-7 5 7-12 7zM134 69v9l4 2m6-17 7 6-1 6"/>${[[57,64,11],[78,28,11],[121,41,8],[135,59,6]].map(([x,y,r])=>dot(x,y,r,paper)+dot(x,y,r*.55,fill)).join('')}<g ${orange}><path d="M36 59q0-25 22-32l-6 7m6-7-8-1M98 12q15 1 19 13l-6-3m6 3 1-7"/></g>`}
if(i===1) more=`<path d="M21 23v69M13 92h146M22 42h13l5-10 8 20 8-20 8 20 8-20 8 20 6-10h16M22 74h28m25-8H50v16h25m-8-14v12m0-6h36"/><g stroke="#9da5aa">${Array.from({length:9},(_,j)=>line(13,32+j*7,21,24+j*7)+line(24+j*15,98,30+j*15,92)).join('')}</g><rect x="103" y="28" width="37" height="57" rx="3" fill="#e8ebec"/><path d="M109 85v7m24-7v7"/><path d="M141 54h26l-7-5m7 5-7 5M103 18h37l-6-4m6 4-6 4" ${orange} stroke-width="2"/><text x="115" y="62" stroke="none" fill="#323539" font-style="italic">M</text>`
if(i===2){
let layers=[[31,56,81],[18,43,68,93],[18,43,68,93],[42,68]]
layers.forEach((l,a)=>l.forEach(y=>layers[a+1]?.forEach(v=>more+=line(25+a*43,y,68+a*43,v,'stroke="#a1a8ae" stroke-width="1"'))))
layers.forEach((l,a)=>l.forEach((y,b)=>more+=dot(25+a*43,y,6,a===3||a==1&&b==1||a==2&&b==2?fill:paper)))
}
if(i===3)more=`<path d="M10 55h157l-6-5m6 5-6 5m-16-5v33H30V59m-4 6 4-7 4 7M91 45V17h54v26" /><rect x="48" y="40" width="40" height="30" fill="white"/><rect x="106" y="40" width="32" height="30" fill="#f05a23" stroke="none"/>${dot(30,55,8,paper)}<path d="M54 57h9l8-8v12l10-5M111 55h22m-6-5 6 5-6 5"/>`
if(i===4)more=`<path d="M19 13v78h146"/><path d="M20 40H161M20 65H161" stroke="#d4d7d9" stroke-dasharray="3 3"/><path d="M20 88C50 80 40 4 73 32S99 66 121 48Q140 32 159 45"/><path d="M20 88C61 89 43 29 100 42T161 42" ${orange} stroke-width="3"/>`
if(i===5)more=`<path d="M20 37l30-16 30 16-30 16zM20 37v36l30 16 30-16V37M50 89V53" stroke-dasharray="4 3"/><path d="M82 54h25l-6-5m6 5-6 5" ${orange} stroke-width="2"/><path d="M111 42l24-13 24 13-24 13zM111 42v27l24 12 24-12V42M135 81V55" fill="#e9eced"/><path d="M135 55l24-13v27l-24 12Z" ${fill}/>`
return `<svg class="figure" viewBox="0 0 180 110" aria-hidden="true" stroke="#343a3f" stroke-width="1.55" fill="none" stroke-linejoin="round" stroke-linecap="round">${more}</svg>`
}
function row(i){return `<a class="row" href="#lesson/${i}">${state.done.includes(i)?icon('CheckCircle2',17):`<small>${pad(i+1)}</small>`}<span>${lessons[i][0]}</span>${icon('ChevronRight',16)}</a>`}
function home(){
let n=state.done.length,next=state.done.includes(state.last)?lessons.findIndex((_,i)=>!state.done.includes(i)):state.last
return `<section class="hero"><div class="wrap stage"><div class="intro"><div class="eyebrow"><i></i> UNITREE Z1 <b>/</b> ROBOTICS COURSE</div><h1>从零学会机械臂<br>自适应<span>柔顺控制</span></h1>
<p>从一次推物实验出发，掌握导纳控制、强化学习<br class="wide">与仿真到真机的迁移方法。</p><div class="actions"><a class="btn main" href="#lesson/${Math.max(next,0)}">${n===18?'重新学习':n||next?'继续学习':'开始学习'} ${icon('ArrowRight')}</a><button class="btn" data-act="video">${icon('CirclePlay',21)} 仿真演示</button></div></div>
<div class="scene"><img src="z1.png" alt="宇树 Z1 机械臂夹持橙色 T 形推板推动灰色物块"><svg viewBox="0 0 710 532.5" fill="none" aria-hidden="true"><g stroke="#9da1a2" stroke-width="1.05"><path d="M302 165 232 95H116M529 381l62-61h83"/><path d="M53 345v16m-8-8h16M625 157v16m-8-8h16M302 440v16m-8-8h16"/></g><g fill="#fa5621" stroke="white" stroke-width="2"><circle cx="302" cy="165" r="5"/><circle cx="529" cy="381" r="5"/></g><g fill="#474d51" font-size="14" font-family="Consolas,monospace"><text x="116" y="85">Z1 · 6 DOF</text><text x="596" y="309">T-PUSHER</text></g><g transform="translate(623 448)" stroke="#737b80" stroke-width="1.4"><path d="M0 0v-32m-3 5 3-5 3 5M0 0l-28 14 3-6m-3 6h6"/><path d="M0 0l27 13-3-6m3 6h-6" stroke="#f45723"/></g><g font-size="12" font-family="Consolas" fill="#596168"><text x="619" y="408">Z</text><text x="583" y="470">Y</text><text x="655" y="470" fill="#ed521c">X</text></g></svg></div></div></section>
<section class="wrap route"><div class="between"><h2>学习路线 <small>6 个模块 <em>·</em> 18 节课</small></h2><div class="progress">已完成 <strong>${n}</strong> / 18 <progress value="${n}" max="18"></progress></div></div>
<div class="cards">${modules.map(([name,desc],i)=>`<section class="card"><a class="cardtop" href="#lesson/${[0,1,2].map(j=>i*3+j).find(j=>!state.done.includes(j))??i*3}"><div><label>MODULE ${pad(i+1)}</label><h3>${name}</h3><p>${desc}</p></div>${draw(i)}</a>${[0,1,2].map(j=>row(3*i+j)).join('')}</section>`).join('')}</div></section>`
}


let current=0,oral=0
const link=(url,title,ico='ArrowRight',type='')=>`<a class="btn ${type}" href="#${url}">${title}${icon(ico,17)}</a>`
const setup=`git clone https://github.com/Ap1us0/Z1-Adaptive-Compliance.git
cd Z1-Adaptive-Compliance
conda create -n z1-v4 python=3.11 pip -y
conda activate z1-v4
python reproduction/check_files.py
python -m pip install -r reproduction/requirements-cpu.txt
python -m pip install -e . --no-deps
python -m pytest -q
python reproduction/results.py
python reproduction/smoke.py
python reproduction/offline_replay.py --csv reproduction/sample/Heavy-Rough.csv`
const figure=(src,alt)=>`<button class="pic" data-act="pic"><img src="${src}.png" alt="${alt}">${icon('Maximize2',17)}</button>`
const bookIcon=()=>state.marks.includes(current)?icon('BookmarkCheck')+' 已收藏':icon('Bookmark')+' 收藏'
function read(i){
current=i;state.last=i;save()
let m=Math.floor(i/3),l=lessons[i],a=l[13]
return `<div class="wrap page lesson"><aside><a class="back" href="#home">${icon('ArrowLeft',16)} 学习路线</a>${modules.map(([name],k)=>`<details ${m===k?'open':''}><summary>${pad(k+1)}　${name}</summary>${[0,1,2].map(j=>row(k*3+j)).join('')}</details>`).join('')}</aside><article><div class="between"><label>LESSON ${pad(i+1)}　/　${modules[m][2]}</label><button data-act="mark">${bookIcon()}</button></div><h1>${l[0]}</h1><p class="muted">${l[1]}</p>
${a==='video'?`<video controls playsinline preload="metadata" src="demo.mp4"></video><small>MuJoCo · 推物仿真对照</small>`:i===1?figure('contact','项目仿真场景'):''}
<p>${l[2]}</p><p>${l[3]}</p><div class="eq">${l[4]}</div>
${['training','loop','cases'].includes(a)?figure(a,{training:'三组策略的训练曲线',loop:'非对称 SAC 自适应导纳控制系统',cases:'三种子跨工况对照'}[a]):''}
<details class="solution"><summary>${hints[i][0]}</summary><p>${hints[i][1]}</p></details><h3 style="margin-top:24px">举个例子</h3><p>${l[5]}</p><section class="task"><h3>${icon('NotebookPen',21)} 动手试试</h3><p>${l[6]}</p>
${a==='setup'?`<pre id="commands">${setup}</pre><button class="btn" data-act="copy">${icon('Copy')}复制命令</button>`:''}
<div class="actions">${({lab:link('lab','调节导纳参数','SlidersHorizontal'),trace:link('lab/trace','回放两组轨迹','LineChart'),cases:link('lab/cases','比较三种子','LineChart'),defense:link('defense','开始答辩训练','GraduationCap')})[a]||''}${link('code/'+l[11]+'/'+l[12]+'/'+i,l[11],'Code2')}</div></section>
<section class="quiz"><label>CHECKPOINT　/　课后自测</label><h3>${l[7]}</h3>${l[8].map((v,j)=>`<button data-act="quiz" data-j="${j}"><b>${'ABC'[j]}</b>${v}</button>`).join('')}<div id="feedback" role="status">${state.done.includes(i)?'这节课已通过，可以再次练习。':'答对后自动记录学习进度。'}</div></section>
<details class="note" ${state.notes[i]?'open':''}><summary>我的笔记</summary><textarea placeholder="用自己的话写下这节课的关键点，自动保存在当前浏览器。" aria-label="课程笔记">${esc(state.notes[i]||'')}</textarea></details><div class="between bottom">${link(i?'lesson/'+(i-1):'home',i?'上一课':'学习路线','ArrowLeft')}${link(i<17?'lesson/'+(i+1):'defense',i<17?'下一课':'答辩训练','ArrowRight','main')}</div></article></div>`
}
function answer(t){
let k=+t.dataset.j,l=lessons[current],yes=l[9]===k
$$('.quiz button').forEach(b=>b.className='')
t.className=yes?'right':'wrong'
$('#feedback').textContent=(yes?'答对了。':'再想想。')+l[10]
if(yes&&!state.done.includes(current)){
state.done.push(current);save()
$('aside a[href="#lesson/'+current+'"]').innerHTML=icon('CheckCircle2',17)+`<span>${l[0]}</span>`+icon('ChevronRight',16)
toast(state.done.length===18?'18 节课已全部通过！':`已通过 ${state.done.length} / 18 节课`)
}
}
const guides=[
'从测试工况的质量和摩擦范围开始，分清校准数据和独立测试数据。',
'看规划器何时接近、推进和撤离，找出切换阶段的判断条件。',
'先看增量缩放和限幅，再读保护约束和积分过程。',
'沿着动量残差追到末端估计力。注意滤波更新和所用的雅可比矩阵。',
'从一个策略步追到多次底层更新，分清参考轨迹和修正后的目标。',
'先数输入特征，再看奖励、到位条件和回合结束条件。',
'沿着批量样本找到价值目标、策略损失和温度系数更新。',
'对照 env.py 的输入顺序，检查归一化、历史更新和复位。',
'核对每个种子的场景编号。比较全样本和共同成功子集时留意分母。',
'找到逐帧对照和误差检查。该脚本只做离线验证。',
'检查命令行参数、随机种子与模型保存时机。',
'检查方法、种子和测试场景如何组成配对数据。']
const files=Object.keys(FILES),lines=[54,98,113,207,485,180,90,43,14,18,62,224]
function code(name,num,from){
const k=Math.max(files.indexOf(name),0),f=files[k],ln=+num||lines[k],rows=FILES[f].split('\n')
let back=lessons[from]?+from:lessons.findIndex(l=>l[11]===f)
if(back<0)back=[14,0,3,5,1,9,7,16,12,15,8,13][k]
return `<div class="wrap page"><div class="between"><h2>源码导读</h2>${link('lesson/'+back,'回到第 '+pad(back+1)+' 课','BookOpen')}</div><div class="codegrid"><div class="filelist">${files.map((v,j)=>`<a href="#code/${v}" class="${k===j?'active':''}">${icon('FileText',16)}${v}</a>`).join('')}</div><div style="min-width:0"><h3>${f}</h3><p class="muted">${guides[k]}</p><div class="between filepath"><span>${k<8?'src/z1_compliance/v4/':k<10?'reproduction/':'scripts/'}${f}</span><button data-act="jump">${icon('ArrowDown',16)} L${ln}</button></div><pre class="code" tabindex="0">${rows.map((x,j)=>`<span ${ln===j+1?'id="focusline"':''}><b>${j+1}</b>${esc(x)}</span>`).join('')}</pre><p class="muted">V4 源码快照 · 仅供阅读。${lessons[back][11]===f?lessons[back][6]:''}</p></div></div></div>`
}
function jump(){let f=$('#focusline');if(f)$('.code').scrollTop=f.offsetTop-48}
const questions=[
['请用一分钟介绍你的课题。','面对质量和摩擦未知的物块，我让 Z1 根据接触状态在线调整柔顺程度。策略输出双轴刚度和阻尼增量，由底层导纳控制器修正轨迹。仿真中六类工况有五类平均运动更平滑，侧向扰动下的到位仍是问题。',17,'从任务说起，给出一个数字和一个限制。'],
['已有导纳控制，为什么还要用强化学习？','一组固定增益要兼顾轻载缓冲与重载推进。强化学习能利用受力及短历史，随状态调节增益。在线组相对调优固定组平均 jerk RMS 降低约 9.97%。和冻结组的差异还存在统计不确定性。',11,'解释固定参数的取舍，再给出两个对照。'],
['没有腕部六维力传感器，力从哪里来？','由关节状态、力矩和模型构建广义动量观测器，估计外部关节力矩，再通过雅可比映射和滤波得到平面力。摩擦和工具偏差都会影响残差，需要在真实设备上核对。',5,'讲清估计的输入、输出和误差来源。'],
['为什么 Critic 能看到更多信息？','训练时仿真能提供质量等附加量，帮助价值估计。Actor 保持 55 维输入。评估非对称结构的贡献，应与同样启用域随机化的对称方法比较。',8,'区分训练信息和部署信息。'],
['如何防止刚度突然升高？','对增量和范围做限制，开启保护时检查阻尼比、正向刚度变化率与能量预算。增刚会注入额外势能，位移越大代价越大。不能据此声称全系统无条件稳定。',10,'解释能量项，再说约束适用范围。'],
['平滑性是不是被失败场景拉高了？','是的，侧向扰动贡献总体均值差的约 79.7%，两组均未通过该类。另看固定组和在线组三种子都成功的 39 个场景，平均降幅约 2.82%。',14,'说出共同成功子集的定义。'],
['成功率和峰值力也改善了吗？','与调优固定组相比，在线组平均成功率约从 83.33% 变到 82.64%，48 个场景的平均原始峰值力从 24.25 N 降至 21.19 N，但配对区间包含零。在共同成功的 39 个场景中，该值从 18.39 N 变到 18.57 N。主要证据在平滑性。相对冻结组，到位率提高约 2.78 个百分点。',13,'每个数字都要说清基线。'],
['现在能说已完成 Sim2Real 吗？','目前完成仿真和一批日志的离线推理一致性核对。真实驱动接口、时延、工具参数与接触响应仍待验证。真机结论要来自现场实验。',16,'分清日志回放与物理实验。']]
function defense(i){
oral=questions[i]?i:0
let [q,a,l,h]=questions[oral]
return `<div class="wrap page narrow"><div class="between"><h2>答辩训练</h2><button data-act="shuffle">${icon('RotateCcw')}随机抽题</button></div><div class="nums">${questions.map((_,j)=>`<a href="#defense/${j}" class="${j===oral?'on':''}">${pad(j+1)}</a>`).join('')}</div><section class="panel"><label>QUESTION ${pad(oral+1)} / 08</label><h2>${q}</h2><p class="muted">${h}</p><textarea aria-label="练习回答" placeholder="先试着说一遍，或写下自己的回答。切换题目时自动保存。">${esc(state.notes['q'+oral]||'')}</textarea><details class="solution"><summary>查看参考回答</summary><p>${a}</p></details><div class="between bottom">${link('lesson/'+l,'复习第 '+pad(l+1)+' 课','BookOpen')}${link('defense/'+((oral+1)%8),oral===7?'第一题':'下一题','ArrowRight','main')}</div></section></div>`
}


const range=(id,title,min,max,value,step=1)=>`<div class="range"><div class="between"><label for="${id}">${title}</label><output id="${id}Val"></output></div><input id="${id}" type="range" min="${min}" max="${max}" value="${value}" step="${step}"></div>`
function lab(tab){
let a=['lab','lab/trace','lab/cases'],idx=Math.max(0,a.indexOf('lab/'+tab))
return `<div class="wrap page"><h2>互动实验</h2><div class="tabs">${a.map((v,j)=>`<a href="#${v}" class="${j===idx?'on':''}">${['导纳调参','仿真轨迹','三种子对比'][j]}</a>`).join('')}</div><section class="panel">${[
`<div class="between"><h3>推一下，再松手</h3><button data-act="reset">${icon('RotateCcw',16)}重置参数</button></div><p class="muted">虚拟质量 1.5 kg，施加恒力 1 秒后撤力。拖动滑块，观察让位量和回位过程。</p><div class="experiment"><div>${range('K','刚度 K · N/m',120,1500,600,10)}${range('B','阻尼 B · N·s/m',10,180,30)}${range('F','外力 F · N',1,20,6)}<div id="numbers"></div></div><div id="plot"></div></div><p id="finding"></p><p class="muted">教学模型按 1 ms 步长积分，只演示单轴线性响应。完整项目另有力估计、参数保护和多体接触。</p>${link('lesson/3','回到导纳原理','BookOpen')}`,
`<h3>同一策略遇到不同物块</h3><p class="muted">MuJoCo 仿真记录 · 非对称 SAC + DR，种子 42 · 50 Hz。拖动时间轴逐帧比较两种方法。</p><div class="split"><select id="cond" aria-label="工况"><option value="8">重载高摩擦 · 2.2 kg</option><option value="0">轻载低摩擦 · 0.3 kg</option></select><select id="metric" aria-label="指标"><option value="1">推进刚度 Kᵤ</option><option value="2">推进阻尼 Bᵤ</option><option value="3">平面估计力</option><option value="4">物块目标距离</option></select></div><div id="plot"></div>${range('scrub','回放时刻',0,117,72)}<div class="legend" id="compare"></div><p class="muted">试着对照 1.44 s 时的推进刚度。重载推送时升到约 806 N/m，轻载时为 120 N/m。撤离后重载刚度也会回落。较短的回合结束后不再绘制它的值。</p>${link('lesson/11','复习自适应机制','BookOpen')}`,
`<div class="between"><h3>六类工况的运动平滑性</h3><select id="seed" aria-label="随机种子"><option value="mu">三种子平均</option><option>42</option><option>123</option><option>2026</option></select></div><p class="muted">相对调优固定组的 jerk RMS 降幅。正值表示更平滑，负值表示退步。切换种子查看波动。</p><div class="table"><table><thead><tr><th>工况</th><th>Fixed-Opt</th><th>SAC + DR</th><th>降幅</th><th>Jerk RMS reduction</th></tr></thead><tbody></tbody></table></div><h3 id="finding"></h3><p>三种子汇总的 48 个场景中，全样本均值降幅约 9.97%。固定组与在线组三个种子都成功的 39 个场景中，降幅约 2.82%。侧向扰动下两组都没达到任务目标。</p>${link('lesson/14','解读工况差异','BookOpen')}`
][idx]}</section></div>`
}
function graph(arr,brr,unit,t){
const all=arr.concat(brr),ys=all.map(z=>z[1]),lo=Math.min(0,...ys)*1.1,hi=Math.max(...ys)*1.09,end=arr.at(-1)[0],X=v=>65+680*v/end,Y=v=>302-252*(v-lo)/(hi-lo),path=(v,color)=>`<polyline points="${v.map(([x,y])=>X(x)+','+Y(y)).join(' ')}" stroke="${color}" stroke-width="3" fill="none" stroke-linejoin="round"/>`
$('#plot').innerHTML=`<svg viewBox="0 0 775 358" role="img" aria-label="${unit} 随时间的变化"><g font-family="Arial" font-size="15" fill="#65727d"><text x="14" y="24">${unit}</text>${[0,1,2,3,4].map(j=>`<path stroke="#dce1e4" d="M65 ${50+j*63}H745"/><text x="54" text-anchor="end" y="${55+j*63}">${(hi-(hi-lo)*j/4).toFixed(1)}</text><text x="${X(end*j/4)}" y="326" text-anchor="middle">${(end*j/4).toFixed(2)}</text>`).join('')}<text x="405" y="351" text-anchor="middle">Time (s)</text><path d="M65 ${Y(0)}H745" stroke="#919aa1"/><path d="M${X(t)} 40V302" stroke="#566474" stroke-dasharray="5 4"/><text x="${Math.min(X(t)+8,610)}" y="30">${brr.length?t.toFixed(2)+' s':'Force removed'}</text>${path(brr,'#394f65')}${path(arr,'#f3541d')}${[arr,brr].map((list,j)=>{let v=list.find(x=>Math.abs(x[0]-t)<.0001);return v?`<circle cx="${X(t)}" cy="${Y(v[1])}" r="5" stroke="white" fill="${j?'#394f65':'#f3541d'}"/>`:''}).join('')}</g></svg>`
}
function calc(){
if($('#K')){
let [K,B,F]=['K','B','F'].map(id=>+($('#'+id+'Val').value=$('#'+id).value)),x=0,v=0,series=[],z=B/(2*Math.sqrt(1.5*K))
for(let i=0;i<=2000;i++){
if(i%4===0)series.push([i/1000,x*1000])
v+=.001*((i<1000?F:0)-B*v-K*x)/1.5;x+=v*.001
}
graph(series,[],'Displacement (mm)',1)
$('#numbers').innerHTML=`理论稳态 <b>${(F/K*1000).toFixed(1)} mm</b><br>最大让位 <b>${Math.max(...series.map(v=>v[1])).toFixed(1)} mm</b><br>阻尼比 ζ <b>${z.toFixed(3)}</b>`
$('#finding').textContent=(z<.99999?'欠阻尼，观察曲线是否越过理论稳态，撤力后是否穿过零点。':z>1.00001?'过阻尼，继续增大阻尼可能使回位更慢。':'临界阻尼，理想系统在不振荡的条件下快速回位。')+'撤力前的位移约为 '+series[250][1].toFixed(1)+' mm。'
}else if($('#cond')){
let c=$('#cond').value,m=+$('#metric').value,s=TRACES[c+'sac'],f=TRACES[c+'fixed'],unit=['','N/m','N·s/m','N','mm'][m]
$('#scrub').max=s.length-1
let j=+$('#scrub').value,t=s[j][0]
$('#scrubVal').textContent=t.toFixed(2)+' s'
graph(...[s,f].map(v=>v.map(r=>[r[0],r[m]])),unit,t)
$('#compare').innerHTML=[s,f].map((v,i)=>`<span>${i?'Fixed-Opt':'SAC + DR'}　<b>${v[j]?v[j][m].toFixed(2)+' '+unit+' · '+({approach:'接近',push:'推送',exit:'撤离',hold:'保持'})[v[j][5]]:'回合已结束'}</b></span>`).join('')
}else if($('#seed')){
let key=$('#seed').value,n=0
$('tbody').innerHTML=CASES.map((r,i)=>{
let a=+r[0],b=+r[key],d=100*(1-b/a),w=Math.abs(d)*1.35
if(d>0)n++
return `<tr><td>${['侧向扰动','重载高摩擦','轻载低摩擦','反向扰动','高速接触','摩擦突变'][i]}</td><td>${a.toFixed(2)}</td><td>${b.toFixed(2)}</td><td>${d>0?'+':''}${d.toFixed(2)}%</td><td><div class="bar"><i style="left:${d>0?50:50-w}%;width:${w}%;background:${d>0?'#f45723':'#536a7f'}"></i></div></td></tr>`
}).join('')
$('#finding').textContent=(key==='mu'?'三种子平均':'种子 '+key)+' · '+n+' / 6 类工况更平滑'
}
}


function popup(title,html,type=''){
modal.className=type
modal.innerHTML=`<div class="between"><h3>${title}</h3><button data-act="close" aria-label="关闭">${icon('X',23)}</button></div>${html}`
modal.showModal()
}
function search(q){
let match=lessons.map((l,i)=>l.slice(0,13).concat(hints[i]).join(' ').toLowerCase().includes(q.trim().toLowerCase())?row(i):'').join('')
$('#matches').innerHTML=match||'<p>没有匹配的课程。试试“阻尼”或“SAC”。</p>'
}
function route(){
if(modal.open)modal.close()
let [p,a,b,c]=location.hash.slice(1).split('/')
let idx=Math.max(0,pages.indexOf(p))
header(idx)
app.innerHTML=idx===1?lab(a):idx===2?code(a,b,c):idx===3?defense(+a):p==='lesson'&&lessons[+a]?read(+a):home()
document.title='Z1 Lab · '+($('article h1')?.textContent||nav[idx])
$('aside a[href="#lesson/'+current+'"]')?.classList.add('active')
if(idx===2&&innerWidth<=760)$('.filelist').scrollLeft=$('.filelist a.active').offsetLeft-45
if(idx===1)calc()
if(idx===2)jump()
window.scrollTo(0,0)
}
document.addEventListener('click',async e=>{
if(e.target.closest('dialog a'))modal.close()
let btn=e.target.closest('[data-act]')
if(!btn)return
switch(btn.dataset.act){
case 'search':popup('搜索课程','<input type="search" id="q" aria-label="关键词" placeholder="输入概念、文件名或实验指标"><div id="matches"></div>');search('');$('#q').focus();break
case 'book':popup('我的收藏',state.marks.map(row).join('')||'<p>还没有收藏。打开任意一课，点击右上角的“收藏”即可保存。</p>'+link('lesson/'+state.last,'进入课程'));break
case 'video':popup('Z1 推物仿真 · 固定参数与在线调节','<video controls autoplay playsinline src="demo.mp4"></video><p>左侧为固定参数组，右侧为在线策略。按四分之一速度播放，观察下方的刚度、阻尼和估计力曲线。</p>','big');break
case 'close':modal.close();break
case 'mark':state.marks=state.marks.includes(current)?state.marks.filter(i=>i!==current):[current,...state.marks];save();btn.innerHTML=bookIcon();header(0);break
case 'pic':popup(btn.querySelector('img').alt,`<img src="${btn.querySelector('img').getAttribute('src')}" alt="放大查看">`,'big');break
case 'about':popup('课程资料与许可',`<p>课程取材于刘峰的宇树 Z1 强化学习自适应柔顺控制毕业设计 V4。仿真曲线来自项目记录，图表使用三种子评估数据。网页内的示例和代码仅用于学习，不连接硬件。</p><p>学习进度、收藏和笔记仅保存在当前浏览器。网页和离线副本各自保存。课程中的实验结果来自仿真，尚未经过真机验证。</p><p><a href="https://github.com/Ap1us0/Z1-Adaptive-Compliance" target="_blank" rel="noopener noreferrer">项目仓库 ↗</a>　<a href="unitree-license.txt" target="_blank">Unitree 许可</a>　<a href="lucide-license.txt" target="_blank">Lucide 许可</a></p>`);break
case 'quiz':answer(btn);break
case 'jump':jump();break
case 'shuffle':location.hash='defense/'+((oral+1+Math.floor(Math.random()*7))%8);break
case 'reset':route();break
case 'copy':try{await navigator.clipboard.writeText(setup);toast('已复制复现命令')}catch{let range=document.createRange();range.selectNodeContents($('#commands'));window.getSelection().removeAllRanges();window.getSelection().addRange(range);toast('命令已选中，按 Ctrl+C 复制')}break
}
})
document.addEventListener('input',e=>{
if(e.target.id==='q')search(e.target.value)
if(e.target.matches('select,input[type=range]'))calc()
if(e.target.matches('textarea')){state.notes[$('.narrow')?'q'+oral:current]=e.target.value;save()}
})
document.addEventListener('keydown',e=>{
if(e.key==='/'&&!modal.open&&!e.target.matches('textarea,input,select')){e.preventDefault();$('.search').click()}
if(e.target.id==='q'&&e.key==='Enter')$('#matches a')?.click()
})
modal.addEventListener('close',()=>{if(!modal.open)modal.innerHTML=''})
window.addEventListener('hashchange',route)
route()

