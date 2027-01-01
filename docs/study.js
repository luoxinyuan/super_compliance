import * as T from './lib/three.module.min.js'
import {goals,tasks,startPose,duration,hold} from './study-tasks.js'
import {journal} from './study-log.js'
import {headset} from './study-xr.js'
const $=id=>document.getElementById(id)
const ratings=[
  ['predictability','Did movement match your expectations?'],
  ['intuitiveness','Was it easy to know how to guide the robot?'],
  ['effort','How much effort did you need?'],
  ['coordination','Did the movement look coordinated?']
]
function shuffle(items){
  for(let i=items.length-1;i>0;i--){
    const j=Math.floor(Math.random()*(i+1))
    ;[items[i],items[j]]=[items[j],items[i]]
  }
  return items
}
const round=x=>Math.round(x*1e5)/1e5
const xyz=v=>v.toArray().map(round)
export function createStudy(sim){
  const {c,d,cam,scene,controls,renderer,grabs,pause,reset,select,release,appliedPoint}=sim
  const target=goals(sim),log=journal()
  target.setup(null)
  document.title='Human Study · G1'
  const lab=document.createElement('div')
  lab.id='lab'
  document.body.append(lab)
  lab.innerHTML=`
    <div class="top"><a href="./" id="back">← Demo</a><b>Human Study</b><div class="grow"></div><span id="count" class="tag"></span><button id="enterVR" hidden>Enter VR</button></div>
    <section class="paper" id="setup">
      <div class="tag">G1 &nbsp; / &nbsp; Interactive trials</div><h1>Guide the robot</h1>
      <p>Move the robot by pulling on its body. Choose where to apply force. The robot cannot see the targets.</p>
      <label>Task<select id="task">
      <option value="all">All five · Ground roll included</option>
      ${Object.entries(tasks).map(([key,[title]])=>`<option value="${key}">${title}</option>`).join('')}</select></label>
      <label>Policy<select id="condition">
        <option value="ground60">Teacher · 60k</option>
        <option value="groundStudent60">Student · 60k + FT 6k</option>
        <option value="proprioA60">Proprioception only · A</option>
        <option value="groundTeacher320">Teacher · 320k</option>
        <option value="softmimic">SoftMimic · Static Stand</option>
        <option value="pair">Blind comparison · Teacher / Student</option>
        <option value="trio">Blind · Teacher / Student / Proprio</option>
        <option value="four">Blind · All four incl. SoftMimic</option>
      </select></label>
      <div id="schedule" class="sub"></div><hr>
      <div class="row"><button class="primary" id="begin" disabled>Use browser</button><button id="vr" disabled>Use VR</button></div>
      <p class="sub" id="support">Checking WebXR…</p>
      <div class="sub">Trial data and optional ratings stay on this device. Download them after the session. No names or headset poses are recorded.</div>
      <div id="archive" hidden><hr><div class="row"><button id="recover">Local data</button><button id="clearLog">Delete local data</button></div></div>
    </section>
    <section class="score" id="taskPanel" hidden>
      <div class="tag" id="stage"></div><h2 id="taskName"></h2><p id="objective"></p>
      <div class="stat" id="clock"></div><progress id="hold" max="1" value="0"></progress>
      <div id="metric" class="sub"></div>
    </section>
    <div class="hint2" id="help" hidden>Drag to pull · Scroll while pulling for depth · Shift + release to pin · Drag background to orbit · Two fingers can pull independently</div>
    <div class="bar" id="actions" hidden>
      <button id="go" class="primary">Start trial</button><button id="unpin">Release all</button>
      <button id="recenter">Center view</button><button id="endTrial">End trial</button><button id="leave">Exit</button>
    </div>
    <section class="paper" id="survey" hidden><div class="tag" id="result"></div>
      <h2>How did it feel?</h2><p class="sub">Optional · 1 = not at all, 7 = very much</p>
      ${ratings.map(([key,label])=>`<label>${label}</label><div class="numbers" data-rating="${key}">${Array.from({length:7},(_,i)=>`<button aria-pressed="false">${i+1}</button>`).join('')}</div>`).join('')}
      <div class="row"><button id="next" class="primary">Next</button><button id="finish">End session</button></div>
    </section>
    <section class="paper" id="results" hidden><div class="tag">Session complete</div><h1 id="total"></h1>
      <p>Download the summary or the full session with force and motion traces.</p>
      <div class="row"><button id="csv" class="primary">Summary CSV</button><button id="json">Full JSON</button></div>
      <hr><button id="again">New session</button>
    </section><span id="storeMsg"></span>`
  let state='setup',plan=[],index=0,id,trial,metric,held=0,clock=0,successes=0,attempts=0
  let start=0,elapsed=0,supported=false,loaded=false,device='browser',inFlight=false
  const getTasks=()=>$('task').value==='all'?['reach','navigate','pose','crouch','roll']:[$('task').value]
  function policies(task){
    const mode=$('condition').value
    const options=['ground60','groundStudent60','proprioA60','softmimic']
    const list={pair:2,trio:3,four:4}[mode]
    return (list?options.slice(0,list):[mode]).filter(name=>name!=='softmimic'||['reach','pose'].includes(task))
  }
  function schedule(){
    const n=getTasks().reduce((total,t)=>total+policies(t).length,0)
    const soft=['softmimic','four'].includes($('condition').value)
    $('schedule').textContent=n+' trial'+(n===1?'':'s')+' · 45 s each · Hold the goal for 0.5 s.'+(soft?' Static Stand only runs reaching and posing.':'')
    $('begin').disabled=!loaded||!n||inFlight
    $('vr').disabled=$('begin').disabled||!supported
  }
  $('task').onchange=$('condition').onchange=schedule
  async function archive(){
    const n=(await log.keys()).length
    $('archive').hidden=!n
    $('recover').textContent='All local trials ('+n+') ↓'
  }
  archive()
  $('recover').onclick=()=>log.download('json')
  $('clearLog').onclick=async()=>{
    if(confirm('Delete all saved trials in this browser?')){await log.clear();archive()}
  }
  function save(){
    log.save(trial).catch(()=>{$('storeMsg').textContent='Local storage unavailable. Download this session before closing.'})
  }
  function show(stage){
    state=stage
    layout()
    const play=['ready','active','paused'].includes(stage)
    for(const key of ['setup','survey','results'])$(key).hidden=stage!==key
    for(const key of ['taskPanel','actions','help'])$(key).hidden=!play
    $('count').textContent=play||stage==='survey'?'Trial '+(index+1)+' / '+plan.length:''
    $('go').hidden=stage==='active'
    $('go').textContent=stage==='paused'?'Resume':'Start trial'
    $('unpin').hidden=stage!=='active'
    $('leave').hidden=stage!=='ready'
    $('endTrial').hidden=stage==='ready'
    $('stage').textContent=stage==='active'?'Hold the goal for 0.5 s':stage==='paused'?'Paused':'Ready when you are'
    $('enterVR').hidden=!supported||!['ready','paused','survey'].includes(stage)||device!=='vr'
  }
  function layout(){
    const w=innerWidth,h=innerHeight
    const side=w>700
    const active=['active','ready','paused'].includes(state)
    const x=side?(active?Math.min(w*.13,150):Math.min(w*.17,220)):0
    const y=active?(side?-30:42):0
    cam.setViewOffset(w,h,-x,-y,w,h)
  }
  window.addEventListener('resize',layout)
  layout()
  function center(){
    sim.home()
    const floor=startPose(trial.task)==='supine'
    const dx=['navigate','crouch'].includes(trial.task) ? .44 : 0
    controls.target.set(d.qpos[0]+dx,d.qpos[1],floor ? .27 : .73)
    cam.position.copy(controls.target).add(floor?new T.Vector3(.5,-2.4,1.9):
      trial.task==='pose'?new T.Vector3(3.8,0,.5):new T.Vector3(1.75,-3.35,1.06))
    const k=Math.max(1,innerWidth<=700?1.35:1,innerHeight<740?1.19:1)
    cam.position.sub(controls.target).multiplyScalar(k).add(controls.target)
    controls.update()
  }
  async function prepare(){
    show('loading')
    const {task,policy}=plan[index]
    target.setup(null)
    if($('model').value!==policy){
      $('model').value=policy
      await select()
    }
    $('pose').value=startPose(task)
    reset()
    clock=held=elapsed=0
    trial={session:id,index:index+1,task,policy,device,order:plan,initialPose:startPose(task),condition:$('condition').value,
      outcome:'pending',impulseNs:0,peakN:0,dualSeconds:0,states:[],contacts:[],pauses:0}
    target.setup(task)
    metric=target.measure()
    record(0)
    center()
    $('taskName').textContent=tasks[task][0]
    $('objective').textContent=tasks[task][1]
    show('ready')
    draw()
  }
  function run(fn){Promise.resolve().then(fn).catch(e=>{xr.exit();sim.fail(e)})}
  async function begin(vr){
    inFlight=true;schedule()
    if(vr&&!await xr.enter()){inFlight=false;schedule();return}
    device=vr?'vr':'browser'
    id=crypto.randomUUID()
    index=successes=attempts=0
    plan=shuffle(getTasks()).flatMap(task=>shuffle(policies(task)).map(policy=>({task,policy})))
    await prepare()
    inFlight=false
  }
  function go(){
    if(!['ready','paused'].includes(state)||device==='vr'&&!renderer.xr.isPresenting)return
    start=performance.now()
    show('active');pause(false)
  }
  function interrupt(){
    if(state!=='active')return
    elapsed+=performance.now()-start
    trial.pauses++
    pause(true);show('paused')
  }
  function stop(outcome){
    if(!['active','paused'].includes(state))return
    if(state==='active')elapsed+=performance.now()-start
    pause(true)
    attempts++
    if(outcome==='success')successes++
    Object.assign(trial,{outcome,simSeconds:clock,wallSeconds:round(elapsed/1000),
      impulseNs:round(trial.impulseNs),dualSeconds:round(trial.dualSeconds),peakN:round(trial.peakN)})
    save()
    $('result').textContent=outcome+' · '+clock.toFixed(1)+' s'
    $('next').textContent=index===plan.length-1?'Finish':'Next trial'
    $('finish').hidden=index===plan.length-1
    for(const b of document.querySelectorAll('.numbers button'))b.setAttribute('aria-pressed','false')
    show('survey')
  }
  function rate(key,n){
    if(state!=='survey')return
    trial[key]=trial[key]===n?null:n
    for(const b of document.querySelectorAll('[data-rating="'+key+'"] button'))b.setAttribute('aria-pressed',+b.textContent===trial[key])
    save()
  }
  function finish(){
    if(!['ready','survey'].includes(state))return
    pause(true)
    target.setup(null)
    $('total').textContent=successes+' / '+attempts+' goals reached'
    show('results')
    xr.exit()
  }
  function next(){
    if(state!=='survey')return
    if(index+1===plan.length)finish()
    else{index++;run(prepare)}
  }
  const xr=headset(sim,()=>({state,trial,metric,held,clock,index,total:plan.length,ratings}),
    {go,next,rate,finish,stop:()=>stop('ended'),interrupt})
  const support=navigator.xr?.isSessionSupported('immersive-vr')
  Promise.resolve(support).catch(()=>false).then(ok=>{
    supported=!!ok
    $('support').textContent=ok?'VR · Aim and hold either trigger to pull. Use the thumbstick for depth.':'VR requires a WebXR headset browser with tracked controllers and floor tracking.'
    schedule()
  })
  $('begin').onclick=()=>run(()=>begin(false))
  $('vr').onclick=()=>run(()=>begin(true))
  $('enterVR').onclick=()=>xr.enter()
  $('go').onclick=go
  $('recenter').onclick=center
  $('unpin').onclick=()=>release()
  $('endTrial').onclick=()=>stop('ended')
  $('leave').onclick=$('finish').onclick=finish
  $('next').onclick=next
  $('again').onclick=()=>{show('setup');archive();schedule();sim.home()}
  for(const f of ['csv','json'])$(f).onclick=()=>log.download(f,id)
  for(const b of document.querySelectorAll('.numbers button'))b.onclick=()=>rate(b.parentElement.dataset.rating,+b.textContent)
  window.addEventListener('keydown',e=>{
    if(e.code==='Escape'&&state==='active')release()
  })
  window.addEventListener('blur',()=>{if(device==='browser')interrupt()})
  document.addEventListener('visibilitychange',()=>{if(document.hidden&&!renderer.xr.isPresenting)interrupt()})
  window.addEventListener('pagehide',()=>{if(['active','paused'].includes(state))stop('interrupted')})
  function sampleForces(tick,grips){
    if(state!=='active')return
    if(grips.size>1)trial.dualSeconds+=.005
    for(const [key,g] of grips){
      const n=g.force.length()
      trial.impulseNs+=n*.005
      trial.peakN=Math.max(trial.peakN,n)
      trial.contacts.push([tick,key==='pin'?'pinned':g.input+'-'+key,c.names[g.id],g.site,
        xyz(g.local),xyz(g.last),xyz(g.target),xyz(g.force)])
    }
  }
  function record(tick){
    trial.states.push([tick,Array.from(d.qpos,round),metric.values])
  }
  function sampleState(tick){
    if(state!=='active')return
    clock=round(tick*.005)
    metric=target.measure()
    record(tick)
    held=metric.ok?held+1:0
    if(held>=hold*50)stop('success')
    else if(clock>=duration)stop('timeout')
  }
  const hands=[0,1].map(()=>{
    const a=new T.ArrowHelper(new T.Vector3(0,0,1),new T.Vector3(),1,0xf46c20)
    const pin=new T.Mesh(new T.SphereGeometry(.019),new T.MeshBasicMaterial({color:0xff7722}))
    scene.add(a,pin)
    return {a,pin}
  })
  function draw(){
    const gs=[...grabs.values()]
    hands.forEach(({a,pin},i)=>{
      const g=gs[i]
      a.visible=!!g&&g.force.length()>.25
      pin.visible=!!g
      if(!g)return
      pin.position.copy(g.target)
      a.position.copy(appliedPoint(g))
      if(a.visible){
        a.setDirection(g.force.clone().normalize())
        a.setLength(.015*g.force.length(),.045,.026)
      }
    })
    if(!['active','ready','paused'].includes(state))return
    $('clock').textContent=(duration-clock).toFixed(1)+' s left  ·  '+(gs.map(g=>g.force.length().toFixed(1)+' N').join(' + ')||'0 N')
    $('metric').textContent=metric.text
    $('hold').value=held/(50*hold)
  }
  return {ready(){loaded=true;schedule()},sampleForces,sampleState,draw,
    camera:()=>renderer.xr.isPresenting?xr.camera:cam,
    input:xr.input,canGrab:()=>state==='active'&&device==='browser'}
}
