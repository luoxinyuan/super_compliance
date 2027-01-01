import load from './lib/mujoco.js'
import * as ort from './lib/ort.wasm.min.mjs'
import * as T from './lib/three.module.min.js'
import {OrbitControls} from './lib/OrbitControls.js'
const studying=document.documentElement.classList.contains('study')
let study
const $=id=>document.getElementById(id)
ort.env.wasm.numThreads=1
ort.env.wasm.wasmPaths=new URL('./lib/',import.meta.url).href
async function fetchOK(path){
  const r=await fetch(path)
  if(!r.ok) throw Error(path+' HTTP '+r.status)
  return r
}
const [mj,c,bin]=await Promise.all([load(),fetchOK('g1.json').then(r=>r.json()),fetchOK('g1.bin').then(r=>r.arrayBuffer())])
const poses=await (await fetchOK('ground-poses.json')).json()
const ankleIds=['left','right'].map(side=>c.names.indexOf(side+'_ankle_roll_link'))
const thighIds=['left','right'].map(side=>c.names.indexOf(side+'_hip_yaw_link'))
const torso=c.names.indexOf('torso_link')
const offsets=[...c.local,[0,0,0],[0,0,0],[-.03,0,-.10],[-.03,0,-.10],[.08,0,.19],[.07,0,.065]]
const siteLabels={3:'upper back',12:'left thigh',13:'right thigh',14:'chest',15:'abdomen'}
let groundPolicy=false,sites=c.sites,forceDim=30
const m=mj.MjModel.from_xml_string(c.xml), d=new mj.MjData(m)
const V=T.Vector3, vec=(arr,i)=>new V().fromArray(arr,i*3)
const canvas=$('view'), renderer=new T.WebGLRenderer({canvas,antialias:true})
renderer.setPixelRatio(Math.min(2,devicePixelRatio))
renderer.shadowMap.enabled=true
renderer.shadowMap.type=T.PCFSoftShadowMap
const scene=new T.Scene(),cam=new T.PerspectiveCamera(34,1,.02,100)
scene.background=new T.Color(0xeaf0f1)
scene.fog=new T.Fog(0xeaf0f1,4,13)
cam.up.set(0,0,1)
const controls=new OrbitControls(cam,canvas)
controls.mouseButtons.RIGHT=T.MOUSE.ROTATE
controls.maxPolarAngle=1.54
controls.minDistance=.6
controls.maxDistance=9
function home(){
  const low=groundPolicy&&d.qpos[2]<.4
  controls.target.set(d.qpos[0],d.qpos[1],low ? .21 : .73)
  cam.position.copy(controls.target).add(low?new V(.65,-2.9,1.95):new V(3.08,-1.97,.73))
  controls.update()
}
$('home').onclick=home
function resize(){
  if(renderer.xr.isPresenting)return
  cam.aspect=innerWidth/innerHeight
  cam.fov=cam.aspect<.85?44:34
  cam.updateProjectionMatrix()
  renderer.setSize(innerWidth,innerHeight,false)
}
window.addEventListener('resize',resize)
resize()
const sun=new T.DirectionalLight(0xfff5e8,2.6)
sun.castShadow=true
Object.assign(sun.shadow.camera,{left:-2,right:2,top:2,bottom:-2,near:.1,far:14})
sun.shadow.mapSize.set(1024,1024)
sun.shadow.bias=-.0003
scene.add(sun,sun.target,new T.HemisphereLight(0xffffff,0xc3d7e4,1.75))
const ground=new T.Mesh(new T.PlaneGeometry(100,100),new T.MeshStandardMaterial({color:0xc3d4d6}))
ground.receiveShadow=true
const grid=new T.GridHelper(40,100,0x668489,0x668489)
grid.rotation.x=Math.PI/2
grid.position.z=.001
grid.material.transparent=true
grid.material.opacity=.42
grid.renderOrder=2
scene.add(ground,grid)
const parts=c.names.map(()=>new T.Group()),meshes=[]
scene.add(...parts)
let off=0
for(const [body,dark,n,f] of c.meshes){
  const geo=new T.BufferGeometry()
  geo.setAttribute('position',new T.BufferAttribute(new Float32Array(bin,off,n*3),3))
  off+=n*12
  geo.setIndex(new T.BufferAttribute(new Uint32Array(bin,off,f*3),1))
  off+=f*12
  geo.computeVertexNormals()
  const mesh=new T.Mesh(geo,new T.MeshStandardMaterial({color:dark?0x242e38:0xe6ebee,metalness:.28,roughness:.49,side:T.DoubleSide}))
  mesh.castShadow=true
  mesh.userData.id=body
  parts[body].add(mesh)
  meshes.push(mesh)
}
const marker=new T.Mesh(new T.SphereGeometry(.019),new T.MeshBasicMaterial({color:0x11c7a7}))
const arrows=[0xeb6825,0x2177d5].map(color=>new T.ArrowHelper(new V(0,0,1),new V(),1,color))
scene.add(marker,...arrows)
let teacher=false,soft=false,variable=false,proprioOnly=false
// StaticStand model_48000, observation terms ordered as in params/env.yaml.
const isaac=[0,6,12,1,7,13,2,8,14,3,9,15,22,4,10,16,23,5,11,17,24,18,25,19,26,20,27,21,28]
const leg=[-.2,0,0,.42,-.23,0]
const stand=[...leg,...leg,0,0,0,.35,.16,0,.87,0,0,0,.35,-.16,0,.87,0,0,0]
const kpLeg=[200,150,150,200,20,20],kpArm=[40,40,40,40,5,5,5]
const kp=[...kpLeg,...kpLeg,200,200,200,...kpArm,...kpArm]
const originalGain=m.actuator_gainprm.slice(),originalBias=m.actuator_biasprm.slice()
function setGains(){
  m.actuator_gainprm.set(originalGain)
  m.actuator_biasprm.set(originalBias)
  if(soft)c.order.forEach((i,j)=>{
    m.actuator_gainprm[10*j]=kp[i]
    m.actuator_biasprm[10*j+1]=-kp[i]
    m.actuator_biasprm[10*j+2]=kp[i]===5?-1:kp[i]===20?-2:-5
  })
}
let paused=true,follow=true,session,tick,history,action,memory,loading=true
const lastRoot=new V()
// Every spring has its own anchor, link-local attachment and velocity history.
const grabs=new Map()
function attach(key,hit){
  const id=hit.object.userData.id
  const g={id,site:teacherSite(id,hit.point),local:parts[id].worldToLocal(hit.point.clone()),
    target:hit.point.clone(),force:new V(),last:null}
  grabs.set(key,g)
  controls.enabled=false
  return g
}
function release(key){
  if(key===undefined)grabs.clear()
  else grabs.delete(key)
  controls.enabled=grabs.size===0
  if(!grabs.size)d.xfrc_applied.fill(0)
}
function pause(p){
  paused=p
  $('toggle').textContent=p?'▶ Start':'Ⅱ Pause'
  if(p)release()
}
function reset(){
  pause(true)
  mj.mj_resetDataKeyframe(m,d,0)
  const pose=groundPolicy&&poses[$('pose').value]
  if(pose)d.qpos.set(pose)
  if(soft){d.qpos[2]=.79;d.qpos.set(stand,7)}
  d.ctrl.set(c.order.map(i=>d.qpos[7+i]))
  mj.mj_forward(m,d)
  tick=0
  history=new Float32Array(930)
  action=new Float32Array(29)
  memory=new Float32Array(17*forceDim)
  lastRoot.set(d.qpos[0],d.qpos[1],0)
  home()
}
async function select(){
  loading=true
  pause(true)
  const buttons=[$('model'),$('pose'),$('toggle'),$('reset')]
  buttons.forEach(b=>b.disabled=true)
  $('notice').hidden=false
  $('notice').textContent=studying?'Preparing simulation…':'Loading '+$('model').selectedOptions[0].text+'…'
  const name=$('model').value
  const bytes=await (await fetchOK(name+'.onnx')).arrayBuffer()
  const next=await ort.InferenceSession.create(bytes,{executionProviders:['wasm']})
  if(session)await session.release()
  session=next
  soft=name==='softmimic'
  proprioOnly=name==='proprioA60'
  setGains()
  $('stiffness').hidden=!soft
  variable=name==='scaleTeacher60'||name==='scaleStudent60'
  $('scalePanel').hidden=!variable
  const groundStudent=name==='groundStudent60'||name==='scaleStudent60'||name.startsWith('responseStudent')
  groundPolicy=proprioOnly||variable||groundStudent||name==='ground12'||name==='ground30'||name==='ground60'||name==='groundTeacher320'
  teacher=(groundPolicy&&!groundStudent&&!proprioOnly)||name==='teacher320'
  sites=groundPolicy?[...c.sites,...ankleIds]:c.sites
  if(proprioOnly||variable||groundStudent||name==='ground60'||name==='groundTeacher320')sites.push(...thighIds,torso,torso)
  forceDim=3*sites.length
  $('pose').hidden=!groundPolicy
  if(!groundPolicy)$('pose').value='stand'
  $('role').textContent=proprioOnly?'PROPRIO MLP':soft?'SOFTMIMIC':teacher?'TEACHER':'STUDENT'
  $('forceLabel').hidden=teacher||soft||proprioOnly
  $('estimate').classList.toggle('site',teacher||soft||proprioOnly)
  reset()
  $('notice').hidden=true
  buttons.forEach(b=>b.disabled=false)
  loading=false
}
function fail(e){
  pause(true)
  $('notice').hidden=false
  $('notice').textContent='Simulation error · '+e.message+' · Refresh to retry'
  console.error(e)
}
$('model').onchange=()=>select().catch(fail)
$('toggle').onclick=()=>pause(!paused)
$('reset').onclick=reset
$('pose').onchange=()=>{reset();$('pose').blur()}
$('follow').onclick=()=>{$('follow').textContent='Follow · '+((follow=!follow)?'On':'Off')}
window.addEventListener('keydown',e=>{
  if(studying||loading||e.repeat||e.target.matches('select,input'))return
  if(e.code==='Space'){e.preventDefault();pause(!paused)}
  if(e.code==='KeyR')reset()
  if(e.code==='Escape')pause(true)
  if(e.code==='KeyF')$('follow').click()
})
$('model').addEventListener('change',()=> $('model').blur())
window.addEventListener('blur',()=>{if(!studying)pause(true)})
const ray=new T.Raycaster()
function point(e){ray.setFromCamera(new T.Vector2(2*e.clientX/innerWidth-1,1-2*e.clientY/innerHeight),cam)}
canvas.addEventListener('pointerdown',e=>{
  if(loading||renderer.xr.isPresenting||grabs.size>=(studying?2:1)||e.button!==0||studying&&!study?.canGrab())return
  point(e)
  const hit=ray.intersectObjects(meshes,false)[0]
  if(!hit)return
  e.stopImmediatePropagation()
  const g=attach(e.pointerId,hit)
  g.input=e.pointerType
  g.plane=new T.Plane().setFromNormalAndCoplanarPoint(cam.getWorldDirection(new V()),hit.point)
  canvas.setPointerCapture(e.pointerId)
  if(!studying)pause(false)
},true)
canvas.addEventListener('pointermove',e=>{
  const g=grabs.get(e.pointerId)
  if(g){point(e);ray.ray.intersectPlane(g.plane,g.target)}
})
for(const type of ['pointerup','pointercancel','lostpointercapture'])canvas.addEventListener(type,e=>{
  const g=grabs.get(e.pointerId)
  if(!g)return
  if(studying&&type==='pointerup'&&e.shiftKey&&!grabs.has('pin'))grabs.set('pin',g)
  release(e.pointerId)
})
// Depth adjustment lets a desktop user reach off the view plane.
canvas.addEventListener('wheel',e=>{
  if(!studying||!grabs.size)return
  const g=[...grabs].find(([key])=>typeof key==='number')?.[1]
  if(!g)return
  e.preventDefault();e.stopImmediatePropagation()
  g.target.addScaledVector(g.plane.normal,-Math.sign(e.deltaY)*.025)
  g.plane.setFromNormalAndCoplanarPoint(g.plane.normal,g.target)
},{capture:true,passive:false})
function teacherSite(id,p){
  // The torso surface can be closer to an elbow than to the upper-back site.
  const link=c.names[id].replace(/_wrist_(roll|pitch)_/,'_wrist_yaw_')
                        .replace(/_shoulder_(pitch|yaw)_/,'_shoulder_roll_')
                        .replace(/_ankle_pitch_/,'_ankle_roll_')
  if(sites.length===16){
    if(id===torso||link.startsWith('waist_'))return nearestSite(p,[3,14,15])
    if(link.includes('_hip_'))return link.startsWith('left_')?12:13
  }
  // The shin mesh belongs to the knee link all the way down to the ankle.
  if(groundPolicy&&link.endsWith('_knee_link')){
    const knee=sites.indexOf(id),ankle=knee+2
    return p.distanceToSquared(parts[sites[ankle]].position)<p.distanceToSquared(parts[id].position)?ankle:knee
  }
  const direct=sites.findIndex(body=>c.names[body]===link)
  return direct>=0?direct:nearestSite(p)
}
function nearestSite(p,allowed){
    let best=Infinity,index
    sites.forEach((id,i)=>{
      if(allowed&&!allowed.includes(i))return
      const b=parts[id],dist=new V(...offsets[i]).applyQuaternion(b.quaternion).add(b.position).distanceTo(p)
      if(dist<best){index=i;best=dist}
    })
    return index
}
function appliedPoint(drag){
  const {id,local}=drag
  const q=d.xquat,i=id*4
  return local.clone().applyQuaternion(new T.Quaternion(q[i+1],q[i+2],q[i+3],q[i])).add(vec(d.xpos,id))
}
function step(){
  d.xfrc_applied.fill(0)
  for(const drag of grabs.values()){
    const p=appliedPoint(drag),id=drag.id,force=drag.force
    force.subVectors(drag.target,p).multiplyScalar(80)
    if(drag.last)force.addScaledVector(p.clone().sub(drag.last),-4/.005)
    force.clampLength(0,30)
    drag.last=p
    const torque=p.clone().sub(vec(d.xipos,id)).cross(force)
    // Two hands on one body must add both wrenches, including force couples.
    for(let k=0;k<3;k++){
      d.xfrc_applied[id*6+k]+=force.getComponent(k)
      d.xfrc_applied[id*6+3+k]+=torque.getComponent(k)
    }
  }
  study?.sampleForces(tick,grabs)
  mj.mj_step(m,d)
  mj.mj_forward(m,d)
  tick++
}
const tensor=(a,dims)=>new ort.Tensor('float32',a,dims)
async function softControl(){
  // Three frames per sensor, oldest first. Repeat the initial frame at reset.
  let k=0
  function push(values){
    const n=values.length
    if(tick)history.copyWithin(k,k+n,k+3*n)
    else{history.set(values,k);history.set(values,k+n)}
    history.set(values,k+2*n)
    k+=3*n
  }
  push([0,1,2].map(i=>.25*d.sensordata[i]))
  push([0,1,2].map(i=>-d.xmat[c.root*9+6+i]))
  push(isaac.map(i=>d.qpos[7+i]-stand[i]))
  push(isaac.map(i=>.05*d.qvel[6+i]))
  push(action)
  push([Math.log(Number($('stiffness').value))])
  push([0]) // log of the deployment rotational stiffness command (1).
  const output=await session.run({obs:tensor(history.slice(0,k),[1,k])})
  action=output.action.data
  d.ctrl.set(c.order.map(i=>stand[i]+.5*action[isaac.indexOf(i)]))
  for(let j=0;j<4;j++)step()
}
async function control(){
  if(soft)return softControl()
  history.copyWithin(0,93)
  let k=837
  for(let i=0;i<3;i++)history[k++]=-d.xmat[c.root*9+6+i]
  history.set(d.sensordata.subarray(0,3),k)
  for(let i=0;i<29;i++)history[k+3+i]=d.qpos[7+i]-c.neutral[i]
  history.set(d.qvel.subarray(6),k+32)
  history.set(action,k+61)
  if(!tick)for(let j=0;j<837;j+=93)history.set(history.subarray(837),j)
  const inputs={history:tensor(history,[10,93])}
  if(variable)inputs.scale=tensor(Float32Array.of($('scale').valueAsNumber),[1])
  if(teacher)inputs.forces=tensor(memory,[17,forceDim])
  else if(!proprioOnly){
    inputs.memory=tensor(memory,[17,forceDim])
    inputs.active=tensor(Float32Array.of(tick?1:0),[1])
  }
  const output=await session.run(inputs)
  action=output.action.data
  if(!teacher&&!proprioOnly)memory=output.updated.data
  d.ctrl.set(c.order.map(i=>c.neutral[i]+c.scale[i]*action[i]))
  for(let j=0;j<4;j++)step()
  if(teacher){
    // Match Guidance.finish: final substep force in the post-step pelvis frame.
    // Preserve history on release. Each unloaded interval contributes a zero.
    memory.copyWithin(forceDim,0,memory.length-forceDim)
    memory.fill(0,0,forceDim)
    for(const drag of grabs.values()){
      const k=c.root*4,q=d.xquat
      const inv=new T.Quaternion(q[k+1],q[k+2],q[k+3],q[k]).invert()
      const f=drag.force.clone().applyQuaternion(inv)
      for(let j=0;j<3;j++)memory[3*drag.site+j]+=f.getComponent(j)
    }
  }
}
function draw(){
  for(let i=0;i<parts.length;i++){
    parts[i].position.fromArray(d.xpos,3*i)
    const q=d.xquat,k=i*4
    parts[i].quaternion.set(q[k+1],q[k+2],q[k+3],q[k])
  }
  const root=new V(d.qpos[0],d.qpos[1],0)
  const drag=grabs.values().next().value,force=drag?.force
  if(follow&&!drag&&!studying){
    const delta=root.clone().sub(lastRoot)
    cam.position.add(delta)
    controls.target.add(delta)
  }
  lastRoot.copy(root)
  ground.position.copy(root)
  grid.position.set(Math.round(root.x),Math.round(root.y),.003)
  sun.position.copy(root).add(new V(3,-2,5))
  sun.target.position.copy(root)
  if(study){
    marker.visible=false
    arrows.forEach(a=>a.visible=false)
    study.draw()
    if(!renderer.xr.isPresenting)controls.update()
    renderer.render(scene,study.camera())
    return
  }
  marker.visible=!!drag
  arrows.forEach(a=>a.visible=false)
  $('estimate').textContent=soft||proprioOnly?'Proprioception only':teacher?'Ground-truth force':'—'
  if(drag){
    const p=appliedPoint(drag)
    marker.position.copy(p)
    const shown=[force]
    if(teacher){
      const site=siteLabels[drag.site]??c.names[sites[drag.site]].replace('_link','').replaceAll('_',' ')
      $('estimate').textContent='GT input · '+site
    }else if(!soft&&!proprioOnly){
      const est=vec(memory,nearestSite(p)).multiplyScalar(10).applyQuaternion(parts[c.root].quaternion)
      $('estimate').textContent=est.length().toFixed(1)+' N'
      shown.push(est)
    }
    shown.forEach((f,i)=>{
      const a=arrows[i]
      if(f.length()<.25)return
      a.visible=true
      a.position.copy(p)
      a.setDirection(f.clone().normalize())
      a.setLength(f.length()*.016,.05,.032)
    })
  }
  $('part').textContent=drag?c.names[drag.id].replace('_link','').replaceAll('_',' '):'No point selected'
  $('force').textContent=(force?.length()??0).toFixed(1)+' N'
  $('time').textContent=(tick*.005).toFixed(2)+' s · '+d.qpos[2].toFixed(2)+' m'
  $('status').textContent=loading?'Loading…':!groundPolicy&&d.qpos[2]<.3?'Fallen · Press R to reset':paused?'Paused':'Running'
  controls.update()
  renderer.render(scene,cam)
}
const query=new URLSearchParams(location.search)
const slider=$('scale')
slider.oninput=()=>{$('level').value=slider.valueAsNumber.toFixed(2)+'×'}
if(query.has('scale')&&Number.isFinite(Number(query.get('scale'))))slider.value=query.get('scale')
slider.oninput()
const policy=query.get('policy')
if(policy==='teacher60')$('model').value='teacher320'
else if([...$('model').options].some(o=>o.value===policy))$('model').value=policy
if(Object.hasOwn(poses,query.get('pose')))$('pose').value=query.get('pose')
if(studying){
  const {createStudy}=await import('./study.js?v=1')
  study=createStudy({c,d,scene,cam,controls,renderer,meshes,grabs,attach,release,appliedPoint,
    pause,reset,resize,home,select,fail,ankleIds,torso})
  $('model').value='ground60'
}
await select()
study?.ready()
let last=performance.now(),budget=0,busy=false,failed=false
async function advance(){
  busy=true
  try{
    while(!paused&&budget>=20){
      await control()
      budget-=20
      study?.sampleState(tick)
    }
  }catch(e){failed=true;fail(e)}
  finally{busy=false}
}
renderer.setAnimationLoop((now,xrFrame)=>{
  if(failed)return
  try{
    study?.input(xrFrame,now)
    budget=paused?0:Math.max(0,Math.min(100,budget+now-last))
    last=now
    if(!busy&&!paused&&budget>=20)advance()
    draw()
  }catch(e){failed=true;fail(e)}
})
