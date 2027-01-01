import * as T from './lib/three.module.min.js'
import {tasks,duration,hold} from './study-tasks.js'

// The reference space is floor-level Y-up, MuJoCo is Z-up.
export function headset(sim,read,actions){
  const {renderer,scene,meshes,attach,release,grabs}=sim
  const camera=new T.PerspectiveCamera(55,1,.025,60)
  const rig=new T.Group()
  rig.rotation.order='ZXY'
  rig.rotation.x=Math.PI/2
  rig.rotation.z=.32
  rig.position.set(.92,-1.85,0)
  rig.visible=false
  rig.add(camera)
  scene.add(rig)
  const surface=document.createElement('canvas')
  surface.width=1200;surface.height=400
  const ctx=surface.getContext('2d')
  const texture=new T.CanvasTexture(surface)
  texture.colorSpace=T.SRGBColorSpace
  const panel=new T.Mesh(new T.PlaneGeometry(1.26,.42),new T.MeshBasicMaterial({map:texture,
    depthTest:false,depthWrite:false,toneMapped:false,transparent:true}))
  panel.renderOrder=50
  rig.add(panel)
  let buttons=[],stamp='',session=null,oldShadows,previous=0,placed=false
  const pointers=new Map()
  function paint(s){
    const {state,trial,metric,held,clock,index,total,ratings}=s
    const signature=[state,index,Math.floor(clock*10),held,...ratings.map(([key])=>trial?.[key])].join(',')
    if(stamp===signature)return
    stamp=signature
    buttons=[]
    const text=(str,x,y,size,color='#113e42')=>{
      ctx.font='600 '+size+'px system-ui';ctx.fillStyle=color;ctx.fillText(str,x,y,1140)
    }
    function button(x,y,w,h,label,click,selected=true){
      buttons.push({x,y,w,h,click})
      ctx.fillStyle=selected?'#0a6b62':'#daebea';ctx.fillRect(x,y,w,h)
      ctx.textAlign='center'
      text(label,x+w/2,y+h/2+11,33,selected?'white':'#123b3b')
      ctx.textAlign='left'
    }
    ctx.fillStyle='#f7fcfc';ctx.fillRect(0,0,1200,400)
    if(state==='survey'){
      text('Optional ratings   ·   1  Not at all      to      7  Very much',22,38,29)
      ratings.forEach(([key,label],row)=>{
        const y=51+row*65
        ctx.font='600 24px system-ui';ctx.fillStyle='#143d42';ctx.fillText(label,22,y+38,603)
        for(let n=1;n<=7;n++)button(640+78*(n-1),y,70,57,n,()=>actions.rate(key,n),trial[key]===n)
      })
      button(20,320,355,66,'End session',actions.finish,false)
      button(398,320,778,66,index+1===total?'Finish':'Next trial',actions.next)
    }else if(['ready','paused','active'].includes(state)){
      const [title,instruction]=tasks[trial.task]
      text((index+1)+' / '+total+'     '+title,30,58,43)
      text(instruction,30,115,34)
      text(metric.text,30,177,32,'#09675e')
      ctx.fillStyle='#d3e1df';ctx.fillRect(30,198,1140,10)
      ctx.fillStyle='#129982';ctx.fillRect(30,198,1140*held/(hold*50),10)
      if(state==='active'){
        text((duration-clock).toFixed(1)+' s left     ·     Hold for 0.5 s',30,281,35)
        text('Trigger to pull    /    Stick to change depth',30,348,30)
        button(875,269,295,94,'End trial',actions.stop,false)
      }else{
        text('Aim either controller and hold the trigger to pull.',30,264,32)
        button(30,293,375,82,state==='ready'?'Exit':'End trial',state==='ready'?actions.finish:actions.stop,false)
        button(425,293,745,82,state==='ready'?'Start trial':'Resume',actions.go)
      }
    }else text('Preparing simulation…',45,202,40)
    texture.needsUpdate=true
  }
  function makePointer(key){
    const line=new T.Line(new T.BufferGeometry().setFromPoints([new T.Vector3(),new T.Vector3(0,0,-1)]),
      new T.LineBasicMaterial({color:0x1c998c,transparent:true,opacity:.8}))
    const dot=new T.Mesh(new T.SphereGeometry(.012),new T.MeshBasicMaterial({color:0xfa6323,depthTest:false,transparent:true}))
    dot.renderOrder=60
    scene.add(line,dot)
    return {key,line,dot,down:false,depth:1}
  }
  function remove(source){
    const p=pointers.get(source)
    if(!p)return
    release(p.key)
    for(const obj of [p.line,p.dot]){
      scene.remove(obj);obj.geometry.dispose();obj.material.dispose()
    }
    pointers.delete(source)
  }
  function clear(){
    for(const src of pointers.keys())remove(src)
    actions.interrupt()
  }
  const ray=new T.Raycaster(),mat=new T.Matrix4()
  function input(frame,now){
    if(!frame||!session)return
    const ref=renderer.xr.getReferenceSpace()
    if(!ref||session.visibilityState==='hidden'||session.visibilityState==='visible-blurred'){
      clear();return
    }
    const pose=frame.getViewerPose(ref)
    if(!pose){clear();return}
    const s=read()
    // Keep the panel fixed in space while pointing. Raise it above the robot.
    if(!placed){
      const pos=pose.transform.position
      panel.position.set(pos.x,Math.max(1.62,pos.y+.24),pos.z-1.55)
      panel.rotation.x=.15
      placed=true
    }
    paint(s)
    rig.updateMatrixWorld(true)
    const dt=Math.max(0,Math.min(.05,(now-previous)/1000))
    previous=now
    const seen=new Set()
    for(const source of session.inputSources){
      if(source.targetRayMode!=='tracked-pointer'||!source.gamepad?.buttons.length)continue
      if(!['left','right'].includes(source.handedness))continue
      const tr=frame.getPose(source.targetRaySpace,ref)
      if(!tr)continue
      seen.add(source)
      if(!pointers.has(source))pointers.set(source,makePointer(source.handedness||'none'))
      const p=pointers.get(source)
      mat.fromArray(tr.transform.matrix).premultiply(rig.matrixWorld)
      ray.ray.origin.setFromMatrixPosition(mat)
      ray.ray.direction.set(0,0,-1).transformDirection(mat)
      const pressed=source.gamepad.buttons[0].pressed
      if(!pressed)release(p.key)
      const ui=grabs.has(p.key)?null:ray.intersectObject(panel,false)[0]
      const hit=!ui&&!grabs.has(p.key)&&s.state==='active'?ray.intersectObjects(meshes,false)[0]:null
      if(pressed&&!p.down){
        if(ui){
          const x=ui.uv.x*1200,y=(1-ui.uv.y)*400
          buttons.find(b=>x>=b.x&&x<b.x+b.w&&y>=b.y&&y<b.y+b.h)?.click()
        }else if(hit&&grabs.size<2&&read().state==='active'){
          p.depth=hit.distance
          attach(p.key,hit).input='xr'
        }
      }
      p.down=pressed
      const g=grabs.get(p.key)
      if(g){
        const axes=source.gamepad.axes
        const y=axes[3]??axes[1]??0
        if(Math.abs(y)>.15)p.depth=T.MathUtils.clamp(p.depth-y*dt,.05,5)
        ray.ray.at(p.depth,g.target)
      }
      const length=g?p.depth:ui?.distance??hit?.distance??3
      p.line.position.copy(ray.ray.origin)
      p.line.quaternion.setFromRotationMatrix(mat)
      p.line.scale.z=length
      p.dot.visible=!!(ui||hit)
      ray.ray.at(length,p.dot.position)
    }
    for(const src of pointers.keys())if(!seen.has(src))remove(src)
  }
  function cleanup(){
    clear()
    session=null;rig.visible=false;placed=false
    renderer.shadowMap.enabled=oldShadows
    queueMicrotask(sim.resize)
  }
  async function enter(){
    if(session)return true
    try{
      session=await navigator.xr.requestSession('immersive-vr',{requiredFeatures:['local-floor']})
      oldShadows=renderer.shadowMap.enabled
      renderer.shadowMap.enabled=false
      renderer.xr.enabled=true
      renderer.xr.setReferenceSpaceType('local-floor')
      renderer.xr.setFramebufferScaleFactor(.8)
      session.addEventListener('visibilitychange',()=>{if(session&&session.visibilityState!=='visible')clear()})
      session.addEventListener('end',cleanup,{once:true})
      rig.visible=true
      await renderer.xr.setSession(session)
      return true
    }catch(e){
      if(session)await session.end().catch(()=>{})
      document.getElementById('storeMsg').textContent='Could not enter VR · '+e.message
      return false
    }
  }
  return {input,camera,enter,exit:()=>{const current=session;setTimeout(()=>current?.end().catch(()=>{}),0)}}
}
