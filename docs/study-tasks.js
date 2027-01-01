// Scoring reads MuJoCo state. Targets are visual only and never enter inference.
import * as T from './lib/three.module.min.js'
const V=T.Vector3
const cm=x=>Math.round(100*x)+' cm'
export const tasks={
  reach:['Guided reaching','Bring the right hand into the target while staying in place.'],
  navigate:['Guided navigation','Move into the ring and face the arrow.'],
  pose:['Guided posing','Raise both hands to the side targets at shoulder height.'],
  crouch:['Guided crouching','Crouch through the gate, then stand beyond the line.'],
  roll:['Ground · Roll over','Turn from lying on the back to lying face down.'],
  lie:['Ground · Lie down','From standing, lie face up on the floor.'],
  rise:['Ground · Stand up','From lying on the back, return to standing.']
}
export const startPose=id=>['roll','rise'].includes(id)?'supine':'stand'
export const duration=45, hold=.5
export function goals({d,c,scene,torso,ankleIds}){
  const group=new T.Group()
  scene.add(group)
  const teal=0x008d82, orange=0xf58232
  function shape(geo,color,opacity=1){
    const mesh=new T.Mesh(geo,new T.MeshBasicMaterial({color,transparent:true,opacity,
      depthWrite:false,side:T.DoubleSide}))
    group.add(mesh)
    return mesh
  }
  function bar(x,y,z,w,l,h,color){
    const b=shape(new T.BoxGeometry(w,l,h),color,.72)
    b.position.set(x,y,z)
    return b
  }
  function ball(r){
    const globe=shape(new T.SphereGeometry(r,24,16),teal,.17)
    for(const a of [0,Math.PI/2]){
      const ring=shape(new T.TorusGeometry(r,.003,8,56),teal,.9)
      ring.rotation.x=a
      globe.add(ring)
    }
    return globe
  }
  const reach=new V(.46,-.32,.99)
  const balls=[ball(.10),ball(.13),ball(.13)]
  balls[0].position.copy(reach)
  const dots=[0,1].map(()=>shape(new T.SphereGeometry(.019),orange))
  const nav=shape(new T.RingGeometry(.225,.25,64),teal,.85)
  nav.position.set(1,0,.009)
  const arrow=new T.ArrowHelper(new V(0,1,0),new V(1,0,.018),.42,teal,.12,.12)
  group.add(arrow)
  const heading=new T.ArrowHelper(new V(1,0,0),new V(),.35,orange,.1,.09)
  group.add(heading)
  const gate=[bar(.55,0,1.14,.036,1.4,.038,teal),...[-.7,.7].map(y=>bar(.55,y,.57,.025,.025,1.14,teal)),
    bar(.93,0,.009,.036,1.4,.01,teal)]
  let id,entry,passed
  function setup(task){
    id=task;entry=false;passed=false
    group.visible=!!id
    nav.visible=arrow.visible=heading.visible=id==='navigate'
    gate.forEach(b=>b.visible=id==='crouch')
    balls.forEach((b,i)=>b.visible=i===0?id==='reach':id==='pose')
    dots[0].visible=id==='pose'
    dots[1].visible=id==='pose'||id==='reach'
  }
  const pos=(i,x=0,y=0,z=0)=>{
    const k=4*i,q=d.xquat
    return new V(x,y,z).applyQuaternion(new T.Quaternion(q[k+1],q[k+2],q[k+3],q[k]))
      .add(new V().fromArray(d.xpos,i*3))
  }
  function measure(){
    const q=d.qpos,x=q[0],y=q[1],z=q[2],rot=d.xmat
    const yaw=Math.atan2(rot[c.root*9+3],rot[c.root*9])
    const up=rot[torso*9+8],face=rot[torso*9+6]
    const feet=ankleIds.map(i=>pos(i)),standing=z>=.65&&up>=.8&&feet.every(p=>p.z<.13)
    const hand=i=>pos(c.sites[i+1],...c.local[i+1])
    const result=(ok,text,values)=>({ok,text,values:{pelvisZ:z,torsoUp:up,...values}})
    if(id==='reach'||id==='pose'){
      dots.forEach((b,i)=>b.position.copy(hand(i)))
      if(id==='reach'){
        const error=dots[1].position.distanceTo(reach)
        const travel=Math.max(...feet.map((p,i)=>Math.hypot(p.x,p.y-(i?-.119:.119))))
        return result(standing&&travel<=.18&&error<=.10,cm(error)+' to target · '+(travel>.18?'Return feet':'Aim for ≤ 10 cm'),{error,travel})
      }
      const errors=dots.map((dot,i)=>{
        const goal=balls[i+1].position.set(.09,i?-.57:.57,.30).applyAxisAngle(new V(0,0,1),yaw)
        goal.add(new V(x,y,z))
        return dot.position.distanceTo(goal)
      })
      return result(standing&&Math.max(...errors)<=.13,'Left '+cm(errors[0])+' · Right '+cm(errors[1])+' · Aim for ≤ 13 cm',{errors})
    }
    if(id==='navigate'){
      const distance=Math.hypot(x-1,y),angle=Math.abs(Math.atan2(Math.cos(yaw),Math.sin(yaw)))*180/Math.PI
      heading.position.set(x,y,.03)
      heading.setDirection(new V(Math.cos(yaw),Math.sin(yaw),0))
      return result(standing&&distance<=.25&&angle<=25,cm(distance)+' to center · '+Math.round(angle)+'° off · Aim for ≤ 25 cm / 25°',{distance,angle})
    }
    if(id==='crouch'){
      // Visual gate. Both head and pelvis must pass their own plane while lowered.
      const head=pos(torso,.01,0,.487)
      const front=Math.max(head.x,x),back=Math.min(head.x,x)
      if(front<.47){entry=true;passed=false}
      if(!passed&&front>=.47&&back<=.63){
        if(head.z>1.14||z>.63||z<.3||up<.45||Math.max(Math.abs(y),Math.abs(head.y))>.60)entry=false
        gate[0].material.color.set(entry?teal:orange)
      }else gate[0].material.color.set(teal)
      if(entry&&back>.63)passed=true
      const done=passed&&standing&&x>=.93&&feet.every(p=>p.x>.55)&&Math.abs(y)<=.7
      const text=passed?'Stand beyond the line':!entry?'Missed gate · Move back and retry':'Head '+cm(head.z)+' / 114 · Hips '+cm(z)+' / 63'
      return result(done,text,{headZ:head.z,entry,passed})
    }
    if(id==='rise')return result(standing,'Hip height '+cm(z)+' · Stand upright on both feet',{})
    const alignment=id==='roll'?-face:face
    const low=z<=.22&&pos(torso,0,0,.25).z<.25
    return result(low&&alignment>=.75,(low?'On floor':'Lower to floor')+' · '+Math.round(100*Math.max(0,alignment))+'% facing '+(id==='roll'?'down':'up'),{face})
  }
  return {setup,measure}
}
