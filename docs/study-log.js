// No upload. Persist each trial separately so an interrupted session is recoverable.
export function journal(){
  const db=new Promise((resolve,reject)=>{
    const req=indexedDB.open('g1-study-v1',1)
    req.onupgradeneeded=()=>req.result.createObjectStore('trials')
    req.onsuccess=()=>resolve(req.result)
    req.onerror=()=>reject(req.error)
  })
  const memory=new Map()
  async function store(mode,fn){
    const database=await db
    return new Promise((resolve,reject)=>{
      const tx=database.transaction('trials',mode)
      const req=fn(tx.objectStore('trials'))
      tx.oncomplete=()=>resolve(req.result)
      tx.onabort=()=>reject(tx.error)
    })
  }
  async function save(trial){
    const key=trial.session+'-'+String(trial.index).padStart(3,'0')
    memory.set(key,trial)
    await store('readwrite',s=>s.put(trial,key))
  }
  async function keys(){
    return [...new Set([...(await store('readonly',s=>s.getAllKeys()).catch(()=>[])),...memory.keys()])]
  }
  async function download(format,session){
    const rows=[]
    for(const k of await keys()){
      if(session&&!k.startsWith(session+'-'))continue
      rows.push(memory.get(k)??await store('readonly',s=>s.get(k)))
    }
    if(!rows.length)return
    let body
    if(format==='csv'){
      const cols=['session','index','task','policy','device','pauses','outcome','simSeconds','wallSeconds','impulseNs','peakN','dualSeconds','predictability','intuitiveness','effort','coordination']
      body=[cols.join(','),...rows.map(row=>cols.map(key=>row[key]??'').join(','))].join('\r\n')
    }else body=JSON.stringify({protocol:'G1-guidance-v1',dt:.005,world:'Z up, metres, newtons',
      state:['physicsTick','qpos','taskMetrics'],contact:['physicsTick','pointer','link','site','linkLocalXYZ','worldXYZ','anchorXYZ','forceXYZ'],trials:rows})
    const a=document.createElement('a')
    a.href=URL.createObjectURL(new Blob([body],{type:format==='csv'?'text/csv':'application/json'}))
    a.download='g1-'+(session||'local')+'.'+format
    a.click()
    setTimeout(()=>URL.revokeObjectURL(a.href),60000)
  }
  return {save,keys,download,async clear(){await store('readwrite',s=>s.clear());memory.clear()}}
}
