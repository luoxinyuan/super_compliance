"""Playwright pilot checks. Serve docs/ over HTTP and pass the site URL."""
import json
import sys

from playwright.sync_api import sync_playwright


with sync_playwright() as pw:
    browser = pw.chromium.launch(args=['--enable-unsafe-swiftshader'])
    page = browser.new_page(viewport={'width': 940, 'height': 640})
    errors = []
    page.on('pageerror', lambda error: errors.append(str(error)))
    page.goto(sys.argv[1].rstrip('/') + '/?study')
    page.wait_for_selector('#begin:enabled', timeout=60000)
    # Verify scoring on artificial kinematics, independent of learned behavior.
    checks = page.evaluate("""async () => {
      const T=await import('./lib/three.module.min.js')
      const {goals,tasks}=await import('./study-tasks.js')
      const c=await (await fetch('./g1.json')).json()
      const d={qpos:[0,0,.76],xpos:Array(96).fill(0),xmat:Array(288).fill(0),
        xquat:Array.from({length:128},(_,i)=>+(i%4===0))}
      const torso=17
      d.xmat[9*torso+8]=1
      d.xmat[9*c.root]=1
      const set=(i,x,y,z)=>d.xpos.splice(3*i,3,x,y,z)
      set(torso,0,0,.80)
      const g=goals({d,c,scene:new T.Scene(),ankleIds:[8,14],torso})
      const checks={}
      for(const id of Object.keys(tasks)){
        if(id==='rise')continue
        g.setup(id)
        checks[id+' initial']=!g.measure().ok
      }
      g.setup('reach')
      set(31,.46-.116,-.32,.99)
      checks.reach=g.measure().ok
      g.setup('pose')
      set(24,.09-.116,.57,1.06)
      set(31,.09-.116,-.57,1.06)
      checks.pose=g.measure().ok
      g.setup('navigate')
      d.qpos[0]=1
      checks.heading=!g.measure().ok
      d.xmat[9*c.root]=0;d.xmat[9*c.root+3]=1
      checks.navigate=g.measure().ok
      g.setup('crouch')
      for(const lowered of [false,true]){
        const z=lowered?.57:.76
        for(const x of [0,.55,.8,1]){
          d.qpos=[x,0,x===1?.76:z];set(torso,x,0,d.qpos[2]+.04)
          set(8,x,.1,0);set(14,x,-.1,0)
          checks['gate '+lowered+' '+x]=g.measure().ok===(lowered&&x===1)
        }
      }
      g.setup('rise')
      checks.rise=g.measure().ok
      d.qpos[2]=.1;set(torso,0,0,.1)
      d.xquat.splice(68,4,Math.SQRT1_2,0,Math.SQRT1_2,0)
      for(const id of ['roll','lie']){
        g.setup(id)
        d.xmat[9*torso+6]=id==='roll'?-1:1
        checks[id]=g.measure().ok
      }
      return checks
    }""")
    assert all(checks.values()), checks
    page.select_option('#condition', 'four')
    assert '17 trials' in page.inner_text('#schedule')
    page.select_option('#condition', 'ground60')
    page.select_option('#task', 'pose')
    page.click('#begin')
    page.click('#go')
    page.mouse.move(588, 255)
    page.mouse.down()
    page.mouse.move(568, 265)
    page.keyboard.down('Shift')
    page.mouse.up()
    page.keyboard.up('Shift')
    page.mouse.move(596, 255)
    page.mouse.down()
    page.mouse.move(616, 265)
    page.wait_for_function('document.querySelector("#clock").innerText.includes(" + ")', timeout=10000)
    page.wait_for_timeout(300)
    page.mouse.up()
    page.click('#unpin')
    page.click('#endTrial')
    page.click('.numbers button')
    page.click('#next')
    with page.expect_download() as result:
        page.click('#json')
    trial = json.loads(result.value.path().read_text())['trials'][0]
    assert trial['outcome'] == 'ended' and trial['predictability'] == 1
    assert 0 < trial['peakN'] <= 30 and trial['dualSeconds'] > 0
    assert len(trial['states']) == round(trial['simSeconds'] * 50) + 1
    assert abs(sum(sum(v*v for v in row[-1])**.5 for row in trial['contacts']) * .005 - trial['impulseNs']) < .001
    page.reload()
    page.wait_for_selector('#recover:visible')
    assert not errors, errors
    print('Passed task scoring, dual drag, data export and local recovery.')
    browser.close()
