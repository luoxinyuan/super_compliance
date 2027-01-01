"""Playwright regression test. Serve docs/ over HTTP and pass its URL."""
import sys
from playwright.sync_api import sync_playwright

with sync_playwright() as pw:
    browser = pw.chromium.launch(args=['--enable-unsafe-swiftshader'])
    page = browser.new_page(viewport={'width':1100,'height':740})
    # Advance a fixed number of simulation steps between real mouse events.
    def hook(route):
        res = route.fetch()
        src = res.text().split('renderer.setAnimationLoop(')[0] + ( '''
        draw()
        window.advance = async count => {
          const log = []
          for(let j=0;j<count;j++) {
            await control()
            log.push(grabs.values().next().value?.force.toArray() ?? [0,0,0])
          }
          draw()
          return log
        }
        ''')
        route.fulfill(response=res,body=src)
    page.route('**/app.js*',hook)
    page.goto(sys.argv[1])
    page.wait_for_function('!!window.advance',timeout=60000)
    def advance(n):
        return page.evaluate('(n)=>window.advance(n)',n)
    advance(80)
    page.mouse.move(550,310)
    page.mouse.down()
    hold=advance(10)
    assert page.locator('#part').inner_text()=='torso'
    page.mouse.move(570,310)
    small=advance(10)
    page.mouse.move(850,310)
    large=advance(2)
    page.mouse.up()
    free=advance(1)
    def norm(f):
        return sum(x*x for x in f)**.5
    for name,record in [('hold',hold),('20px',small),('300px',large),('released',free)]:
        print(name, [round(norm(f),3) for f in record], 'N', [round(x,3) for x in record[0]])
    assert max(map(norm,hold))<1
    assert 2<norm(small[0])<8 and max(map(norm,small))<10
    assert all(sum(a*b for a,b in zip(f,small[0]))>0 for f in small)
    assert abs(norm(large[0])-30)<1e-5
    assert norm(free[0])==0
    browser.close()
