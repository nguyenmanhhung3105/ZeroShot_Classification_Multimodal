from pathlib import Path
import json
from playwright.sync_api import sync_playwright
ROOT=Path(__file__).resolve().parents[1]
ASSETS=ROOT/'src/fakeddit_v3/web'
record={'task':'2way','labels':['Real','Fake'],'predicted_name':'Real','execution_mode':'synthetic_demo','evidence_status':'insufficient','metadata':{'title':'🙂 Paris café <img onerror=bad>','image_size':[100,80],'display_image':'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jRZkAAAAASUVORK5CYII='},'evidence':{'target':0,'score_kind':'model_logit','interventions':[
 {'kind':'image','pair':'i1','x1':0,'y1':0,'x2':50,'y2':40,'before':3,'after':2,'delta':1,'logits_before':[3,2],'logits_after':[2,3]},
 {'kind':'image','pair':'i2','x1':50,'y1':40,'x2':100,'y2':80,'before':3,'after':3.2,'delta':-.2},
 {'kind':'text','pair':'t1','start':2,'end':7,'text':'Paris','before':3,'after':2.5,'delta':.5},
 {'kind':'text','pair':'t2','start':8,'end':12,'text':'café','before':3,'after':3.3,'delta':-.3},
 {'kind':'image','pair':'control','control':True,'delta':1}]}}
with sync_playwright() as p:
 browser=p.chromium.launch()
 page=browser.new_page()
 page.set_content('<!doctype html><html lang="vi"><head><meta charset="utf-8"></head><body><main style="margin:20px;max-width:1100px"><div id="fixture"></div></main></body></html>')
 page.add_style_tag(path=str(ASSETS/'style.css'))
 page.add_script_tag(path=str(ASSETS/'evidence-ui.js'))
 page.evaluate('(r)=>document.querySelector("#fixture").append(EvidenceUI.render(r))',record)
 assert page.locator('svg g').count()==2
 assert page.locator('.evidence-word').count()==2
 assert page.locator('.evidence-marked-title').inner_text()==record['metadata']['title']
 assert page.locator('img[onerror]').count()==0
 assert not page.locator('details').evaluate('(n)=>n.open')
 assert page.locator('svg rect').nth(0).get_attribute('fill')!=page.locator('svg rect').nth(1).get_attribute('fill')
 page.locator('svg g').nth(0).focus();page.keyboard.press('Enter')
 assert 'Real → Fake' in page.locator('.evidence-readout').inner_text()
 assert 'giảm 1.0000' in page.locator('.evidence-readout').inner_text()
 page.locator('svg g').nth(1).dispatch_event('click')
 assert 'tăng 0.2000' in page.locator('.evidence-readout').inner_text()
 assert 'Mô hình đổi' not in page.locator('.evidence-readout').inner_text()
 page.locator('.evidence-word').first.click()
 assert 'Paris' not in page.locator('.evidence-title-comparison > div').nth(1).inner_text()
 assert page.locator('.evidence-unmeasured').count()>0
 for width in [1440,768,390,320]:
  page.set_viewport_size({'width':width,'height':1100})
  assert page.evaluate('document.documentElement.scrollWidth<=innerWidth'),f'overflow {width}'
  page.screenshot(path=f'/tmp/evidence-redesign-{width}.png',full_page=True)
 print('PASS: actual DOM; signed colors, Unicode, keyboard, before/after, measured label change, unmeasured spans, safe title, collapsed details, four screen widths')
 browser.close()
