from pathlib import Path
from playwright.sync_api import sync_playwright
p=Path(__file__).resolve().parent
with sync_playwright() as s:
 b=s.chromium.launch(headless=True,channel='chrome')
 page=b.new_page(viewport={'width':1200,'height':1698},device_scale_factor=2)
 page.goto((p/'poster.html').as_uri())
 page.screenshot(path=str(p/'poster_preview.png'),full_page=True)
 page.pdf(path=str(p/'poster_A1.pdf'),print_background=True,prefer_css_page_size=True)
 print('Outside page:',page.locator('svg text').evaluate_all('(els)=>els.filter(e=>{const b=e.getBBox();return b.x+b.width>1200||b.y+b.height>1698}).map(e=>e.textContent)'))
 print('Horizontal text collisions:',page.locator('svg text').evaluate_all('''els=>{let out=[];for(let i=0;i<els.length;i++)for(let j=i+1;j<els.length;j++){let a=els[i].getBBox(),b=els[j].getBBox();if(a.x<b.x+b.width&&a.x+a.width>b.x&&a.y<b.y+b.height&&a.y+a.height>b.y)out.push([els[i].textContent,els[j].textContent])}return out}'''))
 b.close()
