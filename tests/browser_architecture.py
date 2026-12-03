"""Check the restored legacy simulation UI, without exports or model calls."""

import threading
from http.server import ThreadingHTTPServer

from playwright.sync_api import sync_playwright

from fakeddit_v3.demo_service import Store, make_handler


def main():
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(Store(), "test-simulation-token"))
    server.RequestHandlerClass = make_handler(Store(), "test-simulation-token", web_port=server.server_port)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            page = browser.new_page(viewport={"width": 1600, "height": 1100}, reduced_motion="reduce")
            errors, architecture_requests = [], []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.on("request", lambda request: architecture_requests.append(request.url) if "/architecture-" in request.url else None)
            page.goto(f"http://127.0.0.1:{server.server_port}/#view-simulations")
            page.wait_for_selector("#sim-visual .sim-stage-svg")
            assert page.locator('#sim-families button').first.get_attribute('data-family') == 'system'
            assert page.locator('#sim-visual svg').get_attribute('data-pipeline') == 'system'
            page.wait_for_function("() => document.querySelector('#sim-input-preview img').naturalWidth > 0")
            assert not architecture_requests
            assert page.locator(".architecture-toolbar, .architecture-surface, #arch-focus").count() == 0
            assert page.locator("#sim-calculation").bounding_box()["y"] >= (
                page.locator("#sim-visual").bounding_box()["y"] + page.locator("#sim-visual").bounding_box()["height"] - 1
            )
            for width, height in [(1600, 1100), (1280, 900), (1201, 900), (1100, 800), (1040, 768), (1024, 768), (812, 375), (375, 812)]:
                page.set_viewport_size({"width": width, "height": height})
                page.wait_for_timeout(100)
                for key, family in [("system", "system"), ("zero", "zero"), ("contextual", "adaptation"), ("few", "fewshot")]:
                    page.locator(f'#sim-families [data-family="{family}"]').click()
                    page.locator(f"#sim-tab-{key}").click()
                    count = page.locator("#sim-timeline button").count()
                    for index in range(count):
                        page.locator("#sim-timeline button").nth(index).click()
                        assert page.locator("#sim-visual .sim-stage-svg").count() == 1
                        assert page.locator('#sim-visual [data-input-image]').count() >= 1
                        assert page.locator('#sim-visual .sim-node-icon').count() == page.locator('#sim-visual [data-pipeline-node]').count()
                        assert page.locator('#sim-visual [data-shape]').evaluate_all('nodes => new Set(nodes.map(n=>n.dataset.shape)).size') >= 6
                        assert not page.locator("#sim-visual svg").evaluate("svg => /NaN|undefined/.test(svg.outerHTML)")
                        assert page.locator("#sim-calculation").inner_text().strip()
                        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
                        outside = page.locator("#sim-visual svg").evaluate("""svg => {
                            const v=svg.viewBox.baseVal;
                            return Array.from(svg.querySelectorAll('text')).flatMap(t => {
                                const b=t.getBBox();
                                return b.x>=-1 && b.y>=-1 && b.x+b.width<=v.width+1 && b.y+b.height<=v.height+1
                                    ? [] : [{text:t.textContent,box:[b.x,b.y,b.width,b.height],viewport:[v.width,v.height]}];
                            });
                        }""")
                        assert not outside, (width, key, index, outside)
                        overlaps = page.locator("#sim-visual svg").evaluate("""svg => {
                            const texts=Array.from(svg.querySelectorAll('text')).map(t=>({text:t.textContent,b:t.getBBox()}));
                            const result=[];
                            texts.forEach((a,i)=>texts.slice(i+1).forEach(c=>{
                                const dx=Math.min(a.b.x+a.b.width,c.b.x+c.b.width)-Math.max(a.b.x,c.b.x);
                                const dy=Math.min(a.b.y+a.b.height,c.b.y+c.b.height)-Math.max(a.b.y,c.b.y);
                                if(dx>2 && dy>2)result.push([a.text,c.text]);
                            }));
                            return result;
                        }""")
                        assert not overlaps, (width, key, index, overlaps)
                        layout_errors = page.locator("#sim-visual svg").evaluate("""svg => {
                            const nodes=Array.from(svg.querySelectorAll('[data-pipeline-node]')).map(n=>({id:n.dataset.pipelineNode,box:n.dataset.bounds.split(',').map(Number),n}));
                            const errors=[];
                            nodes.forEach((a,i)=>{
                                const [x,y,w,h]=a.box;
                                for(const t of a.n.querySelectorAll('text')){
                                    const b=t.getBBox();
                                    if(b.x<x+5 || b.y<y+5 || b.x+b.width>x+w-5 || b.y+b.height>y+h-5)errors.push(['text outside node',a.id,t.textContent]);
                                    const body=a.n.querySelector('.sim-node-body');
                                    for(const [xx,yy] of [[b.x,b.y],[b.x+b.width,b.y],[b.x,b.y+b.height],[b.x+b.width,b.y+b.height]]){
                                        if(!body.isPointInFill(new DOMPoint(xx,yy)))errors.push(['text outside shape',a.id,t.textContent]);
                                    }
                                }
                                for(const b of nodes.slice(i+1)){
                                    const [xx,yy,ww,hh]=b.box;
                                    if(!(x+w+16<=xx || xx+ww+16<=x || y+h+16<=yy || yy+hh+16<=y))errors.push(['node spacing',a.id,b.id]);
                                }
                            });
                            for(const path of svg.querySelectorAll('[data-flow-from]')){
                                const length=path.getTotalLength();
                                for(let d=3;d<length-3;d+=5){
                                    const p=path.getPointAtLength(d);
                                    for(const node of nodes){
                                        const [x,y,w,h]=node.box;
                                        if(p.x>x+2 && p.x<x+w-2 && p.y>y+2 && p.y<y+h-2 && node.n.querySelector('.sim-node-body').isPointInFill(p)){
                                            errors.push(['wire crosses node',path.dataset.flowFrom,path.dataset.flowTo,node.id]);break;
                                        }
                                    }
                                    if(errors.length)break;
                                }
                            }
                            return errors;
                        }""")
                        assert not layout_errors, (width, key, index, layout_errors)
                    if key != "system":
                        assert page.locator("#sim-output .sim-output-label").count() == 1
            page.set_viewport_size({"width": 1600, "height": 1100})
            page.locator('#sim-families [data-family="adaptation"]').click()
            page.locator("#sim-restart").click()
            page.locator("#sim-next").click()
            coordinates = page.locator("#sim-visual [data-image]").evaluate_all("nodes => nodes.map(n => [n.getAttribute('cx'), n.getAttribute('cy')])")
            assert len(coordinates) == 41
            context_bounds = list(map(float, page.locator('[data-pipeline-node="context"]').get_attribute('data-bounds').split(',')))
            assert context_bounds[2] <= 320 and context_bounds[3] <= 238
            before_color = None
            for step in range(2, 7):
                page.locator('#sim-timeline button').nth(step).click()
                assert coordinates == page.locator("#sim-visual [data-image]").evaluate_all("nodes => nodes.map(n => [n.getAttribute('cx'), n.getAttribute('cy')])")
                assert page.locator('[data-anchor]').count() == 2
                assert page.locator('[data-context-region]').count() == 2
                assert page.locator('[data-neighbor]').count() == (3 if step >= 3 else 0)
                assert page.locator('[data-stat-mean]').count() == (2 if step >= 5 else 0)
                color = page.locator('[data-image="41"]').get_attribute('fill')
                if step == 2:
                    before_color = color
                if step >= 4:
                    assert color != before_color
            page.locator('#sim-families [data-family="fewshot"]').click()
            page.locator("#sim-case").select_option("edited")
            page.locator("#sim-timeline button").last.click()
            assert page.locator("#sim-output .sim-output-label").inner_text() == "Manipulated"
            page.locator("#sim-restart").click()
            page.locator("#sim-present").click()
            assert "simulation-presenting" in page.locator("#view-simulations").get_attribute("class")
            page.keyboard.press("ArrowRight")
            assert page.locator("#sim-timeline button").nth(1).get_attribute("aria-pressed") == "true"
            page.keyboard.press("Escape")
            assert "simulation-presenting" not in page.locator("#view-simulations").get_attribute("class")
            page.locator("#sim-restart").click()
            page.locator("#sim-speed").select_option("2")
            page.locator("#sim-play").click()
            page.wait_for_function("() => document.querySelectorAll('#sim-timeline button')[1].getAttribute('aria-pressed') === 'true'")
            page.locator("#sim-play").click()
            assert page.locator("#sim-visual animateMotion").count() == 0
            page.emulate_media(reduced_motion="no-preference")
            page.locator("#sim-restart").click()
            page.locator("#sim-next").click()
            assert page.locator("#sim-visual animateMotion").count() > 0
            page.get_by_role("navigation").get_by_role("link", name="Cấu hình suy luận", exact=True).click()
            page.locator("#title").fill("Giữ nội dung khi chuyển sang mô phỏng")
            page.get_by_role("navigation").get_by_role("link", name="Mô phỏng phương pháp", exact=True).click()
            page.get_by_role("navigation").get_by_role("link", name="Cấu hình suy luận", exact=True).click()
            assert page.locator("#title").input_value() == "Giữ nội dung khi chuyển sang mô phỏng"
            assert not errors, errors
            browser.close()
        print("PASS: detailed pipelines; 24 steps across 8 viewports; node padding, text bounds, wire routing, stable contextual dots, case changes, presentation, speed, animation, reduced motion and preserved form; no images generated")
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


if __name__ == "__main__":
    main()
