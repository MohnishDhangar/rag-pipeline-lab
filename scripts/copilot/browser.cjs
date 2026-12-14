// Only use generated, synthetic fixtures. Block all non-loopback browser traffic.
const { chromium } = require("playwright");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const [origin, output] = process.argv.slice(2);
assert.match(origin, /^http:\/\/127\.0\.0\.1:\d+$/);

(async () => {
  const browser = await chromium.launch({headless: true, executablePath: process.env.CHROMIUM_EXECUTABLE});
  const issues = [], checks = [];
  async function reader(user, width = 1370) {
    const ctx = await browser.newContext({viewport:{width,height:950},serviceWorkers:"block"});
    await ctx.route("**/*", route => {
      if (new URL(route.request().url()).origin !== origin) {
        issues.push("unexpected destination");
        return route.abort();
      }
      return route.continue();
    });
    const page = await ctx.newPage();
    page.setDefaultTimeout(15000);
    page.on("response", r => { if(r.status() >= 400) console.log("status", r.status(), new URL(r.url()).pathname.split("/")[1]); });
    page.on("pageerror", event => issues.push(event.message));
    await page.goto(origin);
    await page.selectOption("#credential", user);
    await page.getByRole("button",{name:"Open demo"}).click();
    await page.locator("#question").waitFor();
    return page;
  }
  async function shot(p, name) {
    assert(await p.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth + 1), name);
    await p.screenshot({path:path.join(output,name+".png"), fullPage:true});
    checks.push(name);
  }
  async function ask(p, question) {
    await p.fill("#question", question);
    const received = p.waitForResponse(r => r.url() === origin+"/search");
    await p.getByRole("button",{name:"Search", exact:true}).click();
    assert.equal((await received).status(),200);
    await p.locator(".question").waitFor();
  }
  try {
    const [ada, ben, mobile, limited, tablet] = await Promise.all([
      reader("Ada"), reader("Ben",390), reader("Ada",375), reader("Ben",800), reader("Ada",960)]);
    await shot(ada,"start");
    await Promise.all([ask(ada,"Compare sampling points and boundary conditions in Alder Flow and Birch Basin."),
                       ask(ben,"What time step did Birch Basin use?"),
                       ask(mobile,"Compare sampling points and boundary conditions in Alder and Birch."),
                       ask(limited,"How many sampling points were used in Birch?"),
                       ask(tablet,"How many sampling points did Cedar use?")]);
    for (const p of [ada, ben, mobile, limited, tablet]) {
      assert.equal(await p.locator(".history a").count(),1);
      assert.equal(await p.locator(".history a").textContent(),await p.locator(".question h2").textContent());
    }
    assert.equal(await mobile.locator("tbody td").count(),4);
    assert(await mobile.locator(".scroll").evaluate(div => div.scrollWidth <= div.clientWidth + 1));
    await shot(mobile,"mobile-comparison");
    assert.equal(await ada.locator("tbody tr").count(),2);
    assert.equal(await ada.locator("tbody td").count(),4);
    assert.equal(await ada.locator(".choices input:checked").count(),2);
    assert(!(await ben.locator("body").innerText()).includes("Alder"));
    await shot(ben,"mobile-short");
    await ask(tablet,"What boundary conditions were used in the Cedar cavity experiment?");
    await tablet.getByText("No clear match").waitFor();
    assert.equal(await tablet.locator("article").count(), 1);
    await shot(tablet,"single-field-gap");
    await ask(limited,"How many sampling points did Alder Flow use?");
    await limited.getByText("Which paper did you mean?").waitFor();
    assert.equal(await limited.locator("article").count(), 0);
    assert.equal(await limited.locator(".choices input:checked").count(), 1);
    await shot(limited,"unknown-title");
    await shot(ada,"comparison");
    const excerpt = await ada.locator(".cite").first().getAttribute("href");
    const history = await ada.locator(".history a").first().getAttribute("href");
    const feedback = await ada.locator(".feedback").getAttribute("action");
    const firstText = await ada.locator("article .papertext").first().textContent();
    await ada.locator(".cite").first().click();
    assert.equal(await ada.locator("#match").textContent(), firstText);
    assert.equal(await ada.locator(".spread img").evaluate(async img => {await img.decode(); return img.naturalWidth>0;}),true);
    const pdf = await ada.locator("a.primary").getAttribute("href");
    assert(pdf.endsWith("#page=1"));
    const file = await ada.request.get(origin+pdf);
    assert.equal(file.status(),200);
    assert((await file.body()).toString("ascii").startsWith("%PDF-"));
    await shot(ada,"page");
    for (const link of [history,excerpt,pdf,excerpt.replace("excerpt","preview")])
      for (const p of [ben,mobile,limited,tablet])
        assert.equal((await p.request.get(origin+link)).status(),404);
    const token = await ben.locator('[name="csrf"]').first().getAttribute("value");
    assert.equal((await ben.request.post(origin+feedback,{headers:{Origin:origin},
                 form:{csrf:token,reason:"helpful"}})).status(),404);
    await ada.getByText("Back to evidence",{exact:false}).click();
    await ada.selectOption("#reason","helpful");
    await ada.getByRole("button",{name:"Send feedback"}).click();
    await ada.getByText("Feedback recorded").waitFor();
    await ask(ada,"And what were the sampling points?");
    assert.equal(await ada.locator(".choices input:checked").count(),2);
    await ada.getByLabel("Birch Basin",{exact:true}).first().uncheck();
    await ada.getByLabel("Cedar Transport",{exact:true}).first().check();
    await ask(ada,"What boundary conditions were imposed?");
    await ada.getByText("No clear match").first().waitFor();
    await shot(ada,"partial");
    await ada.getByText("Reset paper selection").click();
    assert.equal(await ada.locator(".choices input:checked").count(),0);
    await ask(ada,"unfindableqzz");
    assert.equal(await ada.locator("article").count(),0);
    await shot(ada,"empty");
    await ask(ada,"How does this paper describe the results?");
    await ada.getByText("Which paper did you mean?").waitFor();
    await shot(ada,"clarify");
    await ask(ada,"Cedar Transport sampling points " + "grid verification ".repeat(60) + " <script>bad()</script>");
    assert.equal(await ada.locator("script").count(),0);
    await shot(ada,"long");
    fs.writeFileSync(path.join(output,"demo","outage"),"synthetic", {flag:"wx"});
    await ask(ben,"How many sampling points did Birch use?");
    const quote = await ben.locator('form[action^="/quote/"]').getAttribute("action");
    await ben.getByRole("button",{name:"Find exact quotations"}).click();
    await ben.getByText("Quotation unavailable.",{exact:false}).waitFor();
    assert((await ben.locator("article").count())>0);
    assert.equal((await ben.request.post(origin+quote,
      {headers:{Origin:origin},form:{csrf:token}})).status(),200);
    await shot(ben,"outage");
    await ben.locator("article a.page").first().click();
    await ben.locator("#match").waitFor();
    fs.writeFileSync(path.join(output,"demo","revoke"),"synthetic", {flag:"wx"});
    for (const link of [history,excerpt,pdf,excerpt.replace("excerpt","preview")])
      assert.equal((await ada.request.get(origin+link)).status(),404);
    await ada.goto(origin);
    assert(!(await ada.locator("body").innerText()).includes("Alder"));
    assert.equal(await ada.locator(".history a").count(),0);
    await shot(ada,"revoked");
    await ada.getByRole("button", {name:"Sign out", exact:true}).click();
    await ada.locator("#credential").waitFor();
    assert.equal((await ada.request.get(origin+history)).status(),404);
    assert.deepEqual(issues,[]);
    fs.writeFileSync(path.join(output,"rendered.json"), JSON.stringify({checks,issues,
      sessions:5, cross_session_reads:0, unauthorized_after_revoke:0, provider_outage:true,
      browser:browser.version()}, null, 2),{flag:"wx"});
    console.log(checks.join(", "));
  } finally {await browser.close();}
})().catch(error => {console.error(error);process.exitCode=1;});
