// Synthetic papers only. The launching parent supplies a temporary password over stdin.
const { chromium } = require('playwright');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const [, , origin, output] = process.argv;
const password = fs.readFileSync(0, 'utf8');
assert(/^http:\/\/127\.0\.0\.1:\d+$/.test(origin));
(async () => {
  const browser = await chromium.launch({ headless: true, executablePath: process.env.CHROMIUM_EXECUTABLE });
  const problems = [];
  try {
    const ctx = await browser.newContext({
      serviceWorkers: 'block', viewport: { width: 1280, height: 900 },
      httpCredentials: { username: 'reader', password, origin }
    });
    await ctx.route('**/*', r => {
      if (new URL(r.request().url()).origin === origin) return r.continue();
      problems.push('outside origin');
      return r.abort();
    });
    const page = await ctx.newPage();
    page.setDefaultTimeout(12000);
    page.on('pageerror', () => problems.push('page error'));
    page.on('console', msg => { if (/security policy/i.test(msg.text())) problems.push('CSP'); });
    const check = async (name) => {
      assert(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth + 1));
      assert(!(await page.locator('body').textContent()).includes(password));
      await page.screenshot({ path: path.join(output, name + '.png') });
    };
    const unauth = await browser.newContext();
    assert.equal((await unauth.request.get(origin)).status(), 401);
    await page.goto(origin);
    await page.locator('#filter').waitFor();
    await check('open');
    await page.fill('#filter', 'Alder');
    assert.equal(await page.locator('.choices label:visible').count(), 1);
    await page.getByLabel('Alder Flow', {exact: true}).check();
    await page.fill('#filter', 'basin');
    await page.getByLabel('Birch Basin', {exact: true}).check();
    assert.equal(await page.locator('.scope button').count(), 2);
    await page.fill('#question', 'Compare sampling points and boundary conditions.');
    let reportProgress;
    const progress = new Promise(resolve => reportProgress = resolve);
    await page.exposeBinding('reportReaderProgress', (_source, state) => reportProgress(state));
    await page.evaluate(() => {
      const form = document.querySelector('#query');
      const status = document.querySelector('#progress');
      // Observe from the submitting document while Chromium awaits the response.
      const observer = new MutationObserver(() => {
        if (!status.textContent.includes('Waiting for local results.')) return;
        observer.disconnect();
        window.reportReaderProgress({
          disabled: form.querySelector('button').disabled,
          busy: form.getAttribute('aria-busy') === 'true',
          duplicatePrevented: !form.dispatchEvent(new SubmitEvent('submit', { cancelable: true }))
        });
      });
      observer.observe(status, { childList: true, characterData: true, subtree: true });
    });
    let resume, count = 0;
    const gate = new Promise(resolve => resume = resolve);
    await page.route(origin + '/search', async route => {
      count++;
      await gate;
      await route.continue();
    });
    let timer;
    try {
      await page.keyboard.press('Control+Enter');
      const state = await Promise.race([progress, new Promise((_, reject) => {
        timer = setTimeout(() => reject(new Error('Slow-search feedback did not appear')), 5000);
      })]);
      assert.deepEqual(state, { disabled: true, busy: true, duplicatePrevented: true });
    } finally {
      clearTimeout(timer);
      resume();
    }
    await page.waitForLoadState('domcontentloaded');
    assert.equal(count, 1);
    await page.getByText('Check context', {exact: true}).first().waitFor();
    assert.equal(await page.locator('.choices input:checked').count(), 2);
    assert.equal(await page.locator('.matrix tbody td').count(), 4);
    assert.equal(await page.locator('.matrix blockquote').count(), 5);
    await check('comparison');
    await page.setViewportSize({width: 360, height: 780});
    await page.locator('.matrix').scrollIntoViewIfNeeded();
    await check('phone');
    const excerpt = await page.locator('.cite').first().getAttribute('href');
    const text = await page.locator('blockquote').first().textContent();
    assert.equal((await unauth.request.get(origin + excerpt)).status(), 401);
    await page.locator('.cite').first().click();
    assert.equal(await page.locator('#match .focus').first().textContent(), text);
    await page.locator('.spread img').evaluate(img => img.decode());
    await page.locator('.reader > a').first().click();
    await page.locator('.provenance summary').click();
    const [download] = await Promise.all([page.waitForEvent('download'),
      page.getByRole('button', { name: 'Save source record' }).click()]);
    assert.equal(download.suggestedFilename(), 'sources.json');
    await download.saveAs(path.join(output, 'sources.json'));
    await page.getByRole('button', { name: 'Edit question' }).click();
    assert.equal(await page.inputValue('#question'), 'Compare sampling points and boundary conditions.');
    await page.getByRole('button', {name: 'Remove Alder Flow'}).click();
    assert.equal(await page.locator('.choices input:checked').count(), 1);
    await page.fill('#question', 'Was the time step 0.5 ms?');
    await page.getByRole('button', {name:'Search', exact: true}).click();
    await page.getByText('Check context', {exact:true}).waitFor();
    assert.equal(await page.locator('.choices input:checked').count(), 1);
    assert((await page.locator('blockquote').textContent()).includes('0.5 s.'));
    await check('units');
    assert.equal((await ctx.cookies()).length, 0);
    await page.getByRole('button', {name:'End session'}).click();
    await page.getByText('Session ended.', {exact:false}).waitFor();
    assert.equal((await page.goto(origin + excerpt)).status(), 410);
    assert.deepEqual(problems, []);
    fs.writeFileSync(path.join(output, 'summary.json'), JSON.stringify({
      browser: browser.version(), desktop: true, phone: true, filters: true,
      highlights: 5, wrongUnitPrompt: true, unauthorized: 401, signedOut: 410,
      cookies: 0, outsideRequests: 0, slowSearchFeedback: true, duplicatePrevented: true, problems
    }, null, 2), {flag: 'wx'});
    console.log('Local reader, filter, comparison, page, export, units and session checks passed.');
  } finally {
    await browser.close();
  }
})().catch(error => {console.error(error.message); process.exitCode = 1;});
