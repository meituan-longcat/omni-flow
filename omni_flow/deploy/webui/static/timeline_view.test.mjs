import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
const { installTimelineView } = await import('data:text/javascript;base64,' + fs.readFileSync(new URL('./timeline_view.js', import.meta.url)).toString('base64'));
class Element {
  constructor(tag) { this.tag = tag; this.children = []; this.listeners = {}; this._value = ''; this.textContent = ''; }
  get value() { return this._value; }
  set value(v) { this._value = this.tag === 'select' && !this.children.some(c => c.value === v) ? '' : v; }
  replaceChildren(...items) { this.children = items; if (this.tag === 'select') this._value = items[0]?.value || ''; }
  append(...items) { this.children.push(...items); }
  addEventListener(event, fn) { this.listeners[event] = fn; }
}
const settle = () => new Promise(resolve => setImmediate(resolve));
function setup(handler) {
  const elements = new Map();
  const $ = id => { if (!elements.has(id)) elements.set(id, new Element(id === 'tl-request-select' ? 'select' : 'div')); return elements.get(id); };
  globalThis.document = { createElement: tag => new Element(tag) };
  const calls = [], reports = [];
  let source = 'http://one/timeline';
  globalThis.fetch = async url => { calls.push(url); const data = await handler(new URL(url, 'http://ui/')); return {ok: true, json: async () => ({ok: true, data})}; };
  const view = installTimelineView({ $, timelineUrl: () => source, renderReport: report => reports.push(report) });
  const choose = async id => { $('tl-request-select').value = id; $('tl-request-select').listeners.change(); await settle(); };
  return { $, view, calls, reports, choose, source: value => { source = value; } };
}
const traces = [
  {trace_id: 's1:g', session_id: 's1', gc_id: 'g', request_id: 'business1'},
  {trace_id: 's2:g', session_id: 's2', gc_id: 'g', request_id: 'business2'},
];

test('one renderer, lazy request fetch, canonical identity and business-ID search', async () => {
  const h = setup(url => url.searchParams.has('trace_id') ? {report: {request: url.searchParams.get('trace_id')}} : url.pathname.endsWith('/request') ? {traces} : {report: {all: true}});
  assert.equal(h.calls.length, 0);
  await h.view.refresh();
  assert.equal(h.calls.filter(url => url.includes('trace_id=')).length, 0);
  assert.deepEqual(h.reports.at(-1), {all: true});
  h.$('tl-request-search').value = 'business2'; h.$('tl-request-search').listeners.input();
  assert.deepEqual(h.$('tl-request-select').children.map(o => o.value), ['', 's2:g']);
  await h.choose('s2:g');
  assert.deepEqual(h.reports.at(-1), {request: 's2:g'});
  await h.choose('');
  assert.deepEqual(h.reports.at(-1), {all: true});
  assert.equal(h.calls.filter(url => url.includes('trace_id=')).length, 1);
});

test('late responses cannot overwrite another request, capture reset or Entry', async () => {
  const pending = [];
  const h = setup(url => url.searchParams.has('trace_id') ? new Promise(resolve => pending.push(resolve)) : url.pathname.endsWith('/request') ? {traces} : {report: {all: true}});
  await h.view.refresh();
  await h.choose('s1:g'); await h.choose('s2:g');
  pending[1]({report: {second: true}}); await settle();
  pending[0]({report: {first: true}}); await settle();
  assert.deepEqual(h.reports.at(-1), {second: true});
  await h.choose('s1:g'); h.view.reset(); pending[2]({report: {old: true}}); await settle();
  assert.deepEqual(h.reports.at(-1), {});
  await h.view.refreshIndex(); await h.choose('s1:g'); h.source('http://two/timeline');
  pending[3]({report: {wrongEntry: true}}); await settle();
  assert.notDeepEqual(h.reports.at(-1), {wrongEntry: true});
  await h.view.refresh();
  assert.equal(h.$('tl-request-select').value, '');
});

test('shared work stays separate and raw span rendering is lazy', async () => {
  const batch = {trace_id:'__compute_batch__:batch', session_id:'__compute_batch__', gc_id:'batch'};
  const h = setup(url => url.searchParams.has('trace_id') ? {report: {batch: true}, traces:[{role:'encoder', trace:{spans:[{events:[{attrs:{shared_work:true, request_links:[{parent_span:{session_id:'s1', gc_id:'g'}}]}}]}]}}]} : url.pathname.endsWith('/request') ? {traces:[...traces, batch]} : {report:{all:true}});
  await h.view.refresh(); await h.choose(batch.trace_id);
  assert.deepEqual(h.reports.at(-1), {batch:true});
  const [links, raw] = h.$('tl-request-details').children;
  assert.equal(links.children[0].textContent, 's1:g');
  assert.equal(raw.children[1].textContent, '');
  raw.open = true; raw.listeners.toggle();
  assert.match(raw.children[1].textContent, /request_links/);
});

test('one Timeline tab and shared capture controls', () => {
  const html = fs.readFileSync(new URL('./index.html', import.meta.url), 'utf8');
  assert.match(html, /data-tab="timeline"/);
  assert.doesNotMatch(html, /data-tab="request-timeline"|pane-request-timeline|rtl-refresh/);
  assert.match(html, /tl-request-select/);
  assert.match(html, /Retain request details/);
});
