// The chat page x0ne-proxy serves on its own loopback address: a client of the proxy's API. It
// asks this origin for the pinned models and for chat completions, and no other address. The
// conversation and the local token are held in memory only: a reload starts from nothing.
'use strict';

(() => {
  const MODELS = '/v1/models';
  const CHAT = '/v1/chat/completions';
  // What the proxy says of an answer it gives, in the header `x0ne-proxy` of a 200: checked
  // before its first word, or at its end. read() gives this page neither before its end.
  const VERIFIED = 'sealed; verified';
  const AT_THE_END = 'sealed; receipt checked at the end';
  // The code of this proxy's own refusal of a request without its local token. The gateway's
  // refusals come with other codes: the proxy says none of them under this one.
  const ASKS_TOKEN = 'local_token';
  // The header a key's warning comes in, on an answer and on a refusal once the question
  // left: its node was accepted without Intel's latest verdict.
  const TCB_WARNING = 'x0ne-tcb-warning';
  // The header of a refusal whose words the proxy did not write: who wrote them, as the proxy
  // says it ("from the gateway; not verified"). Its own refusals carry none.
  const RELAYED = 'x0ne-proxy-relayed';
  // Intel's statuses of a platform that is not up to date, as Intel spells them.
  const BEHIND = [
    'SWHardeningNeeded',
    'ConfigurationNeeded',
    'ConfigurationAndSWHardeningNeeded',
    'OutOfDate',
    'OutOfDateConfigurationNeeded',
    'Revoked',
  ];
  // What the proxy writes where a secret of its own stood (`say::STRUCK`).
  const STRUCK = '[secret removed]';
  // How the proxy's warning begins when a pinned reference is a rehearsal's; any other warning
  // is of development anchors.
  const REHEARSAL = "a rehearsal's release";
  // The web chat's sampling for Qwen3 (web/chat/context.mjs): without it the node decodes
  // greedily and stops at 256 tokens. 4096 is the node's ceiling.
  const DECODING = { max_completion_tokens: 4096, temperature: 0.7, top_p: 0.8 };

  const $ = (id) => document.getElementById(id);
  const el = {
    dev: $('dev'),
    rehearsal: $('rehearsal'),
    models: $('models'),
    model: $('model'),
    fresh: $('new'),
    theme: $('theme'),
    scroll: $('scroll'),
    home: $('home'),
    gate: $('gate'),
    token: $('token'),
    homeMsg: $('home-msg'),
    again: $('again'),
    thread: $('thread'),
    composer: $('composer'),
    input: $('input'),
    send: $('send'),
  };

  // All this page holds.
  let token = '';
  let messages = [];
  let busy = false;

  function make(tag, cls, text) {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  // One request to this origin, with the local token when the reader gave one.
  function ask(path, init = {}) {
    const headers = { ...init.headers };
    if (token) headers.Authorization = `Bearer ${token}`;
    return fetch(path, {
      ...init,
      headers,
      cache: 'no-store',
      credentials: 'omit',
      redirect: 'error',
      referrerPolicy: 'no-referrer',
    });
  }

  // A refusal (OpenAI's error shape): the proxy's own words, or another machine's when the
  // proxy says it relays them, and then named before them. The gateway never speaks as the proxy.
  async function refusal(r) {
    let said = null;
    try {
      said = (await r.json()).error;
    } catch {
      said = null;
    }
    const words =
      said && typeof said.message === 'string'
        ? said.message
        : `x0ne-proxy answered HTTP ${r.status} without a reason.`;
    const from = r.headers.get(RELAYED);
    const e = new Error(from === null ? words : `x0ne-proxy relays these words, ${from}: ${words}`);
    e.status = r.status;
    e.code = said && said.code;
    e.tcb = r.headers.get(TCB_WARNING);
    return e;
  }

  // 'wait': nothing to type in yet. 'gate': the proxy asks for its token. 'chat': the composer.
  function show(view) {
    const turns = el.thread.childElementCount > 0;
    el.gate.hidden = view !== 'gate';
    el.composer.hidden = view !== 'chat';
    el.home.hidden = view === 'chat' && turns;
    el.thread.hidden = !(view === 'chat' && turns);
    el.models.hidden = view !== 'chat';
    el.fresh.hidden = view !== 'chat';
  }

  function say(text, isError) {
    el.homeMsg.textContent = text;
    el.homeMsg.classList.toggle('err', Boolean(isError));
  }

  function stop(text) {
    show('wait');
    say(text, true);
    el.again.hidden = false;
  }

  // The pinned models, asked of the proxy: its answer opens the chat, or says what is missing.
  async function open() {
    show('wait');
    el.again.hidden = true;
    say('Asking x0ne-proxy for its pinned models.');
    let r;
    try {
      r = await ask(MODELS);
    } catch {
      return stop('x0ne-proxy does not answer on this address. Is it still running?');
    }
    if (!r.ok) {
      const e = await refusal(r);
      if (!(e.status === 401 && e.code === ASKS_TOKEN)) return stop(e.message);
      const tried = token !== '';
      token = '';
      show('gate');
      say(tried ? 'The proxy refused that token.' : '', tried);
      el.token.focus();
      return;
    }
    let ids = [];
    try {
      ids = (await r.json()).data.map((m) => String(m.id));
    } catch {
      ids = [];
    }
    if (ids.length === 0) return stop('x0ne-proxy named no pinned model.');
    const warning = r.headers.get('x0ne-warning');
    if (warning !== null) warn(warning);
    const chosen = el.model.value;
    el.model.replaceChildren(...ids.map((id) => make('option', '', id)));
    if (ids.includes(chosen)) el.model.value = chosen;
    say('');
    show('chat');
    el.input.focus();
  }

  // The proxy's stream of an answer: whole, refused, or an error. Its [DONE] and `x0ne_proxy`
  // follow the last check of the text; nothing is shown before the stream's end.
  async function read(r) {
    const reader = r.body.getReader();
    const decoder = new TextDecoder();
    const answer = { text: '', usage: null, proxy: null, finish: '' };
    let buffer = '';
    let whole = false;
    for (;;) {
      const { value, done } = await reader.read();
      buffer += decoder.decode(value, { stream: !done });
      for (let cut = buffer.indexOf('\n\n'); cut !== -1; cut = buffer.indexOf('\n\n')) {
        const event = buffer.slice(0, cut);
        buffer = buffer.slice(cut + 2);
        for (const line of event.split('\n')) {
          if (!line.startsWith('data: ')) continue;
          const data = line.slice(6);
          if (data === '[DONE]') {
            whole = true;
            continue;
          }
          const chunk = JSON.parse(data);
          if (chunk.error) {
            reader.cancel().catch(() => {});
            return { refused: String(chunk.error.message) };
          }
          const choice = chunk.choices && chunk.choices[0];
          if (choice && choice.delta && typeof choice.delta.content === 'string') {
            answer.text += choice.delta.content;
          }
          if (choice && choice.finish_reason) answer.finish = choice.finish_reason;
          if (chunk.x0ne_proxy) answer.proxy = chunk.x0ne_proxy;
          if (chunk.usage) answer.usage = chunk.usage;
        }
      }
      if (done) break;
    }
    if (!whole || !answer.proxy) throw new Error('cut short');
    return answer;
  }

  // The text as paragraphs, and what stands between two ``` fences as code. Text nodes only:
  // nothing of an answer is read as markup.
  function rich(text) {
    const box = make('div', 'card rich');
    text.split('```').forEach((part, i) => {
      if (i % 2 === 1) {
        const firstLine = part.indexOf('\n');
        box.append(make('pre', '', firstLine === -1 ? part : part.slice(firstLine + 1).replace(/\n$/, '')));
      } else if (part.trim() !== '') {
        box.append(make('p', '', part.trim()));
      }
    });
    if (!box.firstChild) box.append(make('p', '', ''));
    return box;
  }

  // Shows the tag of the proxy's warning (`x0ne-warning`, `x0ne_proxy.warning`) and gives the
  // foot's words for it.
  function warn(text) {
    const rehearsal = String(text).startsWith(REHEARSAL);
    (rehearsal ? el.rehearsal : el.dev).hidden = false;
    return rehearsal ? 'rehearsal keys' : 'development node';
  }

  // Every scalar of the proxy's `x0ne_proxy` object, under the name the API gives it.
  function rows(value, path, out) {
    if (value !== null && typeof value === 'object') {
      for (const [k, v] of Object.entries(value)) rows(v, path ? `${path}.${k}` : k, out);
    } else if (value !== null) {
      out.push([path, String(value)]);
    }
    return out;
  }

  // Intel's word against the platform in a row of what was verified, whatever field holds it:
  // an advisory it lists, or a status that is not UpToDate. So is a row a secret was struck out
  // of: what it said can no longer be told.
  function adverse(name, text) {
    return (
      /advisor/i.test(name) ||
      BEHIND.includes(text) ||
      (/status/i.test(name) && text !== 'UpToDate') ||
      `${name}${text}`.includes(STRUCK)
    );
  }

  function foot(answer) {
    const line = make('div', 'foot');
    line.append(make('span', 'foot-ok', 'sealed, verified by x0ne-proxy'));
    if (answer.usage) {
      const { prompt_tokens: p, completion_tokens: c } = answer.usage;
      line.append(make('span', '', `${p} + ${c} tokens, signed`));
    }
    // finish_reason is not signed: the proxy's README, "Unsigned fields".
    if (answer.finish === 'length') line.append(make('span', 'foot-warn', 'cut at the token limit (unsigned)'));
    const warning = answer.proxy && answer.proxy.warning;
    if (warning) line.append(make('span', 'foot-warn', warn(warning)));
    // `gateway_says` is the gateway's word on itself, which nothing signs: listed apart.
    const { gateway_says: unsigned, ...checked } = answer.proxy || {};
    const list = make('dl', 'card dl');
    line.append(details('what was verified', list, checked));
    const out = [line, list];
    if (unsigned !== undefined && unsigned !== null) {
      const said = make('dl', 'card dl');
      line.append(details('what the gateway says (unsigned)', said, { gateway_says: unsigned }));
      out.push(said);
    }
    // In sight, without a click: the warning of a key accepted without Intel's latest verdict
    // (the body's field, else the header), then what Intel names against the platform.
    const seen = [];
    const tcb = (checked.verified && checked.verified.tcb_warning) || answer.tcb;
    if (tcb) seen.push(make('p', 'foot foot-warn', String(tcb)));
    for (const [name, text] of rows(checked.verified || null, 'verified', [])) {
      if (adverse(name, text)) seen.push(make('p', 'foot foot-warn', `${name}: ${text}`));
    }
    out.splice(1, 0, ...seen);
    return out;
  }

  // Fills `list` with the scalars of `value` and closes it; the button it returns opens it.
  function details(label, list, value) {
    for (const [name, text] of rows(value, '', [])) {
      list.append(make('dt', '', name), make('dd', '', text));
    }
    list.hidden = true;
    const more = make('button', 'mini', label);
    more.type = 'button';
    more.setAttribute('aria-expanded', 'false');
    more.addEventListener('click', () => {
      list.hidden = !list.hidden;
      more.setAttribute('aria-expanded', String(!list.hidden));
    });
    return more;
  }

  function bottom() {
    el.scroll.scrollTop = el.scroll.scrollHeight;
  }

  function fit() {
    el.input.style.height = 'auto';
    el.input.style.height = `${Math.min(el.input.scrollHeight, 240)}px`;
  }

  function ready() {
    el.send.setAttribute('aria-disabled', String(busy || el.input.value.trim() === ''));
    el.fresh.disabled = busy;
    el.model.disabled = busy;
  }

  // The "send again" button of the last call that got no answer: one at a time, gone once
  // another call starts or the conversation is cleared.
  let pending = null;

  function forget() {
    if (pending) pending.remove();
    pending = null;
  }

  // The refused question this page put back in the composer, while it stands there untouched.
  let restored = null;

  // Takes it out again: its call was answered, or the conversation is cleared.
  function unrestore() {
    if (restored !== null && el.input.value === restored) {
      el.input.value = '';
      fit();
    }
    restored = null;
  }

  async function send() {
    const text = el.input.value.trim();
    if (busy || text === '' || el.composer.hidden) return;
    forget();
    restored = null;
    el.input.value = '';
    fit();
    const slot = make('div', 'a');
    const turn = make('li', 'turn');
    turn.append(make('p', 'q', text), slot);
    el.thread.append(turn);
    show('chat');
    // One random name per call: the proxy bills a call once, however often it is sent.
    await deliver(slot, el.model.value, [...messages, { role: 'user', content: text }], crypto.randomUUID());
  }

  // One sending of a call: its model, its messages and its Idempotency-Key, the same for
  // every sending. The model is the one chosen when the call was first sent.
  async function deliver(slot, model, asked, key) {
    busy = true;
    ready();
    slot.replaceChildren(make('p', 'card wait', 'With x0ne-proxy: the answer comes whole, once verified.'));
    bottom();
    try {
      let r;
      try {
        r = await ask(CHAT, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', 'Idempotency-Key': key },
          body: JSON.stringify({
            model,
            messages: asked,
            stream: true,
            stream_options: { include_usage: true },
            ...DECODING,
          }),
        });
      } catch {
        throw new Error("The connection to x0ne-proxy was lost. Whether this message left is in the proxy's log.");
      }
      if (!r.ok) throw await refusal(r);
      if (![VERIFIED, AT_THE_END].includes(r.headers.get('x0ne-proxy'))) {
        throw new Error('This answer does not say that x0ne-proxy verified it. It is not shown.');
      }
      const answer = await read(r).catch(() => {
        throw new Error('The answer did not arrive whole. It is not shown.');
      });
      if (answer.refused) throw new Error(answer.refused);
      answer.tcb = r.headers.get(TCB_WARNING);
      messages = [...asked, { role: 'assistant', content: answer.text }];
      slot.replaceChildren(rich(answer.text), ...foot(answer));
      unrestore();
    } catch (e) {
      const said = e instanceof Error ? e.message : 'The answer could not be read. It is not shown.';
      // The same call again: same messages, same Idempotency-Key, so it is billed once at most.
      const again = make('button', 'mini', 'send again');
      again.type = 'button';
      again.addEventListener('click', () => {
        if (busy || pending !== again) return;
        forget();
        deliver(slot, model, asked, key);
      });
      const shown = [make('p', 'card err', said)];
      // The question left for a node whose key was accepted with a warning: in sight here too.
      if (e && e.tcb) {
        shown.push(make('p', 'foot foot-warn', `The key this question was sealed to: ${e.tcb}`));
      }
      slot.replaceChildren(
        ...shown,
        make(
          'p',
          'foot',
          'Not part of the conversation. "send again" sends this call again under its Idempotency-Key: billed once at most. Written again below, it is a new call.',
        ),
        again,
      );
      pending = again;
      if (el.input.value === '') {
        el.input.value = asked[asked.length - 1].content;
        restored = el.input.value;
      }
      fit();
      // The proxy asks for its token again: it restarted with another one. A refusal the
      // gateway wrote is of the API key, which no form of this page changes.
      if (e && e.status === 401 && e.code === ASKS_TOKEN) {
        token = '';
        show('gate');
        say('The proxy asks for its local token.', true);
        el.token.focus();
      }
    } finally {
      busy = false;
      ready();
      bottom();
    }
  }

  el.gate.addEventListener('submit', (event) => {
    event.preventDefault();
    const given = el.token.value.trim();
    el.token.value = '';
    // An HTTP header carries nothing else, and the proxy compares it as such.
    if (!/^[\x21-\x7e]+$/.test(given)) {
      say('A token is printable ASCII, without a space.', true);
      return;
    }
    token = given;
    open();
  });
  el.again.addEventListener('click', open);
  el.composer.addEventListener('submit', (event) => {
    event.preventDefault();
    send();
  });
  el.input.addEventListener('input', () => {
    fit();
    ready();
  });
  el.input.addEventListener('keydown', (event) => {
    if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      send();
    }
  });
  el.fresh.addEventListener('click', () => {
    if (busy) return;
    forget();
    unrestore();
    messages = [];
    el.thread.replaceChildren();
    show('chat');
    el.input.focus();
  });
  // Night or day, for this page's life: the choice is not kept.
  el.theme.addEventListener('click', () => {
    const root = document.documentElement;
    const day = root.dataset.theme
      ? root.dataset.theme === 'light'
      : window.matchMedia('(prefers-color-scheme: light)').matches;
    root.dataset.theme = day ? 'dark' : 'light';
  });

  open();
})();
