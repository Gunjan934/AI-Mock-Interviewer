/* Career Guidance Chatbot — vanilla JavaScript, no framework. */
(function () {
  'use strict';

  var root = document.querySelector('.cg');
  if (!root) { return; }

  var csrfMeta = document.querySelector('meta[name="csrf-token"]');
  var csrf = csrfMeta ? csrfMeta.getAttribute('content') : '';
  var base = '/career-guidance';

  var scrim = document.getElementById('cgScrim');
  var drawerToggle = document.getElementById('cgDrawerToggle');
  var chat = document.getElementById('cgChat');
  var input = document.getElementById('cgInput');
  var form = document.getElementById('cgComposer');
  var sendBtn = document.getElementById('cgSend');
  var loading = document.getElementById('cgLoading');
  var errorBox = document.getElementById('cgError');
  var list = document.getElementById('cgConversationList');
  var newChatBtn = document.getElementById('cgNewChat');

  var STARTER_PROMPTS = [
    'Explore career paths based on my skills',
    'Analyze my resume and identify skill gaps',
    'Create a personalized learning roadmap'
  ];

  // Static, trusted SVG markup (never derived from user or model text).
  var COMPASS_SVG = '<svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="8.5"/><path d="M12 4.5v2.5M12 17.5v2.5M4.5 12h2.5M16.5 12h2.5M12 8l-3.5 4 3.5 4 3.5-4z"/></svg>';

  var activeId = root.getAttribute('data-active') || null;
  var busy = false;
  var lastMessage = null;

  /* ------------------------------------------------------------------ API */

  function api(path, options) {
    options = options || {};
    var headers = Object.assign({ 'X-CSRFToken': csrf }, options.headers || {});
    if (options.body && typeof options.body !== 'string') {
      headers['Content-Type'] = 'application/json';
      options.body = JSON.stringify(options.body);
    }
    options.headers = headers;
    options.credentials = 'same-origin';
    return fetch(path, options).then(function (response) {
      return response.json().catch(function () { return null; }).then(function (data) {
        if (!data || typeof data !== 'object' || !response.ok || data.ok === false) {
          var message = (data && data.error && data.error.message) ||
            ('Request failed (' + response.status + ')');
          var err = new Error(message);
          err.code = (data && data.error && data.error.code) || response.status;
          throw err;
        }
        return data;
      });
    });
  }

  /* ------------------------------------------------------------- Rendering */

  function appendInline(el, text) {
    var re = /`([^`\n]*)`|\*\*([^*\n]+)\*\*|\*([^*\n]+)\*|\[([^\]]*)\]\(([^)\s]+)\)/g;
    var last = 0;
    var m;
    function pushText(value) {
      if (value) { el.appendChild(document.createTextNode(value)); }
    }
    while ((m = re.exec(text)) !== null) {
      pushText(text.slice(last, m.index));
      if (m[1] !== undefined) {
        var code = document.createElement('code');
        code.textContent = m[1];
        el.appendChild(code);
      } else if (m[2] !== undefined) {
        var strong = document.createElement('strong');
        strong.textContent = m[2];
        el.appendChild(strong);
      } else if (m[3] !== undefined) {
        var em = document.createElement('em');
        em.textContent = m[3];
        el.appendChild(em);
      } else {
        var linkText = m[4];
        var href = m[5];
        if (/^https?:|^mailto:/i.test(href)) {
          var a = document.createElement('a');
          a.href = href;
          a.textContent = linkText;
          el.appendChild(a);
        } else {
          pushText(linkText);
        }
      }
      last = re.lastIndex;
    }
    pushText(text.slice(last));
  }

  function createMarkdownNodes(text) {
    var frag = document.createDocumentFragment();
    var lines = String(text == null ? '' : text).split('\n');
    var i = 0;

    function flushParagraph(buffer) {
      if (!buffer.length) { return; }
      var p = document.createElement('p');
      appendInline(p, buffer.join(' '));
      frag.appendChild(p);
    }

    while (i < lines.length) {
      var raw = lines[i];
      var line = raw.trim();

      // Fenced code block
      if (line.indexOf('```') === 0) {
        var close = -1;
        for (var j = i + 1; j < lines.length; j++) {
          if (lines[j].trim().indexOf('```') === 0) { close = j; break; }
        }
        var codeLines = close === -1 ? lines.slice(i + 1) : lines.slice(i + 1, close);
        var pre = document.createElement('pre');
        var preCode = document.createElement('code');
        preCode.textContent = codeLines.join('\n');
        pre.appendChild(preCode);
        frag.appendChild(pre);
        i = close === -1 ? lines.length : close + 1;
        continue;
      }

      // Heading
      var h = /^(#{1,6})\s+(.*)$/.exec(line);
      if (h) {
        var heading = document.createElement(h[1].length <= 2 ? 'h3' : 'h4');
        appendInline(heading, h[2]);
        frag.appendChild(heading);
        i += 1;
        continue;
      }

      // Lists (consecutive items grouped into one list element)
      var listRe = /^(?:[-*+]|(\d+)\.)\s+(.*)$/;
      var listMatch = listRe.exec(line);
      if (listMatch) {
        var items = [];
        while (i < lines.length) {
          var m2 = listRe.exec(lines[i].trim());
          if (!m2) { break; }
          items.push(m2[2]);
          i += 1;
        }
        var listEl = document.createElement(listMatch[1] ? 'ol' : 'ul');
        items.forEach(function (itemText) {
          var li = document.createElement('li');
          appendInline(li, itemText);
          listEl.appendChild(li);
        });
        frag.appendChild(listEl);
        continue;
      }

      // Horizontal rule
      if (/^([-*_])(\s*\1){2,}\s*$/.test(line)) {
        frag.appendChild(document.createElement('hr'));
        i += 1;
        continue;
      }

      // Indented code block
      if (raw.indexOf('    ') === 0 || raw.indexOf('\t') === 0) {
        var codeLines2 = [];
        while (i < lines.length && (lines[i].indexOf('    ') === 0 || lines[i].indexOf('\t') === 0)) {
          codeLines2.push(lines[i].replace(/^\t/, '').replace(/^ {4}/, ''));
          i += 1;
        }
        var pre2 = document.createElement('pre');
        var preCode2 = document.createElement('code');
        preCode2.textContent = codeLines2.join('\n');
        pre2.appendChild(preCode2);
        frag.appendChild(pre2);
        continue;
      }

      // Blank line
      if (!line) { i += 1; continue; }

      // Paragraph (collect until a blank or a structural line)
      var para = [];
      while (i < lines.length) {
        var cur = lines[i];
        var t = cur.trim();
        if (!t) { break; }
        if (/^```/.test(t) || /^#{1,6}\s/.test(t) || /^[-*+]\s/.test(t) ||
            /^(\d+)\.\s/.test(t) || /^([-*_])(\s*\1){2,}\s*$/.test(t) ||
            cur.indexOf('    ') === 0 || cur.indexOf('\t') === 0) { break; }
        para.push(cur);
        i += 1;
      }
      flushParagraph(para);
    }
    return frag;
  }

  function addMessage(role, text, createdAt) {
    var welcome = document.getElementById('cgWelcome');
    if (welcome) { welcome.remove(); }
    var row = document.createElement('div');
    row.className = 'cg-message cg-message--' + role;
    var bubble = document.createElement('div');
    bubble.className = 'cg-bubble';
    bubble.appendChild(createMarkdownNodes(text));
    var time = document.createElement('span');
    time.className = 'cg-time';
    if (createdAt) {
      var stamp = formatTime(createdAt);
      if (stamp) { time.textContent = stamp; bubble.appendChild(time); }
    }
    row.appendChild(bubble);
    chat.appendChild(row);
    scrollToBottom();
  }

  function renderMessages(messages) {
    chat.textContent = '';
    (messages || []).forEach(function (message) {
      if (message && message.role && message.content) {
        addMessage(message.role, message.content, message.created_at);
      }
    });
    if (!messages || !messages.length) { showWelcome(); }
  }

  function showWelcome() {
    chat.textContent = '';
    var welcome = document.createElement('div');
    welcome.className = 'cg-welcome';
    welcome.id = 'cgWelcome';
    var icon = document.createElement('div');
    icon.className = 'cg-welcome-icon';
    icon.setAttribute('aria-hidden', 'true');
    icon.innerHTML = COMPASS_SVG;
    var heading = document.createElement('h1');
    heading.textContent = 'Build a clearer career direction.';
    var subtitle = document.createElement('p');
    subtitle.className = 'cg-welcome-text';
    subtitle.textContent = 'Explore your strengths, discover opportunities, and plan your next steps.';
    var starters = document.createElement('div');
    starters.className = 'cg-starters';
    STARTER_PROMPTS.forEach(function (text) {
      var button = document.createElement('button');
      button.type = 'button';
      button.className = 'cg-starter';
      button.setAttribute('data-message', text);
      button.textContent = text;
      starters.appendChild(button);
    });
    welcome.appendChild(icon);
    welcome.appendChild(heading);
    welcome.appendChild(subtitle);
    welcome.appendChild(starters);
    chat.appendChild(welcome);
    scrollToBottom();
  }

  function renderList(conversations) {
    list.textContent = '';
    (conversations || []).forEach(function (item) {
      var row = document.createElement('div');
      row.className = 'cg-conversation' + (Number(item.id) === Number(activeId) ? ' active' : '');
      row.setAttribute('data-id', item.id);
      var open = document.createElement('button');
      open.type = 'button';
      open.className = 'cg-conversation-open';
      open.setAttribute('data-id', item.id);
      var title = document.createElement('span');
      title.className = 'cg-conversation-title';
      title.textContent = item.title || 'New conversation';
      var meta = document.createElement('span');
      meta.className = 'cg-conversation-meta';
      meta.textContent = (item.updated_at || '').slice(0, 10);
      open.appendChild(title);
      open.appendChild(meta);
      var del = document.createElement('button');
      del.type = 'button';
      del.className = 'cg-conversation-delete';
      del.setAttribute('data-id', item.id);
      del.setAttribute('aria-label', 'Delete conversation');
      del.setAttribute('title', 'Delete conversation');
      del.textContent = '×';
      row.appendChild(open);
      row.appendChild(del);
      list.appendChild(row);
    });
  }

  function refreshList() {
    return api(base + '/conversations')
      .then(function (data) { renderList(data.conversations); })
      .catch(function () { /* list refresh is non-critical */ });
  }

  /* ---------------------------------------------------------- Navigation */

  function setActive(id) {
    activeId = id ? Number(id) : null;
    root.setAttribute('data-active', activeId || '');
    updateUrl();
    refreshList();
  }

  function updateUrl() {
    if (window.history && window.history.replaceState) {
      try {
        window.history.replaceState(
          {}, '', activeId ? base + '/?c=' + activeId : base + '/'
        );
      } catch (e) { /* ignore sandboxed history */ }
    }
  }

  function openConversation(id) {
    if (busy || !id) { return; }
    clearError();
    api(base + '/conversations/' + id).then(function (data) {
      setActive(id);
      renderMessages(data.conversation && data.conversation.messages);
      scrollToBottom();
    }).catch(function (err) { setError(err.message); });
  }

  function newConversation() {
    if (busy) { return; }
    clearError();
    api(base + '/conversations', { method: 'POST' }).then(function (data) {
      setActive(data.conversation.id);
      showWelcome();
      input.focus();
    }).catch(function (err) { setError(err.message); });
  }

  function deleteConversation(id) {
    if (busy || !id) { return; }
    if (!window.confirm('Delete this conversation? This cannot be undone.')) { return; }
    api(base + '/conversations/' + id, { method: 'DELETE' })
      .then(function () {
        var wasActive = Number(id) === Number(activeId);
        if (wasActive) {
          activeId = null;
          root.setAttribute('data-active', '');
          showWelcome();
          scrollToBottom();
          lastMessage = null;
        }
        refreshList();
        updateUrl();
      })
      .catch(function (err) { setError(err.message); });
  }

  /* ------------------------------------------------------------- Messaging */

  function retryLast() {
    if (busy || !lastMessage) { return; }
    sendMessage(lastMessage);
  }

  function sendMessage(text) {
    if (busy) { return; }
    var content = (typeof text === 'string' ? text : (input.value || '')).trim();
    if (!content) {
      setError('Please enter a message before sending.');
      return;
    }
    clearError();
    setBusy(true);
    lastMessage = content;

    function ensureConversation() {
      if (activeId) { return Promise.resolve(activeId); }
      return api(base + '/conversations', { method: 'POST' }).then(function (data) {
        setActive(data.conversation.id);
        return data.conversation.id;
      });
    }

    ensureConversation()
      .then(function (id) {
        if (!activeId) {
          activeId = id;
          root.setAttribute('data-active', id);
        }
        addMessage('user', content, new Date().toISOString());
        input.value = '';
        return api(base + '/conversations/' + id + '/messages', {
          method: 'POST',
          body: { content: content }
        });
      })
      .then(function (data) {
        setBusy(false);
        lastMessage = null;
        if (!data || !data.assistant_message) {
          setError('The advisor returned an empty reply.', retryLast);
          return;
        }
        addMessage('assistant', data.assistant_message.content, data.assistant_message.created_at);
        setActive(activeId);
        input.focus();
        scrollToBottom();
      })
      .catch(function (err) {
        setBusy(false);
        setError(err.message || 'Something went wrong.', retryLast);
        refreshList();
      });
  }

  /* ------------------------------------------------------------- UI states */

  function setBusy(state) {
    busy = state;
    sendBtn.disabled = state;
    input.disabled = state;
    loading.hidden = !state;
  }

  function setError(message, retryFn) {
    while (errorBox.firstChild) { errorBox.removeChild(errorBox.firstChild); }
    var text = document.createTextNode(message || 'Something went wrong.');
    errorBox.appendChild(text);
    if (retryFn) {
      var button = document.createElement('button');
      button.type = 'button';
      button.className = 'cg-error-retry';
      button.textContent = 'Try again';
      button.addEventListener('click', function (event) {
        event.preventDefault();
        clearError();
        retryFn();
      });
      errorBox.appendChild(button);
    }
    errorBox.hidden = false;
  }

  function clearError() { errorBox.hidden = true; errorBox.textContent = ''; }

  function formatTime(iso) {
    try {
      var d = new Date(iso);
      if (isNaN(d.getTime())) { return ''; }
      return d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
    } catch (e) { return ''; }
  }

  function scrollToBottom() { chat.scrollTop = chat.scrollHeight; }

  function openDrawer() {
    document.body.classList.add('cg-drawer-open');
    if (drawerToggle) { drawerToggle.setAttribute('aria-expanded', 'true'); }
  }

  function closeDrawer() {
    document.body.classList.remove('cg-drawer-open');
    if (drawerToggle) { drawerToggle.setAttribute('aria-expanded', 'false'); }
  }

  /* ---------------------------------------------------------------- Events */

  form.addEventListener('submit', function (event) {
    event.preventDefault();
    sendMessage();
  });

  input.addEventListener('keydown', function (event) {
    if (event.isComposing) { return; }
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault();
      sendMessage();
    }
  });

  newChatBtn.addEventListener('click', function (event) {
    event.preventDefault();
    newConversation();
  });

  drawerToggle.addEventListener('click', function () { openDrawer(); });
  scrim.addEventListener('click', function () { closeDrawer(); });

  list.addEventListener('click', function (event) {
    var target = event.target;
    if (!target || !target.closest) { return; }
    var del = target.closest('.cg-conversation-delete');
    if (del) {
      deleteConversation(Number(del.getAttribute('data-id')));
      return;
    }
    var open = target.closest('.cg-conversation-open');
    if (open) { openConversation(Number(open.getAttribute('data-id'))); }
  });

  chat.addEventListener('click', function (event) {
    var starter = event.target.closest('.cg-starter');
    if (starter) { sendMessage(starter.getAttribute('data-message')); }
  });

  /* ----------------------------------------------------------------- Init */

  function init() {
    clearError();
    if (activeId) {
      api(base + '/conversations/' + activeId).then(function (data) {
        setActive(activeId);
        renderMessages(data.conversation && data.conversation.messages);
        scrollToBottom();
      }).catch(function (err) { setError(err.message); });
    } else if (!document.getElementById('cgWelcome')) {
      showWelcome();
    }
    refreshList();
    updateUrl();
  }

  init();
})();
