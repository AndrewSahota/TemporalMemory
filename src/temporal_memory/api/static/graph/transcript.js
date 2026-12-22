// transcript.js — In-Context Message Transcript Drawer
// Intercepts clicks on message audit links (/api/messages/msg- or .msg-link)
// Opens slide-over drawer (#transcript-drawer) and loads /api/messages/${id}/context?window=5

(function () {
  'use strict';

  var drawer = document.getElementById('transcript-drawer');
  var scrim = document.getElementById('transcript-scrim');
  var closeBtn = document.getElementById('transcript-close');
  var fileHeader = document.getElementById('transcript-file');
  var rawLink = document.getElementById('transcript-raw-link');
  var metaEl = document.getElementById('transcript-meta');
  var bodyEl = document.getElementById('transcript-body');

  if (!drawer || !scrim) {
    return;
  }

  function escapeHtml(str) {
    if (str === null || str === undefined) return '';
    return String(str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  function formatTime(isoStr) {
    if (!isoStr) return '';
    try {
      var d = new Date(isoStr);
      if (isNaN(d.getTime())) return isoStr;
      return d.toISOString().replace('T', ' ').replace(/\.\d+Z$/, ' UTC').replace('Z', ' UTC');
    } catch (_) {
      return isoStr;
    }
  }

  function openDrawer(messageId) {
    drawer.hidden = false;
    drawer.setAttribute('aria-hidden', 'false');
    drawer.classList.add('open');

    scrim.hidden = false;
    scrim.classList.add('open');

    if (fileHeader) fileHeader.textContent = '...';
    if (rawLink) {
      rawLink.href = '/api/messages/' + encodeURIComponent(messageId) + '/context?window=5';
    }
    if (metaEl) {
      metaEl.innerHTML = '<span class="mono muted">AUDITING MSG ID: ' + escapeHtml(messageId) + '</span>';
    }
    if (bodyEl) {
      bodyEl.innerHTML = '<div class="transcript-loading mono">LOADING CONVERSATION CONTEXT...</div>';
    }

    loadContext(messageId);
  }

  function closeDrawer() {
    drawer.classList.remove('open');
    drawer.setAttribute('aria-hidden', 'true');
    drawer.hidden = true;

    scrim.classList.remove('open');
    scrim.hidden = true;
  }

  function loadContext(messageId) {
    var url = '/api/messages/' + encodeURIComponent(messageId) + '/context?window=5';
    var controller = (typeof AbortController === 'function') ? new AbortController() : null;
    var timer = controller ? setTimeout(function () { controller.abort(); }, 8000) : null;

    fetch(url, { signal: controller ? controller.signal : undefined })
      .then(function (res) {
        if (timer) clearTimeout(timer);
        if (!res.ok) {
          throw new Error('HTTP ' + res.status + ' (' + res.statusText + ')');
        }
        return res.json();
      })
      .then(function (data) {
        renderContext(messageId, data);
      })
      .catch(function (err) {
        if (timer) clearTimeout(timer);
        if (bodyEl) {
          var errMsg = err.name === 'AbortError' ? 'Request timed out after 8 seconds.' : (err.message || String(err));
          bodyEl.innerHTML = '<div class="transcript-error mono">' +
            '<p class="warning">FAILED TO LOAD MESSAGE CONTEXT</p>' +
            '<p class="muted">' + escapeHtml(errMsg) + '</p>' +
            '<p><a class="raw-link mono" href="/api/messages/' + encodeURIComponent(messageId) + '" target="_blank" rel="noopener">TRY DIRECT MESSAGE ENDPOINT &nearr;</a></p>' +
            '</div>';
        }
      });
  }

  function renderContext(messageId, data) {
    if (!data) {
      if (bodyEl) bodyEl.innerHTML = '<p class="mono muted">No context returned.</p>';
      return;
    }

    if (fileHeader) {
      fileHeader.textContent = data.file_name || 'CONVERSATION ' + (data.conversation_id || '');
    }

    if (metaEl) {
      var metaParts = [];
      if (data.file_name) metaParts.push('FILE: ' + escapeHtml(data.file_name));
      if (data.conversation_id) metaParts.push('CONV: ' + escapeHtml(data.conversation_id));
      if (typeof data.total_conversation_messages === 'number') {
        metaParts.push('TOTAL MSGS: ' + data.total_conversation_messages);
      }
      metaParts.push('WINDOW: \u00B1' + (data.window || 5));
      metaEl.innerHTML = metaParts.map(function (p) {
        return '<span class="meta-item">' + p + '</span>';
      }).join(' &middot; ');
    }

    var messages = data.messages || [];
    if (!messages.length) {
      if (bodyEl) bodyEl.innerHTML = '<p class="mono muted empty-state">No messages in context window.</p>';
      return;
    }

    var html = '<div class="transcript-stream">';
    for (var i = 0; i < messages.length; i++) {
      var m = messages[i];
      var isFocal = Boolean(m.is_focal || m.id === messageId);
      var focalClass = isFocal ? ' focal' : '';
      var sender = m.sender || (m.is_system ? 'system' : 'unknown');
      var sentAt = formatTime(m.sent_at);

      html += '<article class="transcript-msg' + focalClass + '" data-msg-id="' + escapeHtml(m.id) + '">';
      html += '  <div class="transcript-msg-head">';
      html += '    <span class="transcript-msg-sender mono' + (isFocal ? ' focal-sender' : '') + '">' + escapeHtml(sender) + '</span>';
      if (sentAt) {
        html += '    <time class="transcript-msg-time mono">' + escapeHtml(sentAt) + '</time>';
      }
      if (isFocal) {
        html += '    <span class="focal-badge mono">&#9679; CITED MESSAGE</span>';
      }
      html += '  </div>';
      html += '  <div class="transcript-msg-text">' + escapeHtml(m.text || '') + '</div>';
      html += '</article>';
    }
    html += '</div>';

    if (bodyEl) {
      bodyEl.innerHTML = html;
      // Scroll focal message into view
      var focalEl = bodyEl.querySelector('.transcript-msg.focal');
      if (focalEl) {
        focalEl.scrollIntoView({ behavior: 'smooth', block: 'center' });
      }
    }
  }

  // Intercept click on document body
  document.body.addEventListener('click', function (e) {
    var target = e.target;
    var anchor = target.closest('a');
    if (!anchor) return;

    // Preserve new-tab or modified clicks
    if (e.ctrlKey || e.metaKey || e.shiftKey || e.altKey || e.button === 1) {
      return;
    }

    var href = anchor.getAttribute('href') || '';
    var isMsgLink = anchor.classList.contains('msg-link') ||
      href.indexOf('/api/messages/msg-') !== -1 ||
      /\/api\/messages\/[^/?#]+/.test(href);

    if (!isMsgLink) return;

    var match = href.match(/\/api\/messages\/([^/?#]+)/);
    var messageId = null;
    if (match && match[1]) {
      messageId = match[1];
    } else if (anchor.dataset && anchor.dataset.msgId) {
      messageId = anchor.dataset.msgId;
    }

    if (!messageId) return;

    e.preventDefault();
    openDrawer(messageId);
  });

  if (closeBtn) {
    closeBtn.addEventListener('click', function (e) {
      e.preventDefault();
      closeDrawer();
    });
  }

  if (scrim) {
    scrim.addEventListener('click', function () {
      closeDrawer();
    });
  }

  document.addEventListener('keydown', function (e) {
    if (e.key === 'Escape' && drawer.classList.contains('open')) {
      closeDrawer();
    }
  });
})();
