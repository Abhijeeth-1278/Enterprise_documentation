/* ============================================================
   Enterprise Doc Q&A Assistant — Client Application
   ============================================================ */
(function () {
  'use strict';

  // ---- DOM References ----
  const $ = (sel, ctx = document) => ctx.querySelector(sel);
  const $$ = (sel, ctx = document) => [...ctx.querySelectorAll(sel)];

  const tabBtns        = $$('.tab-btn');
  const tabPanels      = $$('.tab-panel');
  const uploadArea     = $('#upload-area');
  const fileInput      = $('#file-input');
  const folderInput    = $('#folder-input');
  const btnBrowseFiles = $('#btn-browse-files');
  const btnBrowseFolder= $('#btn-browse-folder');
  const uploadProgress = $('#upload-progress');
  const progressBarFill = $('#progress-bar-fill');
  const progressPct    = $('#progress-pct');
  const docList        = $('#doc-list');
  const emptyDocs      = $('#empty-docs');
  const statFiles      = $('#stat-files');
  const statChunks     = $('#stat-chunks');
  const btnClearDocs   = $('#btn-clear-docs');
  const questionInput  = $('#question-input');
  const btnAsk         = $('#btn-ask');
  const askSpinner     = $('#ask-spinner');
  const answerCard     = $('#answer-card');
  const answerBody     = $('#answer-body');
  const confidenceBadge= $('#confidence-badge');
  const confidenceDot  = $('#confidence-dot');
  const confidenceText = $('#confidence-text');
  const conflictBanner = $('#conflict-banner');
  const conflictText   = $('#conflict-text');
  const citationsSection = $('#citations-section');
  const citationsList  = $('#citations-list');
  const citationCount  = $('#citation-count');
  const historyList    = $('#history-list');
  const emptyHistory   = $('#empty-history');
  const btnClearHistory= $('#btn-clear-history');
  const btnEvaluate    = $('#btn-evaluate');
  const evalSpinner    = $('#eval-spinner');
  const evalResults    = $('#eval-results');
  const metricsGrid    = $('#metrics-grid');
  const evalQuestions  = $('#eval-questions');
  const emptyEval      = $('#empty-eval');
  const statusDot      = $('#status-dot');
  const statusText     = $('#status-text');
  const toastContainer = $('#toast-container');

  // Conversation history for multi-turn Q&A
  let chatHistory = [];

  // ---- Tab Switching ----
  function switchTab(tabName) {
    tabBtns.forEach(btn => {
      const active = btn.dataset.tab === tabName;
      btn.classList.toggle('active', active);
      btn.setAttribute('aria-selected', active);
    });
    tabPanels.forEach(panel => {
      const active = panel.id === `panel-${tabName}`;
      panel.classList.toggle('active', active);
      panel.hidden = !active;
    });
  }

  tabBtns.forEach(btn => {
    btn.addEventListener('click', () => switchTab(btn.dataset.tab));
  });

  // ---- Toast Notifications ----
  function showToast(message, type = 'info', duration = 4000) {
    if (!toastContainer) return;
    const toast = document.createElement('div');
    toast.className = `toast ${type}`;
    toast.textContent = message;
    toastContainer.appendChild(toast);
    setTimeout(() => {
      toast.classList.add('removing');
      toast.addEventListener('animationend', () => toast.remove());
    }, duration);
  }

  // ---- Health Check ----
  async function checkHealth() {
    try {
      const res = await fetch('/health');
      if (res.ok) {
        const data = await res.json();
        statusDot.className = 'status-dot online';
        statusText.textContent = data.collection_chunks ? `Online (${data.collection_chunks} chunks)` : 'Online';
      } else {
        throw new Error();
      }
    } catch {
      statusDot.className = 'status-dot offline';
      statusText.textContent = 'Offline';
    }
  }

  // ---- File & Folder Upload ----
  if (btnBrowseFiles && fileInput) {
    btnBrowseFiles.addEventListener('click', (e) => { e.stopPropagation(); fileInput.click(); });
  }
  if (btnBrowseFolder && folderInput) {
    btnBrowseFolder.addEventListener('click', (e) => { e.stopPropagation(); folderInput.click(); });
  }

  if (uploadArea && fileInput) {
    uploadArea.addEventListener('click', () => fileInput.click());
    uploadArea.addEventListener('keydown', e => {
      if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); fileInput.click(); }
    });

    // Drag & Drop (supports both individual files and entire directories)
    ['dragenter', 'dragover'].forEach(evt => {
      uploadArea.addEventListener(evt, e => { e.preventDefault(); uploadArea.classList.add('drag-over'); });
    });
    ['dragleave'].forEach(evt => {
      uploadArea.addEventListener(evt, e => { e.preventDefault(); uploadArea.classList.remove('drag-over'); });
    });
    uploadArea.addEventListener('drop', async e => {
      e.preventDefault();
      uploadArea.classList.remove('drag-over');

      const items = e.dataTransfer.items;
      if (items && items.length > 0) {
        const filesList = [];
        const queue = [];

        for (let i = 0; i < items.length; i++) {
          const entry = items[i].webkitGetAsEntry ? items[i].webkitGetAsEntry() : null;
          if (entry) {
            queue.push(traverseFileTree(entry));
          } else {
            const f = items[i].getAsFile();
            if (f) filesList.push(f);
          }
        }

        const nestedFiles = await Promise.all(queue);
        const allFiles = filesList.concat(...nestedFiles);
        if (allFiles.length) uploadFiles(allFiles);
      } else if (e.dataTransfer.files.length) {
        uploadFiles(e.dataTransfer.files);
      }
    });

    fileInput.addEventListener('change', () => {
      if (fileInput.files.length) uploadFiles(fileInput.files);
    });

    if (folderInput) {
      folderInput.addEventListener('change', () => {
        if (folderInput.files.length) {
          showToast(`Scanning folder (${folderInput.files.length} files found)...`, 'info', 2500);
          uploadFiles(folderInput.files);
        }
      });
    }
  }

  async function traverseFileTree(item) {
    if (item.isFile) {
      return new Promise(resolve => {
        item.file(file => resolve([file]), () => resolve([]));
      });
    } else if (item.isDirectory) {
      const dirReader = item.createReader();
      return new Promise(resolve => {
        dirReader.readEntries(async entries => {
          const entryPromises = entries.map(traverseFileTree);
          const results = await Promise.all(entryPromises);
          resolve(results.flat());
        }, () => resolve([]));
      });
    }
    return [];
  }

  async function uploadFiles(files) {
    const formData = new FormData();
    const allowed = ['.pdf', '.html', '.htm', '.md', '.markdown', '.txt'];
    let count = 0;

    for (const file of files) {
      const ext = '.' + file.name.split('.').pop().toLowerCase();
      if (allowed.includes(ext)) {
        formData.append('files', file);
        count++;
      }
    }

    if (count === 0) {
      showToast('No supported files selected. Supported: PDF, HTML, MD, or TXT.', 'error');
      return;
    }

    // Show progress
    uploadProgress.classList.remove('hidden');
    progressBarFill.style.width = '0%';
    progressPct.textContent = '0%';

    let pct = 0;
    const interval = setInterval(() => {
      pct = Math.min(pct + Math.random() * 20, 85);
      progressBarFill.style.width = `${pct}%`;
      progressPct.textContent = `${Math.round(pct)}%`;
    }, 250);

    try {
      const res = await fetch('/upload', { method: 'POST', body: formData });
      clearInterval(interval);

      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || err.error || 'Upload failed');
      }

      progressBarFill.style.width = '100%';
      progressPct.textContent = '100%';

      const data = await res.json();
      showToast(`Successfully processed and indexed ${count} file(s)!`, 'success');
      loadDocuments();
      checkHealth();

      setTimeout(() => uploadProgress.classList.add('hidden'), 1200);
    } catch (err) {
      clearInterval(interval);
      uploadProgress.classList.add('hidden');
      showToast(`Upload error: ${err.message}`, 'error');
    }

    fileInput.value = '';
  }

  // ---- Load Documents ----
  async function loadDocuments() {
    try {
      const res = await fetch('/documents');
      if (!res.ok) throw new Error('Failed to load documents');
      const data = await res.json();

      const docs = data.documents || data.source_files || [];
      const totalChunks = data.total_chunks || 0;

      statFiles.textContent = docs.length;
      statChunks.textContent = totalChunks;

      if (docs.length === 0) {
        docList.innerHTML = '';
        docList.appendChild(emptyDocs);
        emptyDocs.classList.remove('hidden');
        return;
      }

      emptyDocs.classList.add('hidden');
      docList.innerHTML = '';

      docs.forEach(doc => {
        const name = typeof doc === 'string' ? doc : (doc.name || doc.filename || 'Unknown');
        const ext = name.split('.').pop().toLowerCase();
        const iconClass = ['pdf','html','htm'].includes(ext) ? ext :
                          ['md','markdown'].includes(ext) ? 'md' :
                          ext === 'txt' ? 'txt' : 'default';

        const item = document.createElement('div');
        item.className = 'doc-item';
        item.innerHTML = `
          <div class="doc-icon ${iconClass}" aria-hidden="true">${ext.toUpperCase().slice(0,4)}</div>
          <div>
            <div class="doc-name">${escapeHtml(name)}</div>
            ${doc.chunks ? `<div class="doc-meta">${doc.chunks} chunks</div>` : ''}
          </div>
        `;
        docList.appendChild(item);
      });
    } catch (err) {
      console.error('Load docs error:', err);
    }
  }

  // ---- Clear Documents ----
  btnClearDocs.addEventListener('click', async () => {
    if (!confirm('Clear all indexed documents from the vector database?')) return;

    try {
      const res = await fetch('/documents', { method: 'DELETE' });
      if (!res.ok) throw new Error('Failed to clear documents');
      showToast('All documents cleared.', 'info');
      loadDocuments();
      checkHealth();
    } catch (err) {
      showToast(`Error: ${err.message}`, 'error');
    }
  });

  // ---- Ask Question ----
  btnAsk.addEventListener('click', askQuestion);
  questionInput.addEventListener('keydown', e => {
    if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); askQuestion(); }
  });

  async function askQuestion(overrideQuery) {
    const question = (typeof overrideQuery === 'string' ? overrideQuery : questionInput.value).trim();
    if (!question) {
      showToast('Please enter a question.', 'error');
      questionInput.focus();
      return;
    }

    if (typeof overrideQuery === 'string') {
      questionInput.value = overrideQuery;
    }

    // Loading state
    btnAsk.disabled = true;
    askSpinner.classList.remove('hidden');
    const btnText = $('.btn-text', btnAsk);
    if (btnText) btnText.textContent = '';
    answerCard.classList.add('hidden');

    try {
      const res = await fetch('/ask', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          question: question,
          history: chatHistory,
          top_k: 5
        }),
      });

      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || err.error || 'Failed to retrieve answer');
      }

      const data = await res.json();
      renderAnswer(data);
      addToHistory(question);

      // Keep turn history bounded
      chatHistory.push({ role: 'user', content: question });
      chatHistory.push({ role: 'assistant', content: data.answer });
      if (chatHistory.length > 20) chatHistory = chatHistory.slice(-20);

      questionInput.value = '';
    } catch (err) {
      showToast(`Error: ${err.message}`, 'error');
    } finally {
      btnAsk.disabled = false;
      askSpinner.classList.add('hidden');
      if (btnText) btnText.textContent = 'Ask';
    }
  }

  // ---- Render Answer ----
  function renderAnswer(data) {
    answerCard.classList.remove('hidden');

    // Answer body
    const answer = data.answer || data.response || 'No answer available.';
    let answerHtml = formatMarkdown(answer);

    // Follow-up suggestions if available
    const followups = data.suggested_followups || [];
    if (followups.length > 0) {
      answerHtml += `
        <div class="followups-wrapper">
          <div class="followups-title">Suggested Follow-up Questions:</div>
          <div class="followup-chips">
            ${followups.map(f => `<button class="followup-chip" data-q="${escapeHtml(f)}">${escapeHtml(f)} &rarr;</button>`).join('')}
          </div>
        </div>
      `;
    }

    answerBody.innerHTML = answerHtml;

    // Attach click handlers to follow-up chips
    $$('.followup-chip', answerBody).forEach(chip => {
      chip.addEventListener('click', () => {
        const q = chip.dataset.q;
        if (q) askQuestion(q);
      });
    });

    // Confidence
    const confidence = (data.confidence || 'medium').toLowerCase();
    const confLabel = confidence.charAt(0).toUpperCase() + confidence.slice(1);
    confidenceBadge.className = `confidence-badge ${confidence}`;
    confidenceText.textContent = `${confLabel} Confidence`;

    // Conflict
    const hasConflict = data.conflict_detected || data.has_conflict || false;
    const conflictMsg = data.conflict_details || data.conflict_message || 'Conflicting information detected across sources.';
    if (hasConflict) {
      conflictBanner.classList.remove('hidden');
      conflictText.textContent = conflictMsg;
    } else {
      conflictBanner.classList.add('hidden');
    }

    // Citations
    const citations = data.citations || data.sources || [];
    citationCount.textContent = citations.length;

    if (citations.length === 0) {
      citationsSection.classList.add('hidden');
    } else {
      citationsSection.classList.remove('hidden');
      citationsList.innerHTML = '';

      citations.forEach((cit, i) => {
        const source = cit.source || cit.file || cit.document || `Source ${i + 1}`;
        const section = cit.section || cit.page || cit.chunk_id || '';
        const excerpt = cit.excerpt || cit.text || cit.content || '';

        const card = document.createElement('div');
        card.className = 'citation-card';
        card.innerHTML = `
          <button class="citation-header" aria-expanded="false" aria-label="Toggle citation from ${escapeHtml(source)}">
            <span class="citation-source">
              <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
                <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>
                <polyline points="14 2 14 8 20 8"/>
              </svg>
              ${escapeHtml(source)}
            </span>
            ${section ? `<span class="citation-section">${escapeHtml(String(section))}</span>` : ''}
            <svg class="citation-chevron" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
              <polyline points="6 9 12 15 18 9"/>
            </svg>
          </button>
          <div class="citation-excerpt">${escapeHtml(excerpt)}</div>
        `;

        const headerBtn = card.querySelector('.citation-header');
        headerBtn.addEventListener('click', () => {
          const isOpen = card.classList.toggle('open');
          headerBtn.setAttribute('aria-expanded', isOpen);
        });

        citationsList.appendChild(card);
      });
    }

    // Scroll to answer
    answerCard.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  }

  // ---- Simple Markdown Formatter ----
  function formatMarkdown(text) {
    let html = escapeHtml(text);

    // Bold
    html = html.replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>');
    html = html.replace(/__(.+?)__/g, '<strong>$1</strong>');

    // Italic
    html = html.replace(/\*(.+?)\*/g, '<em>$1</em>');
    html = html.replace(/_(.+?)_/g, '<em>$1</em>');

    // Inline code
    html = html.replace(/`(.+?)`/g, '<code>$1</code>');

    // Line breaks
    html = html.replace(/\n/g, '<br>');

    // Lists (- )
    html = html.replace(/((?:^|<br>)- .+(?:<br>- .+)*)/g, (match) => {
      const items = match.split('<br>').filter(l => l.startsWith('- ')).map(l => `<li>${l.slice(2)}</li>`).join('');
      return `<ul>${items}</ul>`;
    });

    // Lists (1. )
    html = html.replace(/((?:^|<br>)\d+\. .+(?:<br>\d+\. .+)*)/g, (match) => {
      const items = match.split('<br>').filter(l => /^\d+\. /.test(l)).map(l => `<li>${l.replace(/^\d+\. /, '')}</li>`).join('');
      return `<ol>${items}</ol>`;
    });

    const blocks = html.split(/<br><br>/g);
    if (blocks.length > 1) {
      html = blocks.map(b => b.trim() ? `<p>${b}</p>` : '').join('');
    }

    return html;
  }

  // ---- Question History ----
  const HISTORY_KEY = 'doc-qa-history';
  const MAX_HISTORY = 10;

  function loadHistory() {
    try { return JSON.parse(localStorage.getItem(HISTORY_KEY)) || []; }
    catch { return []; }
  }

  function saveHistory(history) {
    localStorage.setItem(HISTORY_KEY, JSON.stringify(history));
  }

  function addToHistory(question) {
    let history = loadHistory();
    history = history.filter(q => q !== question);
    history.unshift(question);
    if (history.length > MAX_HISTORY) history = history.slice(0, MAX_HISTORY);
    saveHistory(history);
    renderHistory();
  }

  function renderHistory() {
    const history = loadHistory();
    historyList.innerHTML = '';

    if (history.length === 0) {
      historyList.appendChild(emptyHistory);
      emptyHistory.classList.remove('hidden');
      return;
    }

    emptyHistory.classList.add('hidden');

    history.forEach(q => {
      const btn = document.createElement('button');
      btn.className = 'history-item';
      btn.textContent = q;
      btn.title = q;
      btn.setAttribute('aria-label', `Re-ask: ${q}`);
      btn.addEventListener('click', () => {
        questionInput.value = q;
        questionInput.focus();
      });
      historyList.appendChild(btn);
    });
  }

  btnClearHistory.addEventListener('click', () => {
    localStorage.removeItem(HISTORY_KEY);
    renderHistory();
    chatHistory = [];
    showToast('Question history cleared.', 'info');
  });

  // ---- Evaluation ----
  btnEvaluate.addEventListener('click', async () => {
    btnEvaluate.disabled = true;
    evalSpinner.classList.remove('hidden');
    const btnText = $('.btn-text', btnEvaluate);
    if (btnText) btnText.textContent = 'Evaluating...';

    try {
      const res = await fetch('/evaluate', { method: 'POST' });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || err.error || 'Evaluation failed');
      }

      const data = await res.json();
      renderEvaluation(data);
      showToast('Evaluation benchmark complete!', 'success');
    } catch (err) {
      showToast(`Evaluation error: ${err.message}`, 'error');
    } finally {
      btnEvaluate.disabled = false;
      evalSpinner.classList.add('hidden');
      if (btnText) btnText.textContent = 'Run Evaluation';
    }
  });

  function renderEvaluation(data) {
    emptyEval.classList.add('hidden');
    evalResults.classList.remove('hidden');

    // Metrics grid
    metricsGrid.innerHTML = '';

    const metricEntries = [
      { key: 'accuracy', label: 'Overall Accuracy' },
      { key: 'groundedness', label: 'Groundedness Score' },
    ];

    metricEntries.forEach(({ key, label }) => {
      let val = data[key];
      if (val === undefined && data.metrics) val = data.metrics[key];
      if (val === undefined || val === null) return;

      const numVal = typeof val === 'number' ? val : parseFloat(val);
      let display = numVal;
      if (!isNaN(numVal)) {
        display = key === 'mrr' ? numVal.toFixed(3) : (numVal * 100).toFixed(1) + '%';
      }

      const card = document.createElement('div');
      card.className = 'metric-card';
      card.innerHTML = `
        <div class="metric-value">${display}</div>
        <div class="metric-label">${label}</div>
      `;
      metricsGrid.appendChild(card);
    });

    // Individual questions breakdown
    const questions = data.results || data.questions || [];
    evalQuestions.innerHTML = '';

    questions.forEach(q => {
      const passed = q.pass || q.passed || false;
      const text = q.question || '';
      const score = q.score !== undefined ? (q.score * 100).toFixed(0) + '%' : '';
      const type = (q.type || 'Standard').toUpperCase();

      const item = document.createElement('div');
      item.className = 'eval-question-item';
      item.innerHTML = `
        <div class="eval-status-icon ${passed ? 'pass' : 'fail'}" aria-label="${passed ? 'Passed' : 'Failed'}">
          ${passed ? '✓' : '✗'}
        </div>
        <div style="flex:1;">
          <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:4px;">
            <span style="font-size:0.75rem; font-weight:700; color:#6b7280;">[${escapeHtml(type)}]</span>
            ${score ? `<span class="eval-question-score" style="font-weight:700; color:#1a73e8;">Score: ${score}</span>` : ''}
          </div>
          <div class="eval-question-text">${escapeHtml(text)}</div>
        </div>
      `;
      evalQuestions.appendChild(item);
    });
  }

  // ---- Utilities ----
  function escapeHtml(str) {
    if (!str) return '';
    const div = document.createElement('div');
    div.textContent = str;
    return div.innerHTML;
  }

  // ---- Initialization ----
  function init() {
    checkHealth();
    loadDocuments();
    renderHistory();
    setInterval(checkHealth, 25000);
  }

  init();
})();
