import 'dotenv/config';
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { DatabaseSync } from 'node:sqlite';
import express from 'express';
import multer from 'multer';
import { PDFParse } from 'pdf-parse';
import mammoth from 'mammoth';
import { parse as parseCsv } from 'csv-parse/sync';

const app = express();
const port = Number(process.env.PORT || 3000);
const ollamaBase = (process.env.OLLAMA_BASE_URL || 'http://127.0.0.1:11434').replace(/\/$/, '');
const chatModel = process.env.CHAT_MODEL || 'qwen3:8b';
const embeddingModel = process.env.EMBEDDING_MODEL || 'qwen3-embedding:0.6b';
const envNumber = (name, fallback) => Math.max(1, Number(process.env[name]) || fallback);
const rerankEnabled = process.env.RERANK_ENABLED === 'true';
const subqueryEnabled = process.env.SUBQUERY_ENABLED === 'true';
const toolCallEnabled = process.env.TOOL_CALL_ENABLED === 'true';
const classifyWithAi = process.env.CLASSIFY_WITH_AI === 'true';
const embedBatchSize = envNumber('EMBED_BATCH_SIZE', 48);
const chunkSize = envNumber('CHUNK_SIZE', 1800);
const chunkOverlap = envNumber('CHUNK_OVERLAP', 140);
const retrievalCandidates = envNumber('RETRIEVAL_CANDIDATES', 16);
const contextChunks = envNumber('CONTEXT_CHUNKS', 5);
const dataDir = path.resolve('data');
const filesDir = path.join(dataDir, 'files');
const dbPath = path.join(dataDir, 'rag.sqlite');
const indexPath = path.join(dataDir, 'faiss.index');
const pythonPath = fs.existsSync(path.resolve('.venv/bin/python')) ? path.resolve('.venv/bin/python') : 'python3';
const workerPath = path.resolve('faiss_worker.py');
const upload = multer({ storage: multer.memoryStorage(), limits: { fileSize: 50 * 1024 * 1024, files: 100 } });

fs.mkdirSync(filesDir, { recursive: true });
const db = new DatabaseSync(dbPath);
db.exec(`
  PRAGMA journal_mode = WAL;
  PRAGMA foreign_keys = ON;
  CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    source_name TEXT NOT NULL UNIQUE,
    original_name TEXT NOT NULL,
    file_path TEXT NOT NULL,
    mime_type TEXT,
    category TEXT NOT NULL,
    classification_confidence REAL NOT NULL,
    checksum TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
  );
  CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    ordinal INTEGER NOT NULL,
    heading TEXT,
    content TEXT NOT NULL,
    embedding BLOB NOT NULL,
    created_at TEXT NOT NULL
  );
  CREATE INDEX IF NOT EXISTS chunks_document_idx ON chunks(document_id);
  CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(content, heading, tokenize='unicode61 remove_diacritics 2');
  CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    source_name TEXT NOT NULL,
    original_name TEXT NOT NULL,
    file_path TEXT NOT NULL,
    mime_type TEXT,
    status TEXT NOT NULL,
    progress INTEGER NOT NULL DEFAULT 0,
    error TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
  );
`);

app.use(express.json({ limit: '2mb' }));
app.use(express.static('public'));

class FaissClient {
  constructor() { this.pending = new Map(); this.sequence = 0; this.buffer = ''; }
  start() {
    this.process = spawn(pythonPath, [workerPath], { cwd: process.cwd(), stdio: ['pipe', 'pipe', 'pipe'] });
    this.process.stdout.setEncoding('utf8');
    this.process.stdout.on('data', (data) => this.onData(data));
    this.process.stderr.on('data', (data) => console.error(`FAISS: ${data}`));
    this.process.on('exit', (code) => {
      const error = new Error(`FAISS worker đã dừng (code ${code}). Hãy chạy: .venv/bin/python -m pip install faiss-cpu`);
      for (const { reject } of this.pending.values()) reject(error);
      this.pending.clear();
    });
  }
  onData(data) {
    this.buffer += data;
    const lines = this.buffer.split('\n'); this.buffer = lines.pop();
    for (const line of lines) {
      if (!line.trim()) continue;
      try {
        const message = JSON.parse(line); const pending = this.pending.get(message.requestId);
        if (!pending) continue;
        this.pending.delete(message.requestId);
        message.ok ? pending.resolve(message) : pending.reject(new Error(message.error || 'FAISS error'));
      } catch (error) { console.error('Không đọc được phản hồi FAISS:', error.message); }
    }
  }
  request(operation, payload = {}) {
    return new Promise((resolve, reject) => {
      const requestId = String(++this.sequence); this.pending.set(requestId, { resolve, reject });
      this.process.stdin.write(`${JSON.stringify({ requestId, operation, indexPath, ...payload })}\n`);
    });
  }
}

const faiss = new FaissClient(); faiss.start();
const now = () => new Date().toISOString();
const safeName = (value) => value.replace(/[^\p{L}\p{N}._-]+/gu, '-').replace(/^-+|-+$/g, '').slice(0, 120) || 'document';
const toBlob = (vector) => Buffer.from(Float32Array.from(vector).buffer);
const fromBlob = (blob) => Array.from(new Float32Array(blob.buffer, blob.byteOffset, blob.byteLength / 4));
function normalize(vector) { const size = Math.sqrt(vector.reduce((sum, value) => sum + value * value, 0)) || 1; return vector.map((value) => value / size); }
function parseJson(content, fallback) { try { return JSON.parse(content.replace(/^```json\s*|\s*```$/g, '').trim()); } catch { return fallback; } }
function sse(res, event) { res.write(`data: ${JSON.stringify(event)}\n\n`); }
const modelLog = { active: false, question: '', startedAt: '', entries: [] };
function startModelLog(question) { modelLog.active = true; modelLog.question = question; modelLog.startedAt = now(); modelLog.entries = []; }
function addModelLog(title, input = '', output = '') { if (!modelLog.active) return null; const entry = { title, input, output }; modelLog.entries.push(entry); return entry; }
function appendModelLog(entry, text) { if (entry) entry.output += text; }
function finishModelLog() { modelLog.active = false; }
function modelLogText() { if (!modelLog.entries.length) return 'Chưa có phiên RAG nào để hiển thị.'; return [`Phiên: ${modelLog.startedAt}`, `Câu hỏi: ${modelLog.question}`, 'Lưu ý: đây là prompt, context, output và tool-call hiển thị được; không phải suy luận ẩn của model.', ...modelLog.entries.flatMap((entry, index) => [`\n===== ${index + 1}. ${entry.title} =====`, entry.input ? `INPUT:\n${entry.input}` : '', entry.output ? `OUTPUT:\n${entry.output}` : 'Đang chờ output…'])].filter(Boolean).join('\n'); }

async function ollama(pathname, payload) {
  const response = await fetch(`${ollamaBase}${pathname}`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) });
  const text = await response.text(); let data;
  try { data = JSON.parse(text); } catch { data = { error: text }; }
  if (!response.ok || data.error) throw new Error(data.error || `Ollama trả về HTTP ${response.status}`);
  return data;
}
async function embedTexts(texts, onBatchComplete) {
  const output = [];
  for (let start = 0; start < texts.length; start += embedBatchSize) {
    const result = await ollama('/api/embed', { model: embeddingModel, input: texts.slice(start, start + embedBatchSize) });
    if (!result.embeddings?.length) throw new Error(`Model embedding “${embeddingModel}” không trả về vector.`);
    output.push(...result.embeddings.map(normalize));
    if (onBatchComplete) await onBatchComplete(Math.min(start + embedBatchSize, texts.length), texts.length);
  }
  return output;
}
async function ollamaJson(messages, fallback, logTitle = 'Tác vụ JSON') {
  const result = await ollama('/api/chat', { model: chatModel, stream: false, format: 'json', think: false, options: { temperature: 0 }, messages });
  addModelLog(logTitle, messages.map((message) => `[${message.role}]\n${message.content}`).join('\n\n'), result.message?.content || '');
  return parseJson(result.message?.content || '', fallback);
}

function classifyByRules(text, filename) {
  const sample = text.slice(0, 8000); const file = filename.toLowerCase();
  if (/\b(câu hỏi|trả lời|question|answer|faq)\b/i.test(sample) || file.includes('faq')) return { category: 'faq', confidence: 0.93 };
  if (/\b(điều\s+\d+|hợp đồng|phụ lục|bên a|bên b)\b/i.test(sample) || file.includes('contract')) return { category: 'contract', confidence: 0.91 };
  if (/\b(bước\s+\d+|hướng dẫn|lưu ý|cài đặt|how to)\b/i.test(sample) || file.includes('guide')) return { category: 'guide', confidence: 0.85 };
  return { category: 'general', confidence: 0.55 };
}
async function classifyDocument(text, filename) {
  const rule = classifyByRules(text, filename);
  if (rule.confidence >= 0.8 || !classifyWithAi) return rule;
  try {
    const result = await ollamaJson([{ role: 'system', content: 'Phân loại tài liệu thành một trong: faq, contract, guide, general. Chỉ trả JSON.' }, { role: 'user', content: text.slice(0, 5000) }], rule);
    return ['faq', 'contract', 'guide', 'general'].includes(result.category) ? { category: result.category, confidence: Number(result.confidence) || 0.7 } : rule;
  } catch { return rule; }
}
function extractHeading(line) {
  const value = line.trim();
  if (/^#{1,6}\s+/.test(value)) return value.replace(/^#+\s*/, '');
  if (/^(điều|khoản|mục|chương|phụ lục)\s+[\w.]+/i.test(value)) return value;
  if (/^(\d+[.)]|[A-Z][A-Z\s]{5,}:)/.test(value)) return value;
  return '';
}
function chunkText(text, category) {
  const lines = text.replace(/\r\n/g, '\n').split('\n');
  const chunks = []; let heading = 'Nội dung'; let buffer = '';
  const push = () => { const content = buffer.trim(); if (content.length > 40) chunks.push({ heading, content }); buffer = ''; };
  for (const rawLine of lines) {
    const line = rawLine.trim(); const detected = extractHeading(line);
    if (detected) { push(); heading = detected; continue; }
    if (!line) { if (buffer.length > Math.floor(chunkSize * 0.72)) push(); else buffer += '\n'; continue; }
    if (buffer.length + line.length > chunkSize) { const overlap = buffer.slice(-chunkOverlap); push(); buffer = overlap ? `${overlap}\n${line}` : line; }
    else buffer += `${buffer ? '\n' : ''}${line}`;
  }
  push();
  if (category === 'faq') {
    const pairs = [...text.matchAll(/(?:^|\n)\s*(?:q(?:uestion)?|câu hỏi)\s*[:\-]\s*([\s\S]{1,900}?)(?:\n\s*(?:a(?:nswer)?|trả lời)\s*[:\-]\s*)([\s\S]{1,1800}?)(?=\n\s*(?:q(?:uestion)?|câu hỏi)\s*[:\-]|$)/gi)];
    if (pairs.length) return pairs.map((pair, index) => ({ heading: `FAQ ${index + 1}`, content: `Câu hỏi: ${pair[1].trim()}\nTrả lời: ${pair[2].trim()}` }));
  }
  return chunks.length ? chunks : [{ heading: 'Nội dung', content: text.slice(0, chunkSize) }];
}
async function extractText(file) {
  const extension = path.extname(file.originalname).toLowerCase();
  if (['.txt', '.md', '.html', '.htm'].includes(extension)) return file.buffer.toString('utf8');
  if (extension === '.json') return JSON.stringify(JSON.parse(file.buffer.toString('utf8')), null, 2);
  if (extension === '.csv') return parseCsv(file.buffer.toString('utf8'), { relax_column_count: true }).map((row) => row.join(' | ')).join('\n');
  if (extension === '.docx') return (await mammoth.extractRawText({ buffer: file.buffer })).value;
  if (extension === '.pdf') { const parser = new PDFParse({ data: file.buffer }); try { return (await parser.getText()).text; } finally { await parser.destroy(); } }
  throw new Error('Định dạng chưa hỗ trợ. Dùng TXT, MD, CSV, JSON, DOCX hoặc PDF có text.');
}

async function syncFaissIndex() {
  const dbCount = db.prepare('SELECT COUNT(*) AS count FROM chunks').get().count;
  const stats = await faiss.request('stats');
  if (Number(stats.total) === Number(dbCount)) return;
  const first = db.prepare('SELECT embedding FROM chunks LIMIT 1').get(); const dimension = first ? fromBlob(first.embedding).length : 1024;
  await faiss.request('reset', { dimension });
  const rows = db.prepare('SELECT id, embedding FROM chunks ORDER BY id').all();
  for (let start = 0; start < rows.length; start += 128) {
    const batch = rows.slice(start, start + 128);
    await faiss.request('add', { ids: batch.map((row) => row.id), vectors: batch.map((row) => fromBlob(row.embedding)) });
  }
}
const faissReady = syncFaissIndex().catch((error) => console.error('Không đồng bộ được FAISS:', error.message));

function removeDocument(sourceName) {
  const document = db.prepare('SELECT id FROM documents WHERE source_name = ?').get(sourceName);
  if (!document) return [];
  const ids = db.prepare('SELECT id FROM chunks WHERE document_id = ?').all(document.id).map((row) => row.id);
  for (const id of ids) db.prepare('DELETE FROM chunks_fts WHERE rowid = ?').run(id);
  db.prepare('DELETE FROM documents WHERE id = ?').run(document.id);
  return ids;
}
async function ingestJob(jobId) {
  const job = db.prepare('SELECT * FROM jobs WHERE id = ?').get(jobId); if (!job) return;
  db.prepare('UPDATE jobs SET status = ?, progress = ?, updated_at = ? WHERE id = ?').run('processing', 5, now(), jobId);
  try {
    const file = { originalname: job.original_name, buffer: fs.readFileSync(job.file_path), mimetype: job.mime_type };
    const text = (await extractText(file)).trim(); if (!text) throw new Error('Không đọc được nội dung chữ trong tài liệu. PDF scan cần OCR.');
    const classification = await classifyDocument(text, job.original_name);
    db.prepare('UPDATE jobs SET progress = ?, updated_at = ? WHERE id = ?').run(20, now(), jobId);
    const chunks = chunkText(text, classification.category); const vectors = await embedTexts(chunks.map((chunk) => `${job.source_name}\n${chunk.heading}\n${chunk.content}`), (done, total) => { const progress = 20 + Math.floor((done / total) * 50); db.prepare('UPDATE jobs SET progress = ?, updated_at = ? WHERE id = ?').run(progress, now(), jobId); });
    db.prepare('UPDATE jobs SET progress = ?, updated_at = ? WHERE id = ?').run(70, now(), jobId);
    const oldIds = removeDocument(job.source_name); if (oldIds.length) await faiss.request('remove', { ids: oldIds, dimension: vectors[0].length });
    const documentId = crypto.randomUUID(); const created = now();
    db.prepare('INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)').run(documentId, job.source_name, job.original_name, job.file_path, job.mime_type, classification.category, classification.confidence, crypto.createHash('sha256').update(text).digest('hex'), created, created);
    const newIds = [];
    for (let index = 0; index < chunks.length; index++) {
      const item = chunks[index]; const result = db.prepare('INSERT INTO chunks (document_id, ordinal, heading, content, embedding, created_at) VALUES (?, ?, ?, ?, ?, ?)').run(documentId, index + 1, item.heading, item.content, toBlob(vectors[index]), created);
      const id = Number(result.lastInsertRowid); newIds.push(id); db.prepare('INSERT INTO chunks_fts(rowid, content, heading) VALUES (?, ?, ?)').run(id, item.content, item.heading);
    }
    await faiss.request('add', { ids: newIds, vectors });
    db.prepare('UPDATE jobs SET status = ?, progress = ?, updated_at = ? WHERE id = ?').run('completed', 100, now(), jobId);
  } catch (error) { db.prepare('UPDATE jobs SET status = ?, error = ?, updated_at = ? WHERE id = ?').run('failed', error.message, now(), jobId); }
}
let queueRunning = false;
async function processQueue() {
  if (queueRunning) return; queueRunning = true; await faissReady;
  try { while (true) { const job = db.prepare("SELECT id FROM jobs WHERE status = 'queued' ORDER BY created_at LIMIT 1").get(); if (!job) break; await ingestJob(job.id); } }
  finally { queueRunning = false; }
}
db.prepare("UPDATE jobs SET status = 'queued', updated_at = ? WHERE status = 'processing'").run(now()); setTimeout(processQueue, 300);

function ftsQuery(question) { return (question.match(/[\p{L}\p{N}_-]{2,}/gu) || []).slice(0, 12).join(' OR '); }
async function retrieve(question, documentRef = '') {
  if (!db.prepare('SELECT 1 FROM chunks LIMIT 1').get()) return [];
  await faissReady; const [queryVector] = await embedTexts([question]);
  const vectorMatches = await faiss.request('search', { vector: queryVector, limit: retrievalCandidates }); const scores = new Map(vectorMatches.matches.map((item) => [item.id, item.score]));
  const fts = ftsQuery(question); const keyword = fts ? db.prepare('SELECT rowid AS id FROM chunks_fts WHERE chunks_fts MATCH ? LIMIT 12').all(fts) : []; const keywordIds = new Map(keyword.map((row, index) => [row.id, 1 / (index + 1)]));
  const ids = [...new Set([...scores.keys(), ...keywordIds.keys()])]; if (!ids.length) return [];
  const placeholders = ids.map(() => '?').join(','); let rows = db.prepare(`SELECT c.id, c.heading, c.content, d.source_name, d.original_name, d.category FROM chunks c JOIN documents d ON d.id = c.document_id WHERE c.id IN (${placeholders})`).all(...ids);
  if (documentRef) { const normalized = documentRef.toLowerCase(); rows = rows.filter((row) => `${row.source_name} ${row.original_name}`.toLowerCase().includes(normalized)); }
  return rows.map((row) => ({ ...row, score: (scores.get(row.id) || 0) * 0.75 + (keywordIds.get(row.id) || 0) * 0.25 })).sort((a, b) => b.score - a.score).slice(0, retrievalCandidates);
}
async function rerank(question, candidates) {
  if (!rerankEnabled || candidates.length < 2) return candidates.slice(0, contextChunks);
  try {
    const shortlist = candidates.map((candidate) => ({ id: candidate.id, document: candidate.original_name, section: candidate.heading, text: candidate.content.slice(0, 700) }));
    const response = await ollamaJson([{ role: 'system', content: 'Bạn là reranker cho RAG. Xếp các đoạn theo mức độ trả lời trực tiếp câu hỏi. Trả JSON: {"ranking":[{"id":number,"score":number}]}. Chỉ dùng id được cung cấp.' }, { role: 'user', content: JSON.stringify({ question, candidates: shortlist }) }], { ranking: [] }, 'Rerank các đoạn nguồn');
    const rank = new Map((response.ranking || []).map((item, index) => [Number(item.id), Number(item.score) || 1 - index / 20]));
    return candidates.map((item) => ({ ...item, rerankScore: rank.get(item.id) ?? item.score })).sort((a, b) => b.rerankScore - a.rerankScore).slice(0, contextChunks);
  } catch { return candidates.slice(0, contextChunks); }
}
async function subQueries(messages) {
  const conversation = messages.slice(-8).map((message) => `${message.role}: ${message.content}`).join('\n'); const latest = [...messages].reverse().find((item) => item.role === 'user')?.content || '';
  if (!subqueryEnabled) return [latest];
  try {
    const result = await ollamaJson([{ role: 'system', content: 'Tách câu hỏi thành các truy vấn tìm kiếm độc lập, chỉ khi thật sự có nhiều ý. Giữ đủ ngữ cảnh. Trả JSON: {"queries":["..."]}.' }, { role: 'user', content: conversation }], { queries: [latest] }, 'Tách sub-query');
    const queries = (result.queries || []).filter((item) => typeof item === 'string' && item.trim()).slice(0, 4); return queries.length ? queries : [latest];
  } catch { return [latest]; }
}
async function lookupDocument(args) {
  const reference = String(args.document || args.document_ref || ''); const query = String(args.query || args.content_query || '');
  if (!query) return []; const candidates = await retrieve(query, reference); return candidates.slice(0, 5);
}
async function decideTool(question, sources) {
  if (!toolCallEnabled) return null;
  try {
    const messages = [{ role: 'system', content: 'Chỉ gọi tool khi câu hỏi cần chi tiết từ một tài liệu cụ thể chưa có đủ trong context.' }, { role: 'user', content: `Câu hỏi: ${question}\n\nContext hiện có:\n${sources.map((s) => `${s.original_name} — ${s.heading}`).join('\n')}` }]; const result = await ollama('/api/chat', { model: chatModel, stream: false, think: false, tools: [{ type: 'function', function: { name: 'lookup_document', description: 'Tra cứu sâu trong một tài liệu được nhắc đến nhưng chưa có đủ nội dung trong context.', parameters: { type: 'object', properties: { document: { type: 'string' }, query: { type: 'string' } }, required: ['document', 'query'] } } }], messages });
    addModelLog('Quyết định gọi tool', messages.map((message) => `[${message.role}]\n${message.content}`).join('\n\n'), JSON.stringify(result.message?.tool_calls || 'Không gọi tool', null, 2));
    return result.message?.tool_calls?.[0]?.function?.arguments || null;
  } catch { return null; }
}
async function streamAnswer(res, messages) {
  const question = [...messages].reverse().find((item) => item.role === 'user')?.content?.trim(); if (!question) throw new Error('Hãy nhập câu hỏi.');
  startModelLog(question);
  sse(res, { type: 'status', step: 'sub_queries', text: 'Đang phân tích câu hỏi…' }); const queries = await subQueries(messages);
  sse(res, { type: 'status', step: 'retrieval', text: 'Đang tìm trong kho tài liệu…', queries });
  const candidates = []; for (const query of queries) candidates.push(...await retrieve(query)); const deduped = [...new Map(candidates.map((item) => [item.id, item])).values()]; sse(res, { type: 'status', step: 'rerank', text: 'Đang xếp hạng các đoạn liên quan…', candidates: deduped.length }); let sources = await rerank(question, deduped);
  sse(res, { type: 'sources', sources });
  const rawToolArgs = await decideTool(question, sources); const toolArgs = typeof rawToolArgs === 'string' ? parseJson(rawToolArgs, null) : rawToolArgs;
  if (toolArgs) { sse(res, { type: 'status', step: 'tool', text: 'Đang tra cứu tài liệu liên quan…' }); const extra = await lookupDocument(toolArgs); sources = [...new Map([...sources, ...extra].map((item) => [item.id, item])).values()].slice(0, 10); sse(res, { type: 'sources', sources }); }
  sse(res, { type: 'status', step: 'generation', text: 'Đang soạn câu trả lời dựa trên các nguồn đã chọn…' }); const context = sources.length ? sources.map((source, index) => `[${index + 1}] Tài liệu: ${source.original_name}\nMục: ${source.heading}\n${source.content}`).join('\n\n') : 'Không có đoạn tài liệu nào phù hợp.';
  const system = 'Bạn là trợ lý chăm sóc khách hàng dựa trên kho tài liệu nội bộ. Chỉ trả lời bằng thông tin có trong CONTEXT. Nếu context không đủ, nói rõ là chưa tìm thấy trong tài liệu và đừng đoán. Viết tiếng Việt tự nhiên, ngắn gọn, có thể hướng dẫn khách tiếp theo cần làm gì. Mỗi ý dựa trên tài liệu phải trích dẫn [N] tương ứng.';
  const finalMessages = [{ role: 'system', content: system }, { role: 'system', content: `CONTEXT:\n${context}` }, ...messages.slice(-8)]; const generationLog = addModelLog('Sinh câu trả lời (streaming)', finalMessages.map((message) => `[${message.role}]\n${message.content}`).join('\n\n'));
  const response = await fetch(`${ollamaBase}/api/chat`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ model: chatModel, stream: true, think: false, options: { temperature: 0.2 }, messages: finalMessages }) });
  if (!response.ok || !response.body) throw new Error(await response.text());
  const reader = response.body.getReader(); const decoder = new TextDecoder(); let pending = ''; let answer = '';
  while (true) { const { done, value } = await reader.read(); if (done) break; pending += decoder.decode(value, { stream: true }); const lines = pending.split('\n'); pending = lines.pop(); for (const line of lines) { if (!line.trim()) continue; const chunk = parseJson(line, {}); const token = chunk.message?.content || ''; if (token) { answer += token; appendModelLog(generationLog, token); sse(res, { type: 'token', token }); } } }
  finishModelLog(); sse(res, { type: 'done', answer, sources });
}

app.get('/api/config', (_req, res) => res.json({ mode: 'local-rag', chatModel, embeddingModel, configured: true }));
app.get('/api/ai-log', (_req, res) => res.json({ success: true, result: { text: modelLogText(), active: modelLog.active } }));
app.get('/api/stats', async (_req, res) => {
  const documents = db.prepare('SELECT COUNT(*) AS count FROM documents').get().count; const chunks = db.prepare('SELECT COUNT(*) AS count FROM chunks').get().count; const jobs = db.prepare("SELECT status, COUNT(*) AS count FROM jobs GROUP BY status").all(); let vectors = 0; try { vectors = (await faiss.request('stats')).total; } catch {}
  res.json({ success: true, result: { documents, chunks, vectors, jobs } });
});
app.get('/api/documents', (_req, res) => res.json({ success: true, result: db.prepare('SELECT id, source_name, original_name, category, created_at, updated_at FROM documents ORDER BY updated_at DESC LIMIT 200').all() }));
app.get('/api/jobs', (_req, res) => res.json({ success: true, result: db.prepare('SELECT id, source_name, original_name, status, progress, error, created_at FROM jobs ORDER BY created_at DESC LIMIT 200').all() }));
app.delete('/api/documents/:sourceName', async (req, res) => {
  const sourceName = decodeURIComponent(req.params.sourceName); const document = db.prepare('SELECT file_path FROM documents WHERE source_name = ?').get(sourceName);
  if (!document) return res.status(404).json({ success: false, errors: [{ message: 'Không tìm thấy tài liệu.' }] });
  try {
    const ids = removeDocument(sourceName); if (ids.length) await faiss.request('remove', { ids, dimension: 1024 });
    if (fs.existsSync(document.file_path)) fs.unlinkSync(document.file_path);
    res.json({ success: true });
  } catch (error) { res.status(500).json({ success: false, errors: [{ message: error.message }] }); }
});
app.post('/api/documents', upload.array('files', 100), (req, res) => {
  const files = req.files || []; if (!files.length) return res.status(400).json({ success: false, errors: [{ message: 'Hãy chọn ít nhất một tệp.' }] });
  const jobs = [];
  for (const file of files) {
    const id = crypto.randomUUID(); const sourceName = safeName(String(files.length === 1 && req.body.title ? req.body.title : path.parse(file.originalname).name)); const savedPath = path.join(filesDir, `${id}-${safeName(file.originalname)}`); fs.writeFileSync(savedPath, file.buffer); db.prepare('INSERT INTO jobs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)').run(id, sourceName, file.originalname, savedPath, file.mimetype, 'queued', 0, null, now(), now()); jobs.push({ id, sourceName, originalName: file.originalname });
  }
  processQueue(); res.status(202).json({ success: true, result: { jobs } });
});
app.post('/api/search', async (req, res) => { try { const candidates = await retrieve(String(req.body.question || '')); res.json({ success: true, result: { chunks: await rerank(String(req.body.question || ''), candidates) } }); } catch (error) { res.status(500).json({ success: false, errors: [{ message: error.message }] }); } });
app.post('/api/chat/stream', async (req, res) => {
  const messages = Array.isArray(req.body.messages) ? req.body.messages.filter((message) => ['user', 'assistant'].includes(message.role) && typeof message.content === 'string') : [];
  res.status(200).set({ 'Content-Type': 'text/event-stream', 'Cache-Control': 'no-cache, no-transform', Connection: 'keep-alive', 'X-Accel-Buffering': 'no' }); res.flushHeaders();
  try { await streamAnswer(res, messages); } catch (error) { sse(res, { type: 'error', message: error.message }); } finally { res.end(); }
});

app.listen(port, () => console.log(`Local RAG Knowledge Base đang chạy tại http://localhost:${port}`));
