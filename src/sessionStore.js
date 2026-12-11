import { randomUUID } from 'node:crypto';

const SESSION_TTL_MS = 45 * 60 * 1000;
const MAX_SESSIONS = 40;

/** @type {Map<string, { buffer: Buffer, createdAt: number, lastAccess: number }>} */
const sessions = new Map();

function pruneSessions() {
  const now = Date.now();
  for (const [id, entry] of sessions) {
    if (now - entry.lastAccess > SESSION_TTL_MS) {
      sessions.delete(id);
    }
  }
  while (sessions.size > MAX_SESSIONS) {
    let oldestId = null;
    let oldestAccess = Infinity;
    for (const [id, entry] of sessions) {
      if (entry.lastAccess < oldestAccess) {
        oldestAccess = entry.lastAccess;
        oldestId = id;
      }
    }
    if (oldestId) sessions.delete(oldestId);
    else break;
  }
}

export function createImageSession(buffer) {
  pruneSessions();
  const sessionId = randomUUID();
  const now = Date.now();
  sessions.set(sessionId, {
    buffer,
    createdAt: now,
    lastAccess: now,
  });
  return sessionId;
}

export function getImageSession(sessionId) {
  if (!sessionId || typeof sessionId !== 'string') return null;
  const entry = sessions.get(sessionId);
  if (!entry) return null;
  if (Date.now() - entry.lastAccess > SESSION_TTL_MS) {
    sessions.delete(sessionId);
    return null;
  }
  entry.lastAccess = Date.now();
  return entry.buffer;
}

export function deleteImageSession(sessionId) {
  sessions.delete(sessionId);
}
