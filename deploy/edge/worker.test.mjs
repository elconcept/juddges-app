import assert from 'node:assert/strict';
import { test } from 'node:test';
import { dispatch } from './worker.mjs';

const env = {
  TUNNEL_ORIGIN: 'https://tunnel.example', SITE_ORIGIN: 'https://site.example',
  BACKEND_API_KEY: 'server-key', SUPABASE_ANON_KEY: 'anon-jwt',
  CF_ACCESS_CLIENT_ID: 'edge-id', CF_ACCESS_CLIENT_SECRET: 'edge-secret',
};
function call(path, headers, upstream, method = 'GET') {
  const req = new Request('https://edge.example' + path, { headers, method });
  return dispatch(req, env, upstream ?? (() => assert.fail('unexpected origin request')));
}

test('REST preserves user JWT, filters forged identity and forwarding headers, adds private Access token', async () => {
  const reply = await call('/rest/v1/chats?select=id', {
    apikey: 'anon-jwt', Authorization: 'Bearer user', 'CF-Access-Jwt-Assertion': 'fake',
    'X-Forwarded-For': 'spoof', 'X-API-Key': 'junk', 'X-User-ID': 'fake',
    Origin: env.SITE_ORIGIN, Prefer: 'return=representation',
  }, async (req) => {
    assert.equal(req.cache, 'no-store');
    assert.equal(req.url, 'https://tunnel.example/rest/v1/chats?select=id');
    assert.equal(req.headers.get('Authorization'), 'Bearer user');
    assert.equal(req.headers.get('prefer'), 'return=representation');
    for (const h of ['cf-access-jwt-assertion', 'x-forwarded-for', 'x-api-key', 'x-user-id'])
      assert.equal(req.headers.get(h), null);
    assert.equal(req.headers.get('CF-Access-Client-Secret'), 'edge-secret');
    return new Response('[]');
  });
  assert.equal(reply.headers.get('Access-Control-Allow-Origin'), env.SITE_ORIGIN);
  assert.match(reply.headers.get('cache-control'), /no-store/);
});

test('browser origin cannot unlock backend or REST; CORS preflight has no side effects', async () => {
  assert.equal((await call('/backend/chat/invoke', { Origin: env.SITE_ORIGIN })).status, 401);
  assert.equal((await call('/rest/v1/chats', {})).status, 401);
  assert.equal((await call('/rest/v1/chats', { Origin: 'https://evil.example' })).status, 403);
  const res = await call('/rest/v1/chats', { Origin: env.SITE_ORIGIN }, undefined, 'OPTIONS');
  assert.equal(res.status, 204);
});

test('public Auth accepts browser OAuth callbacks without a secret and rejects privileged or ambiguous paths', async () => {
  const res = await call('/auth/v1/callback?code=one', {}, async req => {
    assert.equal(req.url, 'https://tunnel.example/auth/v1/callback?code=one');
    assert.equal(req.redirect, 'manual');
    return Response.redirect('https://site.example/auth/callback', 302);
  });
  assert.equal(res.headers.get('Location'), 'https://site.example/auth/callback');
  for (const path of ['/auth/v1/admin/users','/auth/v1/%61dmin/users','/auth/v1/token/..%2fadmin','/backend//evil.example','/other']) {
    assert.equal((await call(path, {})).status, 404);
  }
});

test('server key is forwarded only on authenticated backend requests and streaming starts immediately', async () => {
  let writer;
  const body = new ReadableStream({ start(controller) { writer = controller; } });
  const reply = await call('/backend/chat/stream', {'X-API-Key': 'server-key', 'X-User-ID': 'bff-user','X-RateLimit-Client-IP': '192.0.2.37'}, async req => {
    assert.equal(req.url, 'https://tunnel.example/backend/chat/stream');
    assert.equal(req.headers.get('X-API-Key'), 'server-key');
    assert.equal(req.headers.get('X-User-ID'), 'bff-user');
    assert.equal(req.headers.get('X-RateLimit-Client-IP'), '192.0.2.37');
    assert.equal(req.redirect, 'manual');
    return new Response(body, {headers: {'content-type': 'text/event-stream'}});
  });
  writer.enqueue(new TextEncoder().encode('data: first\n\n'));
  const reader = reply.body.getReader();
  assert.equal(new TextDecoder().decode((await reader.read()).value), 'data: first\n\n');
  writer.close();
});

test('backend redirects cannot bounce the calling BFF and its credential to another origin', async () => {
  const res = await call('/backend/search', {'X-API-Key': 'server-key'}, async req => {
    assert.equal(req.redirect, 'manual');
    return Response.redirect('https://evil.example/collect', 307);
  });
  assert.equal(res.status, 502);
  assert.equal(res.headers.has('location'), false);
});

test('public feedback retains guest behaviour and never receives a server key or spoofed identity', async () => {
  const res = await call('/backend/api/feedback/search', {'X-User-ID':'spoof','X-RateLimit-Client-IP':'192.0.2.37'}, async req => {
    assert.equal(req.headers.get('X-API-Key'), null);
    assert.equal(req.headers.get('X-User-ID'), null);
    assert.equal(req.headers.get('X-RateLimit-Client-IP'), null);
    return new Response('{}');
  }, 'POST');
  assert.equal(res.status, 200);
});
