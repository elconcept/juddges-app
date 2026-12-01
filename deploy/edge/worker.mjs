// The SDK uses PostgREST headers for pagination, schemas and RPC responses.
const sdkHeaders = ['accept', 'accept-profile', 'authorization', 'content-profile', 'content-type',
  'if-match', 'if-none-match', 'prefer', 'range', 'range-unit', 'x-client-info',
  'x-supabase-api-version', 'x-request-id'];
const authPath = /^\/auth\/v1\/(?:signup|token|logout|user(?:\/identities(?:\/[a-f\d-]+|\/authorize)?)?|authorize|callback|verify|recover|otp|resend|reauthenticate|settings|factors(?:\/[a-f\d-]+(?:\/challenge|\/verify)?)?|\.well-known\/jwks\.json)$/;
const browserAuth = new Set(['/auth/v1/authorize', '/auth/v1/callback', '/auth/v1/verify', '/auth/v1/.well-known/jwks.json']);
const deny = status => new Response(null, { status, headers: { 'cache-control': 'no-store' } });

function httpsOrigin(value) {
  const url = new URL(value);
  if (url.protocol !== 'https:' || url.origin !== value) throw new Error('Expected https origin');
  return value;
}

export async function dispatch(request, env, fetchOrigin = fetch) {
  const source = new URL(request.url);
  const path = source.pathname;
  const auth = authPath.test(path);
  const rest = /^\/rest\/v1\/(?:rpc\/)?[a-zA-Z_0-9]*$/.test(path);
  const backend = path.startsWith('/backend/') && !path.includes('//');
  if (!auth && !rest && !backend) return deny(404);
  const site = httpsOrigin(env.SITE_ORIGIN);
  const origin = request.headers.get('origin');
  if (origin && origin !== site) return deny(403);
  const cors = new Headers({'cache-control': 'private, no-store', vary: 'Origin'});
  if (origin === site) {
    cors.set('Access-Control-Allow-Origin', site);
    cors.set('Access-Control-Allow-Credentials', 'true');
    cors.set('Access-Control-Expose-Headers', 'content-range,range-unit,location,preference-applied');
  }
  if (request.method === 'OPTIONS') {
    cors.set('Access-Control-Allow-Methods', 'GET,HEAD,POST,PUT,PATCH,DELETE,OPTIONS');
    cors.set('Access-Control-Allow-Headers', ['apikey', ...sdkHeaders].join(','));
    return new Response(null, { status: 204, headers: cors });
  }
  const guestFeedback = path === '/backend/api/feedback/search' && request.method === 'POST';
  const bff = backend && env.BACKEND_API_KEY && request.headers.get('x-api-key') === env.BACKEND_API_KEY;
  if (backend && !bff && !guestFeedback) return deny(401);
  const apiKey = request.headers.get('apikey');
  if (!backend && !(browserAuth.has(path) && request.method === 'GET') &&
      (!env.SUPABASE_ANON_KEY || apiKey !== env.SUPABASE_ANON_KEY)) return deny(401);
  if (!env.CF_ACCESS_CLIENT_ID || !env.CF_ACCESS_CLIENT_SECRET) return deny(503);

  const target = new URL(httpsOrigin(env.TUNNEL_ORIGIN));
  target.pathname = path;
  target.search = source.search;
  const headers = new Headers();
  for (const name of [...sdkHeaders, ...(bff ? ['x-api-key', 'x-user-id', 'x-ratelimit-identity', 'x-ratelimit-client-ip', 'x-guest-session-id'] : [])]) {
    if (request.headers.has(name)) headers.set(name, request.headers.get(name));
  }
  if (!backend && apiKey === env.SUPABASE_ANON_KEY) {
    headers.set('apikey', apiKey);
    if (!headers.has('authorization')) headers.set('authorization', 'Bearer ' + apiKey);
  }
  headers.set('CF-Access-Client-Id', env.CF_ACCESS_CLIENT_ID);
  headers.set('CF-Access-Client-Secret', env.CF_ACCESS_CLIENT_SECRET);
  const upstream = await fetchOrigin(new Request(target, {
    method: request.method, headers, body: request.body, redirect: 'manual', cache: 'no-store',
    ...(request.body ? { duplex: 'half' } : {}),
  }));
  const output = new Headers(upstream.headers);
  for (const name of Array.from(output.keys())) {
    if (name.startsWith('access-control-') || name.startsWith('cf-access-')) output.delete(name);
  }
  if (upstream.status >= 300 && upstream.status < 400 && output.has('location')) {
    if (!auth) return deny(502);
    const location = new URL(output.get('location'), target);
    if (location.origin === target.origin) {
      output.set('location', source.origin + location.pathname + location.search + location.hash);
    } else if (![site, source.origin, 'https://accounts.google.com'].includes(location.origin)) {
      return deny(502);
    }
  }
  // CF Access's session cookies belong to the tunnel, never to the SDK hostname.
  const cookies = output.getSetCookie?.() ?? [];
  output.delete('set-cookie');
  if (auth) for (const cookie of cookies) {
    if (!/^CF_Authorization=/i.test(cookie)) output.append('set-cookie', cookie);
  }
  for (const [name, value] of cors) output.set(name, value);
  return new Response(upstream.body, { status: upstream.status, headers: output });
}

export default { fetch: (request, env) => dispatch(request, env) };
