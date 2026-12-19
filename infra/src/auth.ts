import type { Env } from "./config";

// Cloudflare Access sits in front of the Worker and adds a signed JWT
// (Cf-Access-Jwt-Assertion) to every request. We verify it so the Worker is
// safe even if someone reaches it without going through Access.

interface Jwk extends JsonWebKey {
  kid: string;
}

let certs: { keys: Jwk[]; at: number } | null = null;

async function accessKeys(team: string, force = false): Promise<Jwk[]> {
  if (!force && certs && Date.now() - certs.at < 3600_000) return certs.keys;
  const res = await fetch(`https://${team}/cdn-cgi/access/certs`);
  if (!res.ok) throw new Error(`Couldn't fetch Access certs: ${res.status}`);
  const j = (await res.json()) as { keys: Jwk[] };
  certs = { keys: j.keys, at: Date.now() };
  return j.keys;
}

const b64url = (s: string) =>
  Uint8Array.from(atob(s.replace(/-/g, "+").replace(/_/g, "/").padEnd(Math.ceil(s.length / 4) * 4, "=")), (c) =>
    c.charCodeAt(0),
  );

async function verifyAccessJwt(token: string, env: Env): Promise<string | null> {
  const parts = token.split(".");
  if (parts.length !== 3) return null;
  const [h, p, sig] = parts;
  const header = JSON.parse(new TextDecoder().decode(b64url(h)));
  if (header.alg !== "RS256") return null;

  let jwk = (await accessKeys(env.ACCESS_TEAM_DOMAIN)).find((k) => k.kid === header.kid);
  if (!jwk) jwk = (await accessKeys(env.ACCESS_TEAM_DOMAIN, true)).find((k) => k.kid === header.kid);
  if (!jwk) return null;

  const key = await crypto.subtle.importKey("jwk", jwk, { name: "RSASSA-PKCS1-v1_5", hash: "SHA-256" }, false, [
    "verify",
  ]);
  const ok = await crypto.subtle.verify("RSASSA-PKCS1-v1_5", key, b64url(sig), new TextEncoder().encode(`${h}.${p}`));
  if (!ok) return null;

  const claims = JSON.parse(new TextDecoder().decode(b64url(p)));
  const aud: string[] = Array.isArray(claims.aud) ? claims.aud : [claims.aud];
  if (!aud.includes(env.ACCESS_AUD)) return null;
  if (claims.iss !== `https://${env.ACCESS_TEAM_DOMAIN}`) return null;
  if (typeof claims.exp !== "number" || claims.exp * 1000 < Date.now()) return null;
  return typeof claims.email === "string" ? claims.email.toLowerCase() : null;
}

/** Returns the signed-in teammate's email, or null. */
export async function currentUser(req: Request, env: Env): Promise<string | null> {
  let email: string | null = null;
  if (env.DEV_USER) email = env.DEV_USER.toLowerCase();
  else {
    const token = req.headers.get("cf-access-jwt-assertion");
    if (!token) return null;
    try {
      email = await verifyAccessJwt(token, env);
    } catch {
      return null;
    }
  }
  if (!email) return null;
  const allow = (env.ALLOWED_EMAILS ?? "")
    .split(",")
    .map((s) => s.trim().toLowerCase())
    .filter(Boolean);
  if (allow.length && !allow.includes(email)) return null;
  return email;
}

export async function sameSecret(a: string, b: string): Promise<boolean> {
  const enc = new TextEncoder();
  const [x, y] = await Promise.all([
    crypto.subtle.digest("SHA-256", enc.encode(a)),
    crypto.subtle.digest("SHA-256", enc.encode(b)),
  ]);
  return crypto.subtle.timingSafeEqual(x, y);
}
