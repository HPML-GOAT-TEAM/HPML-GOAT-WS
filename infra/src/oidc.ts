import type { Env } from "./config";

// The Worker is its own tiny OpenID issuer. Azure trusts it through a federated credential on a
// user-assigned managed identity, so no app registration or client secret is needed: the Worker
// signs a short-lived assertion and swaps it for an Azure token.
//
// OIDC_PRIVATE_JWK (secret) is an RSA private key in JWK form; scripts/oidc-key.mjs makes one.
// Azure fetches /.well-known/openid-configuration and /.well-known/jwks.json, so Access must
// let those two paths through.

export const SUBJECT = "gpu-infra-worker";
export const AUDIENCE = "api://AzureADTokenExchange";

const b64url = (b: ArrayBuffer | Uint8Array | string) =>
  btoa(typeof b === "string" ? b : String.fromCharCode(...new Uint8Array(b instanceof Uint8Array ? b : new Uint8Array(b))))
    .replace(/\+/g, "-")
    .replace(/\//g, "_")
    .replace(/=+$/, "");

function privateJwk(env: Env): JsonWebKey & { kid: string } {
  if (!env.OIDC_PRIVATE_JWK) throw new Error("OIDC_PRIVATE_JWK secret is not set");
  return JSON.parse(env.OIDC_PRIVATE_JWK);
}

export function issuer(env: Env) {
  return env.PUBLIC_URL.replace(/\/$/, "");
}

export function discovery(env: Env) {
  const iss = issuer(env);
  return {
    issuer: iss,
    jwks_uri: `${iss}/.well-known/jwks.json`,
    response_types_supported: ["id_token"],
    subject_types_supported: ["public"],
    id_token_signing_alg_values_supported: ["RS256"],
  };
}

export function jwks(env: Env) {
  const { kty, n, e, kid } = privateJwk(env);
  return { keys: [{ kty, n, e, kid, alg: "RS256", use: "sig" }] };
}

/** A 5-minute client assertion for Entra's token endpoint. */
export async function clientAssertion(env: Env): Promise<string> {
  const jwk = privateJwk(env);
  const key = await crypto.subtle.importKey("jwk", jwk, { name: "RSASSA-PKCS1-v1_5", hash: "SHA-256" }, false, ["sign"]);
  const now = Math.floor(Date.now() / 1000);
  const header = b64url(JSON.stringify({ alg: "RS256", typ: "JWT", kid: jwk.kid }));
  const body = b64url(
    JSON.stringify({ iss: issuer(env), sub: SUBJECT, aud: AUDIENCE, iat: now, nbf: now - 30, exp: now + 300, jti: crypto.randomUUID() }),
  );
  const sig = await crypto.subtle.sign("RSASSA-PKCS1-v1_5", key, new TextEncoder().encode(`${header}.${body}`));
  return `${header}.${body}.${b64url(sig)}`;
}
