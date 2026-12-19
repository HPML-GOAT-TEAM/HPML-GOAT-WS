// Prints a new RSA private key as a JWK, for the OIDC_PRIVATE_JWK secret:
//   node scripts/oidc-key.mjs | npx wrangler secret put OIDC_PRIVATE_JWK
const { privateKey } = await crypto.subtle.generateKey(
  { name: "RSASSA-PKCS1-v1_5", modulusLength: 2048, publicExponent: new Uint8Array([1, 0, 1]), hash: "SHA-256" },
  true,
  ["sign", "verify"],
);
const jwk = await crypto.subtle.exportKey("jwk", privateKey);
jwk.kid = `gpu-infra-${new Date().toISOString().slice(0, 10)}`;
process.stdout.write(JSON.stringify(jwk));
