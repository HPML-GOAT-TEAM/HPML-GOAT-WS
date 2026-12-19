import { currentUser, sameSecret } from "./auth";
import type { Env } from "./config";
import { discovery, jwks } from "./oidc";
import { page } from "./ui";

export { GpuInfra } from "./controller";

const COST_CRON = "17 */6 * * *";

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } });

const controller = (env: Env) => env.GPU_INFRA.get(env.GPU_INFRA.idFromName("main"));

export default {
  async fetch(req: Request, env: Env): Promise<Response> {
    const url = new URL(req.url);

    // Public OpenID metadata so Azure can verify the Worker's assertions (see oidc.ts).
    if (url.pathname === "/.well-known/openid-configuration") return json(discovery(env));
    if (url.pathname === "/.well-known/jwks.json") return json(jwks(env));

    // The VM reports in here. Access has a bypass rule for this one path; the bearer token protects it.
    if (url.pathname === "/api/heartbeat") {
      if (req.method !== "POST") return json({ error: "POST only" }, 405);
      const auth = req.headers.get("authorization") ?? "";
      if (!env.HEARTBEAT_TOKEN || !(await sameSecret(auth, `Bearer ${env.HEARTBEAT_TOKEN}`)))
        return json({ error: "bad token" }, 401);
      let body: unknown;
      try {
        body = await req.json();
      } catch {
        return json({ error: "body must be JSON" }, 400);
      }
      return json(await controller(env).heartbeat(body));
    }

    const user = await currentUser(req, env);
    if (!user)
      return new Response("Sign in through Cloudflare Access to use GPU infra.", {
        status: 403,
        headers: { "content-type": "text/plain" },
      });

    if (req.method === "GET" && url.pathname === "/")
      return new Response(page(), { headers: { "content-type": "text/html; charset=utf-8" } });
    if (req.method === "GET" && url.pathname === "/api/state") return json(await controller(env).view(user));

    if (req.method === "POST") {
      // Cross-site form posts can't set this origin.
      const origin = req.headers.get("origin");
      if (origin && origin !== url.origin) return json({ error: "cross-site request" }, 403);
      const body = ((await req.json().catch(() => ({}))) ?? {}) as { hours?: number };
      const hours = Number(body.hours);
      let r;
      if (url.pathname === "/api/start") r = await controller(env).start(user, hours);
      else if (url.pathname === "/api/extend") r = await controller(env).extend(user, hours);
      else if (url.pathname === "/api/stop") r = await controller(env).stop(user);
      else if (url.pathname === "/api/dev/outside-start" && env.AZURE_MOCK === "1") {
        await controller(env).mockOutsideStart();
        return json({ ok: true });
      }
      else return json({ error: "not found" }, 404);
      return json(r, r.ok ? 200 : 409);
    }
    return json({ error: "not found" }, 404);
  },

  async scheduled(ev: ScheduledController, env: Env): Promise<void> {
    if (ev.cron === COST_CRON) await controller(env).refreshCost();
    else await controller(env).sweep();
  },
} satisfies ExportedHandler<Env>;
