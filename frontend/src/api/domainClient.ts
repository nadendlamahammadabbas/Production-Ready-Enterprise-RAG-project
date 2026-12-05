export interface AuditFindingItem {
  id: string;
  domain: string;
  anomaly_type: string;
  severity: string;
  rule: string;
  record_id: string;
  title: string;
  amount_at_risk: string;
  currency: string;
  next_step: string;
  status: string;
  explanation?: string;
}

export interface AuditRunResponse {
  org_id: string;
  rule_version: string;
  findings_count: number;
  total_amount_at_risk: string;
  findings: AuditFindingItem[];
}

export interface LogisticsRunResponse {
  org_id: string;
  otif_rate: number;
  avg_transit_days: number;
  total_demurrage_days: number;
  total_demurrage_exposure: string;
  total_amount_at_risk: string;
  findings_count: number;
  findings: AuditFindingItem[];
}

export interface SQLQueryResponse {
  sql: string;
  columns: string[];
  rows: Record<string, unknown>[];
  row_count: number;
}

function authHeaders(token: string): Record<string, string> {
  return {
    "Content-Type": "application/json",
    Authorization: `Bearer ${token}`,
  };
}

export async function seedSyntheticDemo(token: string, orgId = "default"): Promise<{ planted_anomalies: number }> {
  const res = await fetch("/api/v1/seed-demo", {
    method: "POST",
    headers: authHeaders(token),
    body: JSON.stringify({ org_id: orgId, seed: 42 }),
  });
  if (!res.ok) throw new Error(`Seed demo failed (${res.status})`);
  return res.json();
}

export async function runFinancialAudit(token: string, orgId = "default"): Promise<AuditRunResponse> {
  const res = await fetch("/api/v1/audit/run", {
    method: "POST",
    headers: authHeaders(token),
    body: JSON.stringify({ org_id: orgId, persist: true }),
  });
  if (!res.ok) throw new Error(`Audit run failed (${res.status})`);
  return res.json();
}

export async function runLogisticsChecks(token: string, orgId = "default"): Promise<LogisticsRunResponse> {
  const res = await fetch("/api/v1/logistics/run", {
    method: "POST",
    headers: authHeaders(token),
    body: JSON.stringify({ org_id: orgId, persist: true }),
  });
  if (!res.ok) throw new Error(`Logistics run failed (${res.status})`);
  return res.json();
}

export async function runSafeSqlQuery(
  token: string,
  question: string,
  orgId = "default"
): Promise<SQLQueryResponse> {
  const res = await fetch("/api/v1/sql/query", {
    method: "POST",
    headers: authHeaders(token),
    body: JSON.stringify({ question, org_id: orgId }),
  });
  if (!res.ok) throw new Error(`SQL query failed (${res.status})`);
  return res.json();
}
