import { useState } from "react";
import { AlertTriangle, Database, Play, ShieldCheck, Truck } from "lucide-react";
import {
  runFinancialAudit,
  runLogisticsChecks,
  runSafeSqlQuery,
  seedSyntheticDemo,
  type AuditFindingItem,
  type LogisticsRunResponse,
  type SQLQueryResponse,
} from "../api/domainClient";

interface Props {
  apiToken: string;
}

export function AuditLogisticsWorkspace({ apiToken }: Props) {
  const [findings, setFindings] = useState<AuditFindingItem[]>([]);
  const [amountAtRisk, setAmountAtRisk] = useState("0.00");
  const [logisticsMeta, setLogisticsMeta] = useState<LogisticsRunResponse | null>(null);
  const [sqlQuestion, setSqlQuestion] = useState("Show top vendors and invoices");
  const [sqlResult, setSqlResult] = useState<SQLQueryResponse | null>(null);
  const [status, setStatus] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const handleSeed = async () => {
    setBusy(true);
    setStatus("Seeding synthetic benchmark data...");
    try {
      const res = await seedSyntheticDemo(apiToken);
      setStatus(`Seeded synthetic data (${res.planted_anomalies} planted anomalies).`);
    } catch (e) {
      setStatus((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const handleRunAudit = async () => {
    setBusy(true);
    setStatus("Running deterministic financial audit...");
    try {
      const res = await runFinancialAudit(apiToken);
      setFindings(res.findings);
      setAmountAtRisk(res.total_amount_at_risk);
      setStatus(`Financial audit complete: ${res.findings_count} flags for human review.`);
    } catch (e) {
      setStatus((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const handleRunLogistics = async () => {
    setBusy(true);
    setStatus("Running deterministic logistics checks...");
    try {
      const res = await runLogisticsChecks(apiToken);
      setLogisticsMeta(res);
      setFindings((prev) => [...res.findings, ...prev.filter((f) => f.domain !== "logistics")]);
      setStatus(`Logistics check complete: OTIF ${(res.otif_rate * 100).toFixed(1)}%.`);
    } catch (e) {
      setStatus((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const handleSql = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!sqlQuestion.trim()) return;
    setBusy(true);
    try {
      const res = await runSafeSqlQuery(apiToken, sqlQuestion);
      setSqlResult(res);
    } catch (err) {
      setStatus((err as Error).message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="max-w-5xl mx-auto px-4 py-6 space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-lg font-semibold text-ink-primary">
            Finance Auditing &amp; Logistics Control Center
          </h2>
          <p className="text-xs text-ink-secondary">
            Decision-support only — all findings are flags for human review.
          </p>
        </div>
        <div className="flex flex-wrap gap-2">
          <button
            type="button"
            disabled={busy}
            onClick={() => void handleSeed()}
            className="px-3 py-1.5 text-xs rounded-md border border-hairline bg-surface-elevated hover:opacity-90"
          >
            Seed Synthetic Demo
          </button>
          <button
            type="button"
            disabled={busy}
            onClick={() => void handleRunAudit()}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs rounded-md bg-brand-accent text-white hover:opacity-90"
          >
            <Play className="w-3.5 h-3.5" /> Run Financial Audit
          </button>
          <button
            type="button"
            disabled={busy}
            onClick={() => void handleRunLogistics()}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs rounded-md border border-hairline bg-surface-elevated hover:opacity-90"
          >
            <Truck className="w-3.5 h-3.5" /> Run Logistics Checks
          </button>
        </div>
      </div>

      {status && <div className="text-xs text-ink-secondary bg-surface-elevated p-2.5 rounded-md border border-hairline">{status}</div>}

      <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
        <div className="p-3 rounded-lg border border-hairline bg-surface-elevated">
          <div className="text-[11px] text-ink-muted">Flags for Review</div>
          <div className="text-lg font-semibold text-ink-primary flex items-center gap-1.5">
            <AlertTriangle className="w-4 h-4 text-amber-500" />
            {findings.length}
          </div>
        </div>
        <div className="p-3 rounded-lg border border-hairline bg-surface-elevated">
          <div className="text-[11px] text-ink-muted">Finance Amount at Risk</div>
          <div className="text-lg font-semibold text-ink-primary">INR {amountAtRisk}</div>
        </div>
        <div className="p-3 rounded-lg border border-hairline bg-surface-elevated">
          <div className="text-[11px] text-ink-muted">OTIF Rate</div>
          <div className="text-lg font-semibold text-ink-primary">
            {logisticsMeta ? `${(logisticsMeta.otif_rate * 100).toFixed(1)}%` : "—"}
          </div>
        </div>
        <div className="p-3 rounded-lg border border-hairline bg-surface-elevated">
          <div className="text-[11px] text-ink-muted">Demurrage Days</div>
          <div className="text-lg font-semibold text-ink-primary">
            {logisticsMeta ? logisticsMeta.total_demurrage_days : "—"}
          </div>
        </div>
      </div>

      <section className="rounded-lg border border-hairline overflow-hidden">
        <div className="px-3 py-2 bg-surface-elevated border-b border-hairline flex items-center gap-2 text-xs font-medium">
          <ShieldCheck className="w-4 h-4" /> Prioritized Findings (Human Review Queue)
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-surface-elevated text-ink-muted border-b border-hairline">
              <tr>
                <th className="p-2">Severity</th>
                <th className="p-2">Rule</th>
                <th className="p-2">Title</th>
                <th className="p-2">Amount at Risk</th>
                <th className="p-2">Next Step</th>
              </tr>
            </thead>
            <tbody>
              {findings.length === 0 ? (
                <tr>
                  <td colSpan={5} className="p-4 text-center text-ink-muted">
                    Run Financial Audit or Logistics Checks to inspect deterministic flags.
                  </td>
                </tr>
              ) : (
                findings.slice(0, 20).map((f) => (
                  <tr key={f.id} className="border-b border-hairline">
                    <td className="p-2 uppercase font-medium">{f.severity}</td>
                    <td className="p-2 font-mono">{f.rule}</td>
                    <td className="p-2">{f.title}</td>
                    <td className="p-2">
                      {f.amount_at_risk} {f.currency}
                    </td>
                    <td className="p-2 text-ink-secondary">{f.next_step}</td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </section>

      <section className="rounded-lg border border-hairline p-3 space-y-3">
        <div className="flex items-center gap-2 text-xs font-medium">
          <Database className="w-4 h-4" /> Read-Only Text-to-SQL Explorer
        </div>
        <form onSubmit={(e) => void handleSql(e)} className="flex gap-2">
          <input
            value={sqlQuestion}
            onChange={(e) => setSqlQuestion(e.target.value)}
            placeholder="Ask a structured SQL question..."
            className="flex-1 px-3 py-1.5 text-xs rounded-md border border-hairline bg-surface-bg"
          />
          <button
            type="submit"
            disabled={busy}
            className="px-3 py-1.5 text-xs rounded-md bg-brand-accent text-white"
          >
            Run SQL
          </button>
        </form>
        {sqlResult && (
          <div className="space-y-2">
            <pre className="text-[11px] p-2 rounded bg-surface-elevated border border-hairline overflow-x-auto">
              {sqlResult.sql}
            </pre>
            <div className="text-[11px] text-ink-muted">Rows returned: {sqlResult.row_count}</div>
          </div>
        )}
      </section>
    </div>
  );
}
