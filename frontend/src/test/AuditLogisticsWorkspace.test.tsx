import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { AuditLogisticsWorkspace } from "../components/AuditLogisticsWorkspace";

describe("AuditLogisticsWorkspace", () => {
  it("renders audit & logistics control center and SQL explorer", () => {
    render(<AuditLogisticsWorkspace apiToken="test-token" />);
    expect(screen.getByText(/Finance Auditing & Logistics Control Center/i)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Run Financial Audit/i })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Run Logistics Checks/i })).toBeInTheDocument();
    expect(screen.getByText(/Read-Only Text-to-SQL Explorer/i)).toBeInTheDocument();
  });
});
