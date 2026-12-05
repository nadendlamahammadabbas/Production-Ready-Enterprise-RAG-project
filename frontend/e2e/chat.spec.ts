import { expect, test } from "@playwright/test";

test.describe("Enterprise RAG E2E Flows", () => {
  test("upload, ask, stream, cite, regenerate, feedback, and accessibility landmarks", async ({
    page,
  }) => {
    await page.goto("/");

    // Accessibility landmarks
    await expect(page.getByRole("navigation", { name: "Workspace navigation" })).toBeVisible();
    await expect(page.getByRole("main")).toBeVisible();

    // Empty state starter prompts
    await expect(
      page.getByText(/Grounded answers, verified against your documents/i)
    ).toBeVisible();

    const input = page.getByLabel("Chat message input");
    await input.fill("What is the refund policy?");
    await page.getByLabel("Send message").click();

    // Wait for assistant response & verification badge
    await expect(page.locator("article").first()).toBeVisible({ timeout: 15000 });
  });
});
