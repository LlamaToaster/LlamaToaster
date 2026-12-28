// The sign-in page says that sharing is on by default and can be turned off in
// Settings, so Settings must offer that whatever the operator's opt-back-in switch says.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";

const mocks = vi.hoisted(() => ({
  getAuthStatus: vi.fn(),
  listSessions: vi.fn(),
  listIdentities: vi.fn(),
  setShareBenchmarks: vi.fn(),
}));
vi.mock("../api/client", () => ({ api: mocks, ApiError: class extends Error {} }));
import { Login } from "./Login";
import { Settings } from "./Settings";

function status(sharing: boolean, choice: boolean, share: boolean | null) {
  mocks.getAuthStatus.mockResolvedValue({
    authEnabled: true,
    user: share === null ? null : { id: "u1", shareBenchmarks: share },
    appSettings: {
      communitySharingAllowed: sharing,
      communityUserChoiceAllowed: choice,
      accountDeletionAllowed: false,
    },
  });
}
const showLogin = () =>
  render(
    <MemoryRouter>
      <Login />
    </MemoryRouter>
  );
const showSettings = () =>
  render(
    <MemoryRouter>
      <Settings />
    </MemoryRouter>
  );
const findToggle = async () =>
  (await screen.findByRole("switch", { name: /community benchmark database/i })) as HTMLButtonElement;

beforeEach(() => {
  vi.clearAllMocks();
  mocks.listSessions.mockResolvedValue([]);
  mocks.listIdentities.mockResolvedValue([]);
  mocks.setShareBenchmarks.mockImplementation(async (v: boolean) => ({ shareBenchmarks: v }));
});
afterEach(cleanup);

describe("sharing notice on the sign-in page", () => {
  it("tells a visitor about sharing and where to turn it off", async () => {
    status(true, false, null);
    showLogin();
    expect((await screen.findByText(/shared community benchmarks/i)).textContent).toMatch(
      /turn this off at any\s+time in Settings/i
    );
  });

  it("says nothing where the operator doesn't run the community database", async () => {
    status(false, true, null);
    showLogin();
    await waitFor(() => expect(mocks.getAuthStatus).toHaveBeenCalled());
    await Promise.resolve();
    expect(screen.queryByText(/shared community benchmarks/i)).toBeNull();
  });
});

describe("sharing toggle in Settings", () => {
  it("can be turned off even when the operator blocks opting back in, and says it is final", async () => {
    status(true, false, true);
    showSettings();
    const toggle = await findToggle();
    expect(toggle.disabled).toBe(false);
    expect(screen.getByText(/can't turn it back on yourself/i)).toBeTruthy();
    fireEvent.click(toggle);
    await waitFor(() => expect(mocks.setShareBenchmarks).toHaveBeenCalledWith(false));
    await waitFor(() => expect(toggle.disabled).toBe(true));
    expect(toggle.getAttribute("aria-checked")).toBe("false");
  });

  it("can be turned back on when the operator allows it", async () => {
    status(true, true, false);
    showSettings();
    const toggle = await findToggle();
    expect(toggle.disabled).toBe(false);
    fireEvent.click(toggle);
    await waitFor(() => expect(mocks.setShareBenchmarks).toHaveBeenCalledWith(true));
  });

  it("is hidden while the operator has sharing off", async () => {
    status(false, true, true);
    showSettings();
    await screen.findByText("Active sessions");
    expect(screen.queryByRole("switch")).toBeNull();
  });
});
