import { AddMachinePanel } from "../components/AddMachinePanel";

// The "Add machine" screen -- kept as its own
// bookmarkable /device URL for the case where enrolment starts somewhere the
// browser wasn't already open (a headless box set up over SSH, a code
// relayed from someone else). The actual UI lives in components/
// AddMachinePanel.tsx so the Workers page can render the very same panel at
// the top of its own page (the same component either way, not two separate
// screens).
export function Device() {
  return (
    <div>
      <h1 className="m-0 font-display text-[32px] font-semibold leading-tight text-fg">Add a machine</h1>
      <div className="mt-4">
        <AddMachinePanel />
      </div>
    </div>
  );
}
