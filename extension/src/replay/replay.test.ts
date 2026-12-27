import { describe, expect, it } from "vitest";
import { evaluateFit } from "../fit";
import type { ModelFacts } from "../hfHeader";
import { CTX_PRESETS, MEMORY_PRESETS, replaySettings, snapshot } from "./cases";
import fixtures from "./fixtures.json";

// fixtures.json holds real Hugging Face headers' facts and what evaluateFit answered
// for them when it was recorded (npm run record-replay). Each call is run again here
// on the current code, with the same facts, memory and settings, and must give the
// same answer. A change to fit, the memory logic or the shared/ copies that moves a
// real model's answer fails here, and the fixture is re-recorded only once the change
// is meant.

// The fixtures record real models, not every machine: this checks the grid is whole.
describe("replay fixtures", () => {
  it("record every memory preset at every context, for every model", () => {
    for (const model of fixtures.models) {
      expect(model.calls.length, model.repo).toBe(Object.keys(MEMORY_PRESETS).length * CTX_PRESETS.length);
    }
  });
});

describe("replay: recorded calls on real model headers", () => {
  for (const model of fixtures.models) {
    describe(`${model.repo} · ${model.file}`, () => {
      // The recorded facts are plain JSON; the type is the one the header reader makes.
      const facts = model.facts as unknown as ModelFacts;
      for (const call of model.calls) {
        it(`${call.memory} at ${call.ctx} tokens`, () => {
          const mem = MEMORY_PRESETS[call.memory];
          expect(mem, `unknown memory preset "${call.memory}"`).toBeDefined();
          const answer = evaluateFit(facts, mem, replaySettings(call.ctx));
          // JSON round trip: the fixture holds no undefined fields, so neither does the answer compared with it.
          expect(JSON.parse(JSON.stringify(snapshot(answer)))).toEqual(call.expect);
        });
      }
    });
  }
});
