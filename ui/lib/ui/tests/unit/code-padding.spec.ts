import { describe, expect, it } from "vite-plus/test";
import { trimCodePadding } from "../../src/lib/utils/code.js";

describe("trimCodePadding", () => {
  it.each([
    ["", ""],
    [" \t", " \t"],
    [" \t\n  code", "  code"],
    ["\n\n  code\n\n  \t", "  code"],
    ["\n code \t\n \t\n", " code \t"],
    ["x\n\n  y", "x\n\n  y"],
    [" \t\n \t", " \t"],
    ["\r\nx\r\n", "\r\nx\r"],
    ["\u00a0\nx\n\u00a0", "\u00a0\nx\n\u00a0"],
  ])("preserves indent, internal rows, and non-padding characters (%j)", (input, expected) => {
    expect(trimCodePadding(input)).toBe(expected);
  });
  it("preserves long internal runs of blank rows and strips only outer padding", () => {
    const code = "start\n" + "\n \t".repeat(100_000) + "end";
    expect(trimCodePadding("\n" + code + "\n \t\n")).toBe(code);
    expect(trimCodePadding("\n \t".repeat(100_000) + "\n  body")).toBe("  body");
    expect(trimCodePadding("body" + "\n \t".repeat(100_000))).toBe("body");
  });
});
