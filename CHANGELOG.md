<!--
  ~ Copyright (c) 2025-2026 Datalayer, Inc.
  ~
  ~ BSD 3-Clause License
-->

# Changelog

## 1.2.0

- `execute_code` answers what the code printed once, as `stdout` (with `stderr`
  beside it), not also as an `output` twin: every printed result was in the model's
  context twice. The MCP server's `execute_code` and `run_skill` answer the same way;
  a failed run answers empty `stdout` and `stderr` with its `error`.
- The sandbox's `run_skill` answers a script's printed output as `stdout` (with
  `stderr`), not also as `output`.
