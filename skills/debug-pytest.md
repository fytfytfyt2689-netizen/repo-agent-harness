---
name: debug-pytest
description: Systematic playbook for diagnosing failing pytest suites, locating root causes with line-sliced reads, and verifying minimal fixes without breaking existing tests.
triggers:
  - pytest
  - failing test
  - assertion error
  - bug fix
  - unit test
---
# Skill: Debug Failing Pytest Suites

1. **Run Narrow First**: Call `run_pytest` on the specific failing test file/directory before reading source files broadly.
2. **Trace Exact Failure Location**: Extract the failing file path and line number from the pytest traceback. If stdout was offloaded to an artifact file, use `grep_search` or `read_file_slice` on the artifact rather than re-running blindly.
3. **Slice-Read Around the Bug**: Use `read_file_slice` (<=150 lines) on both the failing test assertion and the target implementation function.
4. **Form & Check Root-Cause Hypothesis**: Verify edge cases (off-by-one boundaries, missing null/empty checks, escaping, leakage across splits, or integer/float rounding).
5. **Minimal ACI Edit (If Fix Requested)**:
   - Use `edit_file_block` with enough unique surrounding lines so `old_str` matches exactly once.
   - Never rewrite unrelated formatting or delete failing tests to fake a pass.
6. **Evidence Before Conclusion**: Re-run `run_pytest` on the full relevant test suite and cite exact file paths, line numbers, root cause, and pass counts in the final structured response.
